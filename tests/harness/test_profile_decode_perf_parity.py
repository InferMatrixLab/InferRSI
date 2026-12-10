from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from decimal import Decimal

import pytest

from inferrsi.harness.profiler.decoders import archive as archive_decoder
from inferrsi.harness.profiler.decoders.archive import (
    kineto_directory,
    msprof,
    torch_npu,
    torch_npu_directory,
    torch_npu_directory_v2,
    torch_npu_v2,
)
from inferrsi.harness.profiler.decoders.kineto import summarize, trace_summary
from inferrsi.harness.records import profile_timeline
from inferrsi.harness.records.profile_timeline import (
    _events,
    chrome_trace_overview,
    compile_profile_trace,
    iter_profile_events,
)


def _sample_kineto_events() -> list[dict]:
    return [
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "decode_step",
            "pid": 100,
            "tid": 101,
            "ts": 10.0,
            "dur": 90.0,
        },
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "aten::mm",
            "pid": 100,
            "tid": 101,
            "ts": 12.0,
            "dur": 10.5,
            "args": {"Input Dims": [[8, 64], [64, 64]], "nested": [{"a": 1}, {"b": "}, {"}]},
        },
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "cudaLaunchKernel",
            "pid": 100,
            "tid": 101,
            "ts": 25.0,
            "dur": 2.0,
        },
        {
            "ph": "X",
            "cat": "kernel",
            "name": "void cutlass::gemm_kernel<128>()",
            "pid": 0,
            "tid": 7,
            "ts": 30.0,
            "dur": 15.5,
            "args": {"device": 0, "stream": 7},
        },
        {
            "ph": "X",
            "cat": "gpu_memcpy",
            "name": "Memcpy DtoD",
            "pid": 0,
            "tid": 8,
            "ts": 50.0,
            "dur": 4.0,
            "args": {"device": 0, "bytes": 4096},
        },
        {"ph": "s", "cat": "ac2g", "name": "ac2g", "id": 1, "pid": 100, "tid": 101, "ts": 26.0},
    ]


def _make_stack_frames(count: int) -> dict[str, dict]:
    return {
        str(i): {
            "name": f"/workspace/model/layer_{i % 64}.py:{i}:forward_step",
            "category": "python_function",
            "parent": i - 1 if i > 1 else 0,
        }
        for i in range(1, count + 1)
    }


def _pack_tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize(
    "variant",
    [
        "stack_before",
        "stack_after",
        "pretty_indent",
        "flat_dict_skip",
        "int_array_skip",
        "spaced_comma_events",
    ],
)
def test_with_stack_and_large_skipped_fields_preserve_summary_and_compiled_bytes(
    compressed: bool, variant: str
):
    events = _sample_kineto_events()
    ref_raw = json.dumps({"distributedInfo": {"rank": 1}, "traceEvents": events}).encode("utf-8")
    ref_summary = summarize(ref_raw)
    ref_overview, ref_compiled = compile_profile_trace(ref_raw, False)
    ref_compiled_sha = hashlib.sha256(ref_compiled).hexdigest()

    if variant == "stack_before":
        payload = json.dumps(
            {
                "stackFrames": _make_stack_frames(2200),
                "distributedInfo": {"rank": 1},
                "traceEvents": events,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    elif variant == "stack_after":
        payload = json.dumps(
            {
                "traceEvents": events,
                "stackFrames": _make_stack_frames(2200),
                "distributedInfo": {"rank": 1},
            },
            separators=(",", ":"),
        ).encode("utf-8")
    elif variant == "pretty_indent":
        payload = json.dumps(
            {
                "stackFrames": _make_stack_frames(1200),
                "distributedInfo": {"rank": 1},
                "traceEvents": events,
            },
            indent=2,
        ).encode("utf-8")
    elif variant == "flat_dict_skip":
        payload = json.dumps(
            {
                "flat": {f"k{i}": "v" * 70 for i in range(1500)},
                "distributedInfo": {"rank": 1},
                "traceEvents": events,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    elif variant == "int_array_skip":
        payload = json.dumps(
            {
                "nums": list(range(25_000)),
                "distributedInfo": {"rank": 1},
                "traceEvents": events,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    else:
        body = " , ".join(json.dumps(e) for e in events)
        payload = (
            '{"distributedInfo": {"rank": 1}, "traceEvents": [' + body + "]}"
        ).encode("utf-8")

    wire = gzip.compress(payload, compresslevel=1, mtime=0) if compressed else payload
    assert json.dumps(summarize(wire), sort_keys=True) == json.dumps(ref_summary, sort_keys=True)
    overview, compiled = compile_profile_trace(wire, compressed)
    assert json.dumps(overview, sort_keys=True) == json.dumps(ref_overview, sort_keys=True)
    assert hashlib.sha256(compiled).hexdigest() == ref_compiled_sha


def _tricky_torch_npu_doc() -> dict:
    return {
        "stackFrames": _make_stack_frames(1500),
        "distributedInfo": {"rank": 2},
        "traceEvents": [
            {
                "ph": "X",
                "cat": "operator",
                "name": "aten::mm",
                "pid": 100,
                "tid": 1,
                "ts": 1731312103000005,
                "dur": 4,
                "args": {"Input Dims": [[4, 8], [8, 4]]},
            },
            {
                "ph": "X",
                "name": "MatMulV3",
                "pid": 12,
                "tid": 2,
                "ts": "1731312103000010.250",
                "dur": 5.5,
            },
            {
                "ph": "X",
                "name": "MatMulV3",
                "pid": "12",
                "tid": 2,
                "ts": "1731312103000018.000",
                "dur": 2,
            },
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "HCCL_AllReduce",
                "pid": 12,
                "tid": 2,
                "ts": "1731312103000022.750",
                "dur": 3.0,
            },
            {
                "ph": "X",
                "name": "MemcpyD2D",
                "pid": 12,
                "tid": 2,
                "ts": "1731312103000027.000",
                "dur": 2.0,
                "args": {"bytes": 512},
            },
            {
                "ph": "X",
                "name": "PROFILING_ENABLE",
                "pid": 12,
                "tid": 2,
                "ts": "1731312103000001.000",
                "dur": 1.0,
            },
            {
                "ph": "X",
                "cat": "ai_core",
                "name": "Add",
                "pid": 12,
                "tid": 2,
                "ts": "1731312103000030.123456789",
                "dur": 1.5,
            },
            {
                "ph": "B",
                "cat": "ai_core",
                "name": "place_holder_sqe",
                "pid": 12,
                "tid": 2,
                "ts": "1731312103000000.0",
            },
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": "prefill",
                "pid": 100,
                "tid": 1,
                "ts": "1731312103000000.000",
                "dur": 40.0,
            },
            {
                "ph": "M",
                "name": "process_name",
                "pid": 12,
                "args": {"name": "Ascend Hardware"},
            },
            {
                "ph": "M",
                "name": "process_name",
                "pid": "12",
                "args": {"name": "Device Hardware"},
            },
        ],
    }


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_torch_npu_v1_and_v2_single_pass_and_bounded_buffer_fallback_match(
    monkeypatch, version: str
):
    raw = gzip.compress(json.dumps(_tricky_torch_npu_doc()).encode("utf-8"), compresslevel=1)
    decode = torch_npu if version == "v1" else torch_npu_v2
    expected_first_meta = {} if version == "v1" else {"distributedInfo": None}

    real_iter = archive_decoder.iter_compressed_profile_events
    observed_single: list[dict] = []

    def spy_single(data, *, metadata):
        observed_single.append(dict(metadata))
        return real_iter(data, metadata=metadata)

    monkeypatch.setattr(archive_decoder, "iter_compressed_profile_events", spy_single)
    single_summary = decode(raw)
    assert len(observed_single) == 1
    assert observed_single[0] == expected_first_meta
    assert single_summary["coverage"]["rank"] == (None if version == "v1" else 2)
    assert single_summary["coverage"]["timestamp_origin_us"] == 1731312103000010

    observed_fallback: list[dict] = []

    def spy_fallback(data, *, metadata):
        observed_fallback.append(dict(metadata))
        return real_iter(data, metadata=metadata)

    monkeypatch.setattr(archive_decoder, "iter_compressed_profile_events", spy_fallback)
    monkeypatch.setattr(archive_decoder, "_MAX_TORCH_NPU_BUFFER", 2)
    fallback_summary = decode(raw)
    assert len(observed_fallback) == 2
    assert observed_fallback == [expected_first_meta, {}]
    assert json.dumps(single_summary, sort_keys=True) == json.dumps(
        fallback_summary, sort_keys=True
    )


def test_torch_npu_negative_and_large_decimal_timestamps_match_decimal():
    events = [
        {"ph": "X", "cat": "kernel", "name": "k0", "pid": 1, "tid": 1, "ts": "-0.0", "dur": 1.0},
        {"ph": "X", "cat": "kernel", "name": "k1", "pid": 1, "tid": 1, "ts": "-12.9", "dur": 2.0},
        {
            "ph": "X",
            "cat": "kernel",
            "name": "k2",
            "pid": 1,
            "tid": 1,
            "ts": "100000000000000.123456789",
            "dur": 100.0,
        },
    ]
    summary = torch_npu(json.dumps(events).encode("utf-8"))
    assert summary["coverage"]["timestamp_origin_us"] == 0
    assert summary["devices"][0]["start_us"] == float(Decimal("-12.9") - 0)
    assert summary["devices"][0]["end_us"] == (
        float(Decimal("100000000000000.123456789") - 0) + 100.0
    )
    assert archive_decoder._subtract_origin("999999999999999999.123456789", 0) == float(
        Decimal("999999999999999999.123456789")
    )


def test_torch_npu_preserves_per_pid_int_float_order_with_late_origin(monkeypatch):
    events = [
        {"ph": "X", "cat": "kernel", "name": "k1", "pid": 12, "tid": 1, "ts": 100, "dur": 10},
        {"ph": "X", "cat": "kernel", "name": "k2", "pid": 12, "tid": 1, "ts": "100.0", "dur": 10.0},
    ]
    raw = json.dumps(events).encode("utf-8")
    single = torch_npu(raw)
    assert json.dumps(single["devices"][0]["start_us"]) == "0"
    assert json.dumps(single["devices"][0]["end_us"]) == "10"
    monkeypatch.setattr(archive_decoder, "_MAX_TORCH_NPU_BUFFER", 0)
    fallback = torch_npu(raw)
    assert json.dumps(single, sort_keys=True) == json.dumps(fallback, sort_keys=True)


def test_directory_archive_decoders_handle_skipped_metadata_and_v2_rank():
    kineto_raw = json.dumps(
        {
            "stackFrames": _make_stack_frames(800),
            "distributedInfo": {"rank": 0},
            "traceEvents": _sample_kineto_events(),
        }
    ).encode("utf-8")
    npu_raw = gzip.compress(json.dumps(_tricky_torch_npu_doc()).encode("utf-8"), compresslevel=1)

    kd = kineto_directory(
        _pack_tar({"r0.json": kineto_raw, "sub/r1.json.gz": gzip.compress(kineto_raw)})
    )
    assert kd["coverage"]["trace_count"] == 2
    assert kd["traces"][0]["summary"] == kd["traces"][1]["summary"]

    ms = msprof(_pack_tar({"worker0.json.gz": npu_raw}))
    t1 = torch_npu_directory(_pack_tar({"worker0.json.gz": npu_raw}))
    t2 = torch_npu_directory_v2(_pack_tar({"worker0.json.gz": npu_raw}))
    assert ms["traces"][0]["summary"] == t1["traces"][0]["summary"]
    assert t1["traces"][0]["summary"]["coverage"]["rank"] is None
    assert t2["traces"][0]["summary"]["coverage"]["rank"] == 2


def test_device_activity_preserves_int_float_json_bytes_across_overlap_touch_and_prep():
    overlap_start = [
        {"ph": "X", "cat": "kernel", "name": "a", "pid": 1, "tid": 1, "ts": 0.0, "dur": 10.0},
        {"ph": "X", "cat": "kernel", "name": "b", "pid": 1, "tid": 2, "ts": 0, "dur": 5},
    ]
    d1 = summarize(json.dumps(overlap_start).encode("utf-8"))["devices"][0]
    assert json.dumps(d1["start_us"]) == "0.0"
    assert json.dumps(d1["end_us"]) == "10.0"

    overlap_end = [
        {"ph": "X", "cat": "kernel", "name": "a", "pid": 1, "tid": 1, "ts": 5, "dur": 5.0},
        {"ph": "X", "cat": "kernel", "name": "b", "pid": 1, "tid": 2, "ts": 0, "dur": 10},
    ]
    d2 = summarize(json.dumps(overlap_end).encode("utf-8"))["devices"][0]
    assert json.dumps(d2["start_us"]) == "0"
    assert json.dumps(d2["end_us"]) == "10.0"

    touching_mixed = [
        {"ph": "X", "cat": "kernel", "name": "a", "pid": 1, "tid": 1, "ts": 0, "dur": 10.0},
        {
            "ph": "X",
            "cat": "gpu_memcpy",
            "name": "b",
            "pid": 1,
            "tid": 1,
            "ts": 10,
            "dur": 5,
            "args": {"bytes": 64},
        },
    ]
    d3 = summarize(json.dumps(touching_mixed).encode("utf-8"))["devices"][0]
    assert json.dumps(d3["category_us"], sort_keys=True) == '{"compute": 10.0, "copy": 5.0}'

    prep_gap = [
        {"ph": "X", "cat": "kernel", "name": "k1", "pid": 1, "tid": 1, "ts": 0, "dur": 2.0},
        {"ph": "X", "cat": "kernel", "name": "k2", "pid": 1, "tid": 1, "ts": 10, "dur": 2},
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "host_preparation",
            "pid": 1,
            "tid": 0,
            "ts": 2,
            "dur": 3,
        },
    ]
    d4 = summarize(json.dumps(prep_gap).encode("utf-8"))["devices"][0]
    assert json.dumps(d4["category_us"], sort_keys=True) == '{"compute": 4.0, "idle": 8.0}'
    assert json.dumps(d4["longest_idle_gaps_us"]) == "[[2.0, 10]]"
    assert json.dumps(d4["idle_with_host_preparation_us"]) == "3.0"


def test_trace_reader_enforces_entry_total_event_and_short_read_bounds(monkeypatch):
    valid_ev = b'[{"ph":"X","cat":"kernel","name":"k","pid":1,"tid":1,"ts":1,"dur":2}]'

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=1, mtime=0) as gz:
        gz.write(b'{"stackFrames":{')
        item = b'"k000000":{"name":"' + b"x" * 900 + b'"}'
        for i in range(10_500):
            if i:
                gz.write(b",")
            gz.write(item)
        gz.write(b'},"traceEvents":' + valid_ev + b"}")
    with pytest.raises(ValueError, match="exceeds its limit"):
        list(iter_profile_events(buf.getvalue(), True, metadata={}))

    class ShortReadStream:
        def __init__(self, text: str, step: int):
            self.text = text
            self.step = step
            self.offset = 0

        def read(self, size: int = -1) -> str:
            if self.offset >= len(self.text):
                return ""
            take = self.step if size < 0 else min(self.step, size)
            chunk = self.text[self.offset : self.offset + take]
            self.offset += len(chunk)
            return chunk

    monkeypatch.setattr(profile_timeline, "_READ_CHUNK", 128)
    monkeypatch.setattr(profile_timeline, "_BATCH_CHARS", 64)
    monkeypatch.setattr(profile_timeline, "_SKIP_BATCH_CHARS", 64)
    monkeypatch.setattr(profile_timeline, "_MAX_ENTRY_CHARS", 1024)

    ok_kept = json.dumps(
        {
            "distributedInfo": {"rank": 0, "pad": "a" * 700},
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "k", "pid": 1, "tid": 1, "ts": 1, "dur": 2}
            ],
        }
    )
    meta = {"distributedInfo": None}
    assert len(list(_events(ShortReadStream(ok_kept, 37), metadata=meta))) == 1
    assert len(meta["distributedInfo"]["pad"]) == 700

    for bad_payload in (
        '{"padding":"' + "x" * 1025 + '","traceEvents":[]}',
        '{"stackFrames":{"1":"' + "x" * 1025 + '"},"traceEvents":[]}',
        '{"deviceProperties":["' + "x" * 1025 + '"],"traceEvents":[]}',
        '{"distributedInfo":{"rank":0,"pad":"' + "x" * 1025 + '"},"traceEvents":[]}',
        '{"traceEvents":[{"pad":"' + "x" * 1025 + '"}]}',
    ):
        with pytest.raises(ValueError, match="exceeds its limit"):
            list(_events(ShortReadStream(bad_payload, 53), metadata={"distributedInfo": None}))

    monkeypatch.setattr(profile_timeline, "_MAX_TOTAL_CHARS", 2048)
    total_over = (
        '{"a":"' + "x" * 900 + '","b":"' + "x" * 900 + '","c":"' + "x" * 900 + '","traceEvents":[]}'
    )
    with pytest.raises(ValueError, match="exceeds its limit"):
        list(_events(ShortReadStream(total_over, 64), metadata={}))


def test_trace_reader_enforces_exact_two_million_event_cap():
    class StreamEvents:
        def __init__(self, count: int, *, chunk_size: int = 20_000, sep: str = ","):
            self.count = count
            self.chunk_size = chunk_size
            self.sep = sep
            self.sent = 0
            self.started = False
            self.ended = False

        def read(self, size: int = -1) -> str:
            if self.ended:
                return ""
            parts = []
            if not self.started:
                parts.append('{"traceEvents":[')
                self.started = True
            batch = min(self.count - self.sent, self.chunk_size)
            if batch > 0:
                if self.sent > 0:
                    parts.append(self.sep)
                parts.append(self.sep.join(["{}"] * batch))
                self.sent += batch
            else:
                parts.append("]}")
                self.ended = True
            return "".join(parts)

    assert sum(1 for _ in _events(StreamEvents(2_000_000), metadata={})) == 2_000_000
    for count, chunk_size, sep in (
        (2_000_001, 20_000, ","),
        (2_000_005, 19_999, ","),
        (2_000_005, 19_999, " , "),
    ):
        seen = 0
        with pytest.raises(ValueError, match="two million"):
            for _ in _events(StreamEvents(count, chunk_size=chunk_size, sep=sep), metadata={}):
                seen += 1
        assert seen == 2_000_000


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_mode_rejects_non_finite_constants_in_skipped_and_kept_fields(token: str):
    valid_ev = '[{"ph":"X","cat":"kernel","name":"k","pid":1,"tid":1,"ts":1,"dur":2}]'
    skipped_raw = (
        '{"stackFrames":{"1":{"v":' + token + '}},"traceEvents":' + valid_ev + "}"
    ).encode("utf-8")
    meta_raw = (
        '{"distributedInfo":{"rank":0,"v":' + token + '},"traceEvents":' + valid_ev + "}"
    ).encode("utf-8")
    ev_raw = (
        '{"traceEvents":[{"ph":"X","cat":"kernel","name":"k","pid":1,"tid":1,"ts":'
        + token
        + ',"dur":2}]}'
    ).encode("utf-8")
    for raw in (skipped_raw, meta_raw, ev_raw):
        with pytest.raises(ValueError, match="invalid JSON number"):
            trace_summary(raw)
        with pytest.raises(ValueError, match="invalid JSON number"):
            torch_npu(raw)
        with pytest.raises(ValueError, match="invalid JSON number"):
            torch_npu_v2(raw)

    overview, _ = compile_profile_trace(skipped_raw, False)
    assert overview["event_count"] == 1


@pytest.mark.parametrize("ws", ["\x0c", "\x0b", "\xa0", "\u2000", "\u3000"])
@pytest.mark.parametrize(
    "template",
    [
        '{{"skip":{ws}{{"a":1}},"traceEvents":{ev}}}',
        '{{"skip":{ws}[1,2],"traceEvents":{ev}}}',
        '{{"skip":{ws}"abc","traceEvents":{ev}}}',
        '{{"skip":{ws}123,"traceEvents":{ev}}}',
        '{{"skip":{{{ws}"a":1}},"traceEvents":{ev}}}',
        '{{"skip":{{"a"{ws}:1}},"traceEvents":{ev}}}',
        '{{"skip":{{"a":{ws}1}},"traceEvents":{ev}}}',
        '{{"skip":{{"a":1{ws},"b":2}},"traceEvents":{ev}}}',
        '{{"skip":{{"a":1,{ws}"b":2}},"traceEvents":{ev}}}',
        '{{"skip":[{ws}1,2],"traceEvents":{ev}}}',
        '{{"skip":[1,{ws}2],"traceEvents":{ev}}}',
    ],
)
def test_skipped_values_reject_non_rfc8259_unicode_whitespace(ws: str, template: str):
    ev = '[{"ph":"X","cat":"kernel","name":"k","pid":1,"tid":1,"ts":1,"dur":2}]'
    raw = template.format(ws=ws, ev=ev).encode("utf-8")
    with pytest.raises(ValueError):
        trace_summary(raw)
    with pytest.raises(ValueError):
        compile_profile_trace(raw, False)


def test_chunk_boundary_utf8_escapes_and_malformed_skipped_json(monkeypatch):
    monkeypatch.setattr(profile_timeline, "_READ_CHUNK", 32)
    monkeypatch.setattr(profile_timeline, "_BATCH_CHARS", 24)
    monkeypatch.setattr(profile_timeline, "_SKIP_BATCH_CHARS", 24)

    doc = {
        "padding": 'alpha\\n\\"beta\\"\\u0041\\u0042 🚀内核测试 }, {"fake":1}',
        "traceEvents": [
            {
                "ph": "X",
                "cat": "kernel",
                "name": '🚀op}, {"fake":true}',
                "pid": 0,
                "tid": 1,
                "ts": 10,
                "dur": 5,
                "args": {"nested": [{"a": 1}, {"b": 2}]},
            }
        ],
    }
    raw = json.dumps(doc, ensure_ascii=False).encode("utf-8")
    summary = trace_summary(raw)
    assert summary["operators"][0]["name"] == '🚀op}, {"fake":true}'

    ev = b'[{"ph":"X","cat":"kernel","name":"k","pid":1,"tid":1,"ts":1,"dur":2}]'
    for bad in (
        b'{"padding":"abc\x07def","traceEvents":' + ev + b"}",
        b'{"padding":"abc\\qdef","traceEvents":' + ev + b"}",
        b'{"padding":"abc\\u123g","traceEvents":' + ev + b"}",
        b'{"stackFrames":{"1":{"a":1},},"traceEvents":' + ev + b"}",
        b'{"deviceProperties":[{"a":1},],"traceEvents":' + ev + b"}",
        b'{"traceEvents":' + ev + b',"traceEvents":[]}',
        b'{"distributedInfo":{"rank":0},"traceEvents":' + ev + b',"distributedInfo":{"rank":1}}',
        b'{"traceEvents":[{"ph":"X","cat":"kernel","name":"k","pid":1,"tid":1,"ts":1,"dur":2},]}',
    ):
        with pytest.raises(ValueError):
            trace_summary(bad)


@pytest.mark.parametrize(
    "bad_event",
    [
        '{"ph":"X","cat":"kernel","name":"bad","pid":1,"tid":1,"ts":'
        + "1"
        + "0" * 400
        + ',"dur":1.0}',
        '{"ph":"X","cat":"kernel","name":"bad","pid":1,"tid":1,"ts":1.0,"dur":'
        + "1"
        + "0" * 400
        + "}",
        '{"ph":"X","cat":"kernel","name":"bad","pid":1,"tid":1,"ts":-'
        + "1"
        + "0" * 400
        + ',"dur":1.0}',
    ],
)
def test_compile_profile_trace_ignores_huge_int_float_overflow_events(bad_event: str):
    good = '{"ph":"X","cat":"kernel","name":"ok","pid":1,"tid":1,"ts":1,"dur":2}'
    raw = ('{"traceEvents":[' + bad_event + "," + good + "]}").encode("utf-8")
    overview = chrome_trace_overview(raw, compressed=False)
    assert overview["event_count"] == 1
    assert overview["start_us"] == 1
    assert overview["duration_us"] == 2


def test_torch_npu_large_field_byte_budget_triggers_pass2_fallback(monkeypatch):
    large_name_a = "op_alpha_" + ("a" * 200_000)
    large_name_b = "op_beta_" + ("b" * 200_000)
    large_name_c = "op_gamma_" + ("c" * 200_000)
    doc = {
        "distributedInfo": {"rank": 3},
        "traceEvents": [
            {
                "ph": "X",
                "cat": "operator",
                "name": large_name_a,
                "pid": 100,
                "tid": 1,
                "ts": "1000.5",
                "dur": 5.0,
            },
            {
                "ph": "X",
                "name": large_name_b,
                "pid": 12,
                "tid": 2,
                "ts": "1010.0",
                "dur": 4.0,
            },
            {
                "ph": "X",
                "cat": "operator",
                "name": large_name_c,
                "pid": 100,
                "tid": 1,
                "ts": "1020.0",
                "dur": 3.0,
            },
            {
                "ph": "M",
                "name": "process_name",
                "pid": 12,
                "args": {"name": "Ascend Hardware"},
            },
        ],
    }
    raw = gzip.compress(json.dumps(doc).encode("utf-8"), compresslevel=1, mtime=0)
    real_iter = archive_decoder.iter_compressed_profile_events

    single_calls = []

    def spy_single(data, *, metadata):
        single_calls.append(dict(metadata))
        return real_iter(data, metadata=metadata)

    monkeypatch.setattr(archive_decoder, "iter_compressed_profile_events", spy_single)
    expected_v1 = torch_npu(raw)
    expected_v2 = torch_npu_v2(raw)
    assert single_calls == [{}, {"distributedInfo": None}]

    fallback_calls = []

    def spy_fallback(data, *, metadata):
        fallback_calls.append(dict(metadata))
        return real_iter(data, metadata=metadata)

    monkeypatch.setattr(archive_decoder, "iter_compressed_profile_events", spy_fallback)
    monkeypatch.setattr(archive_decoder, "_MAX_TORCH_NPU_BUFFER_BYTES", 350_000)
    got_v1 = torch_npu(raw)
    got_v2 = torch_npu_v2(raw)
    assert fallback_calls == [{}, {}, {"distributedInfo": None}, {}]
    assert json.dumps(got_v1, sort_keys=True) == json.dumps(expected_v1, sort_keys=True)
    assert json.dumps(got_v2, sort_keys=True) == json.dumps(expected_v2, sort_keys=True)

    nested_doc = [
        {
            "ph": "X",
            "cat": "operator",
            "name": "ok",
            "pid": 100,
            "tid": 1,
            "ts": "1000.0",
            "dur": 5.0,
            "args": {"device": {"nested": "x" * 100}},
        }
    ]
    nested_calls = []

    def spy_nested(data, *, metadata):
        nested_calls.append(dict(metadata))
        return real_iter(data, metadata=metadata)

    monkeypatch.setattr(archive_decoder, "iter_compressed_profile_events", spy_nested)
    monkeypatch.setattr(archive_decoder, "_MAX_TORCH_NPU_BUFFER_BYTES", 8 << 20)
    nested_summary = torch_npu(json.dumps(nested_doc).encode("utf-8"))
    assert len(nested_calls) == 2
    assert nested_summary["operators"][0]["name"] == "ok"


def test_golden_parity_against_pinned_baseline_875c89fd_digests(monkeypatch):
    stack_frames = _make_stack_frames(2000)
    kineto_doc = {
        "schemaVersion": 1,
        "stackFrames": stack_frames,
        "distributedInfo": {"rank": 1},
        "traceEvents": [
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": "decode_step",
                "pid": 100,
                "tid": 101,
                "ts": 0,
                "dur": 60.0,
            },
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": "host_preparation",
                "pid": 100,
                "tid": 101,
                "ts": 2,
                "dur": 3,
            },
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::mm",
                "pid": 100,
                "tid": 101,
                "ts": 1,
                "dur": 8.5,
                "args": {"Input Dims": [[8, 64], [64, 64]]},
            },
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": 100,
                "tid": 101,
                "ts": 10,
                "dur": 1.5,
            },
            {
                "ph": "X",
                "cat": "kernel",
                "name": "gemm_f16",
                "pid": 100,
                "tid": 7,
                "ts": 0,
                "dur": 2.0,
                "args": {"device": 0},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "name": "ncclAllReduce",
                "pid": 100,
                "tid": 8,
                "ts": 10,
                "dur": 5.0,
                "args": {"device": 0},
            },
            {
                "ph": "X",
                "cat": "gpu_memcpy",
                "name": "Memcpy DtoD",
                "pid": 100,
                "tid": 8,
                "ts": 15,
                "dur": 5,
                "args": {"device": 0, "bytes": 4096},
            },
            {
                "ph": "X",
                "cat": "gpu_memset",
                "name": "Memset",
                "pid": 100,
                "tid": 9,
                "ts": 12.0,
                "dur": 4.0,
                "args": {"device": 0},
            },
            {
                "ph": "s",
                "cat": "ac2g",
                "name": "ac2g",
                "id": 1,
                "pid": 100,
                "tid": 101,
                "ts": 11,
            },
        ],
    }
    k_raw = json.dumps(kineto_doc, separators=(",", ":")).encode("utf-8")
    k_gz = gzip.compress(k_raw, compresslevel=1, mtime=0)

    expected_kineto_summary = "445f8f62bea96e57770cf98262bc153e0979c23677733db917ec88a720829ec0"
    expected_kineto_overview = "20225fb847c56a5fc7b6ee590870c3d7491e2de95041ffb0b9338d7650a91c3f"
    expected_kineto_compiled_json = (
        "957c1353f542ad221edfa2d9bf9bf322405ac8f27f39a63bf65a896cfdc5cfaa"
    )

    compiled_artifacts = []
    for wire, is_gz in ((k_raw, False), (k_gz, True)):
        sum_bytes = json.dumps(
            summarize(wire), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        assert hashlib.sha256(sum_bytes).hexdigest() == expected_kineto_summary
        ov, compiled = compile_profile_trace(wire, is_gz)
        ov_bytes = json.dumps(ov, sort_keys=True, separators=(",", ":")).encode("utf-8")
        assert hashlib.sha256(ov_bytes).hexdigest() == expected_kineto_overview
        assert hashlib.sha256(gzip.decompress(compiled)).hexdigest() == (
            expected_kineto_compiled_json
        )
        compiled_artifacts.append(compiled)
    assert compiled_artifacts[0] == compiled_artifacts[1]

    npu_doc = {**_tricky_torch_npu_doc(), "stackFrames": stack_frames}
    npu_gz = gzip.compress(
        json.dumps(npu_doc, separators=(",", ":")).encode("utf-8"), compresslevel=1, mtime=0
    )
    expected_npu_v1 = "82859fbe5a538a898f31fb537fa429c47b07ca4f082570d9c49e05960f894eac"
    expected_npu_v2 = "419e8ca721323d5cac7689536961fa3b2976d89e11cd5d7c4526396af532c163"

    for cap in (32_768, 2, 0):
        monkeypatch.setattr(archive_decoder, "_MAX_TORCH_NPU_BUFFER", cap)
        v1_bytes = json.dumps(
            torch_npu(npu_gz), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        v2_bytes = json.dumps(
            torch_npu_v2(npu_gz), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        assert hashlib.sha256(v1_bytes).hexdigest() == expected_npu_v1
        assert hashlib.sha256(v2_bytes).hexdigest() == expected_npu_v2
