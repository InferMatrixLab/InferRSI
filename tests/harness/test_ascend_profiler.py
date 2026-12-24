"""CPU contract and frozen golden tests for torch-npu-dir-tar-v1."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from inferrsi.harness.analyzer import replay_profile
from inferrsi.harness.profiler import decode_profile, project
from inferrsi.harness.profiler.capture import HttpCapture, capture_session, collect_traces
from inferrsi.harness.profiler.decoders import archive as archive_decoder
from inferrsi.harness.profiler.decoders import decode_bytes
from inferrsi.harness.profiler.decoders.archive import MAX_TRACES
from inferrsi.harness.profiler.plan import ProfilerPlan
from inferrsi.harness.records.profile_evidence import (
    MAX_PLANNED_RAW_BYTES,
    DecoderVersion,
    ProfileReceipt,
    decode_profile_trace,
    raw_limit,
    retain_profile,
)

_RANK0_TRACE = {
    "distributedInfo": {"rank": 0},
    "traceEvents": [
        {"ph": "M", "name": "process_name", "pid": 12, "args": {"name": "Ascend Hardware"}},
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "prefill",
            "pid": 1,
            "tid": 1,
            "ts": 0,
            "dur": 30,
        },
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 2, "dur": 4},
        {"ph": "X", "name": "PROFILING_ENABLE", "pid": 12, "tid": 2, "ts": 8, "dur": 1},
        {"ph": "X", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 4},
        {"ph": "X", "name": "HCCL_AllReduce", "pid": 12, "tid": 2, "ts": 16, "dur": 2},
    ],
}

_RANK1_TRACE = {
    "distributedInfo": {"rank": 1},
    "traceEvents": [
        {"ph": "M", "name": "process_name", "pid": 24, "args": {"name": "Device Hardware"}},
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": "prefill",
            "pid": 2,
            "tid": 1,
            "ts": 0,
            "dur": 40,
        },
        {
            "ph": "X",
            "cat": "operator",
            "name": "aten::add",
            "pid": 2,
            "tid": 1,
            "ts": 4,
            "dur": 4,
        },
        {"ph": "X", "name": "MatMul", "pid": 24, "tid": 3, "ts": 10, "dur": 4},
        {
            "ph": "X",
            "name": "MemcpyD2D",
            "pid": 24,
            "tid": 3,
            "ts": 16,
            "dur": 2,
            "args": {"bytes": 1024},
        },
    ],
}

_SIDECAR_JSON = {
    "config": {"common_config": {"rank_id": 0}},
    "profiler_info": True,
}

_RANK0_GOLDEN_SUMMARY = {
    "decoder_version": "torch-npu-trace-v1",
    "scopes": [
        {"domain": "host", "pid": "1", "tid": "1", "path": ["prefill"], "total_us": 30},
    ],
    "operators": [
        {"kind": "device", "name": "MatMul", "self_us": 4, "calls": 1},
        {"kind": "host", "name": "aten::mm", "self_us": 4, "calls": 1},
        {"kind": "device", "name": "HCCL_AllReduce", "self_us": 2, "calls": 1},
    ],
    "devices": [
        {
            "pid": "12",
            "device": "12",
            "start_us": 10,
            "end_us": 18,
            "category_us": {"communication": 2, "compute": 4, "idle": 2},
            "category_shares": {"communication": 0.25, "compute": 0.5, "idle": 0.25},
            "idle_gap_count": 1,
            "longest_idle_gaps_us": [[14, 16]],
            "idle_with_host_preparation_us": None,
        }
    ],
    "host_lanes": [{"pid": "1", "tid": "1", "busy_us": 4, "busy_share": 1.0}],
    "counters": {},
    "coverage": {
        "clock": "ascend_trace_us",
        "ignored_events": 1,
        "incomplete_events": 0,
        "lanes": [["1", "1"], ["12", "2"]],
        "notes": ["host_preparation_alignment_unavailable"],
        "omitted_operator_groups": 0,
        "operator_lanes_complete": True,
        "rank": None,
        "scopes_complete": True,
    },
}

_RANK1_GOLDEN_SUMMARY = {
    "decoder_version": "torch-npu-trace-v1",
    "scopes": [
        {"domain": "host", "pid": "2", "tid": "1", "path": ["prefill"], "total_us": 40},
    ],
    "operators": [
        {"kind": "device", "name": "MatMul", "self_us": 4, "calls": 1},
        {"kind": "host", "name": "aten::add", "self_us": 4, "calls": 1},
    ],
    "devices": [
        {
            "pid": "24",
            "device": "24",
            "start_us": 10,
            "end_us": 18,
            "category_us": {"compute": 4, "copy": 2, "idle": 2},
            "category_shares": {"compute": 0.5, "copy": 0.25, "idle": 0.25},
            "idle_gap_count": 1,
            "longest_idle_gaps_us": [[14, 16]],
            "idle_with_host_preparation_us": None,
        }
    ],
    "host_lanes": [{"pid": "2", "tid": "1", "busy_us": 4, "busy_share": 1.0}],
    "counters": {"copied_bytes": 1024},
    "coverage": {
        "clock": "ascend_trace_us",
        "ignored_events": 1,
        "incomplete_events": 0,
        "lanes": [["2", "1"], ["24", "3"]],
        "notes": ["host_preparation_alignment_unavailable"],
        "omitted_operator_groups": 0,
        "operator_lanes_complete": True,
        "rank": None,
        "scopes_complete": True,
    },
}

_TORCH_NPU_DIR_GOLDEN = {
    "decoder_version": "torch-npu-dir-tar-v1",
    "traces": [
        {
            "member": "worker0_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json",
            "summary": _RANK0_GOLDEN_SUMMARY,
        },
        {
            "member": "worker1_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json",
            "summary": _RANK1_GOLDEN_SUMMARY,
        },
    ],
    "coverage": {
        "clock": "independent_trace_clocks",
        "trace_count": 2,
    },
}


def _settings() -> dict:
    return {
        "commands": {},
        "scenarios": [{"id": "serve", "workload": "formal-serve"}],
    }


def _plan_spec(
    *,
    driver: str = "http",
    backend: str = "torch-npu",
    decoder_version: str = "torch-npu-dir-tar-v1",
    trace_pattern: object = "trace_view.json",
    include_trace_pattern: bool = True,
) -> dict:
    spec = {
        "version": 1,
        "driver": driver,
        "backend": backend,
        "decoder_version": decoder_version,
        "timeout_seconds": 30,
        "max_raw_bytes": 1 << 20,
        "scopes": ["prefill"],
        "workload": "diagnostic-npu",
        "window": {"kind": "requests", "warmup": 1, "active": 1},
    }
    if include_trace_pattern:
        spec["trace_pattern"] = trace_pattern
    return spec


def _start_profiler_http_server(on_stop):
    events: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            events.append(self.path)
            if self.path == "/stop_profile":
                on_stop()
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, events


def _write_multi_rank_traces(trace_root: Path) -> None:
    rank0 = trace_root / "worker0_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json"
    rank1 = trace_root / "worker1_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json"
    sidecar = trace_root / "worker0_ascend_pt/profiler_info_0.json"
    for path, payload in (
        (rank0, _RANK0_TRACE),
        (rank1, _RANK1_TRACE),
        (sidecar, _SIDECAR_JSON),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")


def test_http_capture_torch_npu_dir_packs_ustar_and_matches_frozen_golden(tmp_path):
    attempt_dir = tmp_path / "attempt"
    (attempt_dir / "execution/profile").mkdir(parents=True)
    trace_root = attempt_dir / "traces"
    plan = ProfilerPlan.parse(_plan_spec(), _settings())
    assert plan.decoder is DecoderVersion.TORCH_NPU_DIRECTORY
    assert plan.trace_pattern == "trace_view.json"
    assert raw_limit(plan.decoder) == MAX_PLANNED_RAW_BYTES

    server, thread, http_events = _start_profiler_http_server(
        lambda: _write_multi_rank_traces(trace_root)
    )
    try:
        ready = {
            "profiler": {
                "endpoint": f"http://127.0.0.1:{server.server_port}",
                "trace_directory": "traces",
            }
        }
        binding = {"run_id": "capture-npu-dir-01", "attempt_id": "attempt-01"}
        driver = HttpCapture(plan, ready, attempt_dir, time.monotonic() + 30)

        def run_phase(name, extra):
            return {
                "binding": binding,
                "status": "completed",
                "workload": extra["INFERRSI_PROFILE_WORKLOAD"],
                "window": json.loads(extra["INFERRSI_PROFILE_WINDOW"]),
            }

        result = capture_session(plan, driver, attempt_dir, binding, run_phase)
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert http_events == ["/start_profile", "/stop_profile"]
    assert result["status"] == "completed"
    assert result["profile_evidence"]["decoder_version"] == "torch-npu-dir-tar-v1"

    raw_path = attempt_dir / result["profile_evidence"]["raw_artifact"]
    packed = raw_path.read_bytes()
    assert collect_traces(trace_root, plan.limit, archive=True, pattern="trace_view.json") == packed

    assert packed[257:265] == tarfile.POSIX_MAGIC
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:") as bundle:
        members = bundle.getmembers()
        assert all(not member.pax_headers and member.mtime == 0 for member in members)
        names = [member.name for member in members]
        assert names == [
            "worker0_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json",
            "worker1_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json",
        ]

    decoded = decode_bytes(packed, DecoderVersion.TORCH_NPU_DIRECTORY)
    assert decoded == _TORCH_NPU_DIR_GOLDEN
    assert decoded["decoder_version"] == "torch-npu-dir-tar-v1"
    assert decoded["coverage"]["trace_count"] == 2
    assert all(entry["summary"]["coverage"]["rank"] is None for entry in decoded["traces"])

    campaign_root = tmp_path / "campaign"
    campaign_root.mkdir()
    receipt = ProfileReceipt(
        capture_id="capture-npu-dir-01",
        attempt_id="attempt-01",
        service_id="service-01",
        revision="rev-01",
        metric=plan.metric,
        unit=plan.unit,
        capture_started_at="2026-01-01T00:00:00Z",
        capture_ended_at="2026-01-01T00:00:01Z",
        artifact_ready_at="2026-01-01T00:00:02Z",
        raw_sha256=hashlib.sha256(packed).hexdigest(),
        decoder_version=DecoderVersion.TORCH_NPU_DIRECTORY.value,
    )
    with pytest.raises(ValueError, match="registered decoder"):
        decode_profile_trace(packed, receipt)
    retain_profile(campaign_root, raw_path, receipt, decode=decode_profile)
    assert replay_profile(campaign_root, receipt) == _TORCH_NPU_DIR_GOLDEN

    with pytest.raises(ValueError, match="one selected trace"):
        project(decoded, ["prefill"])
    assert project(decoded["traces"][0]["summary"], ["prefill"]) == {
        "breakdown": {"prefill": 30},
        "counters": {},
    }
    assert project(decoded["traces"][1]["summary"], ["prefill"]) == {
        "breakdown": {"prefill": 40},
        "counters": {"copied_bytes": 1024},
    }


def test_legacy_torch_npu_v1_invariance_and_empty_metadata(monkeypatch, tmp_path):
    observed_metadata: list[dict | None] = []
    real_iter = archive_decoder.iter_compressed_profile_events

    def spy_iter(raw, *, metadata=None):
        observed_metadata.append(metadata)
        return real_iter(raw, metadata=metadata)

    monkeypatch.setattr(archive_decoder, "iter_compressed_profile_events", spy_iter)

    rank0_bytes = json.dumps(_RANK0_TRACE).encode("utf-8")
    v1_summary = decode_bytes(rank0_bytes, DecoderVersion.TORCH_NPU)
    assert v1_summary == _RANK0_GOLDEN_SUMMARY
    assert observed_metadata and all(meta == {} for meta in observed_metadata)

    trace_root = tmp_path / "traces"
    _write_multi_rank_traces(trace_root)
    packed = collect_traces(trace_root, 1 << 20, archive=True, pattern="trace_view.json")
    observed_metadata.clear()
    dir_summary = decode_bytes(packed, DecoderVersion.TORCH_NPU_DIRECTORY)
    assert dir_summary["traces"][0]["summary"] == v1_summary
    assert dir_summary["traces"][1]["summary"] == _RANK1_GOLDEN_SUMMARY
    assert observed_metadata and all(meta == {} for meta in observed_metadata)


def test_torch_npu_directory_requires_explicit_trace_pattern():
    with pytest.raises(ValueError, match="trace_pattern"):
        ProfilerPlan.parse(_plan_spec(include_trace_pattern=False), _settings())
    with pytest.raises(ValueError, match="trace_pattern"):
        ProfilerPlan.parse(_plan_spec(trace_pattern=None), _settings())
    with pytest.raises(ValueError, match="trace_pattern"):
        ProfilerPlan(
            driver="http",
            backend="torch-npu",
            decoder=DecoderVersion.TORCH_NPU_DIRECTORY,
            workload="diagnostic-npu",
            window={"kind": "requests", "warmup": 1, "active": 1},
            scopes=(),
            timeout=30,
            limit=1 << 20,
            options={},
            metric="duration",
            unit="us",
            trace_pattern=None,
        )
    with pytest.raises(ValueError, match="unsupported wrap decoder"):
        ProfilerPlan.parse(_plan_spec(driver="wrap"), _settings())


@pytest.mark.parametrize(
    "bad_pattern",
    [
        "",
        "   ",
        None,
        123,
        "sub/trace_view.json",
        "/trace_view.json",
        "sub\\trace_view.json",
        "..",
        "../trace_view.json",
        "trace..view.json",
        "trace\n.json",
        "trace\r.json",
        "trace\x00.json",
        "trace\t.json",
        "trace\x7f.json",
        "trace\x85.json",
        "a" * 129,
    ],
)
def test_invalid_trace_pattern_fails_closed(tmp_path, bad_pattern):
    for decoder_version in ("torch-npu-dir-tar-v1", "kineto-dir-tar-v1"):
        with pytest.raises(ValueError, match="trace_pattern"):
            ProfilerPlan.parse(
                _plan_spec(decoder_version=decoder_version, trace_pattern=bad_pattern),
                _settings(),
            )
    if bad_pattern is not None:
        (tmp_path / "trace_view.json").write_text(json.dumps(_RANK0_TRACE), encoding="utf-8")
        with pytest.raises(ValueError, match="trace_pattern"):
            collect_traces(tmp_path, 1 << 20, archive=True, pattern=bad_pattern)


def test_trace_pattern_accepts_max_length_128():
    max_len_pattern = "a" * 123 + ".json"
    assert len(max_len_pattern) == 128
    plan = ProfilerPlan.parse(_plan_spec(trace_pattern=max_len_pattern), _settings())
    assert plan.trace_pattern == max_len_pattern


@pytest.mark.parametrize(
    ("include_trace_pattern", "trace_pattern"),
    [(False, None), (True, "trace_view.json")],
    ids=["no-pattern", "explicit-pattern"],
)
def test_torch_npu_single_trace_still_fails_closed_on_multiple_files(
    tmp_path, include_trace_pattern, trace_pattern
):
    attempt_dir = tmp_path / "attempt"
    (attempt_dir / "execution/profile").mkdir(parents=True)
    trace_root = attempt_dir / "traces"
    plan = ProfilerPlan.parse(
        _plan_spec(
            decoder_version="torch-npu-trace-v1",
            trace_pattern=trace_pattern,
            include_trace_pattern=include_trace_pattern,
        ),
        _settings(),
    )
    server, thread, _ = _start_profiler_http_server(lambda: _write_multi_rank_traces(trace_root))
    try:
        ready = {
            "profiler": {
                "endpoint": f"http://127.0.0.1:{server.server_port}",
                "trace_directory": "traces",
            }
        }
        driver = HttpCapture(plan, ready, attempt_dir, time.monotonic() + 30)
        driver.start()
        with pytest.raises(ValueError, match="unexpected trace file count"):
            driver.stop({"status": "completed"}, lambda raw: {"raw": raw})
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_torch_npu_single_trace_has_no_implicit_sidecar_filtering(tmp_path):
    trace_root = tmp_path / "traces"
    (trace_root / "worker0").mkdir(parents=True)
    (trace_root / "worker0/trace_view.json").write_text(json.dumps(_RANK0_TRACE), encoding="utf-8")
    (trace_root / "worker0/profiler_info_0.json").write_text(
        json.dumps(_SIDECAR_JSON), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected trace file count"):
        collect_traces(trace_root, 1 << 20, archive=False, pattern=None)


def test_collect_traces_fails_closed_on_zero_matches_and_over_max_traces(tmp_path):
    assert MAX_TRACES == 32

    only_sidecars = tmp_path / "only-sidecars"
    only_sidecars.mkdir()
    (only_sidecars / "profiler_info_0.json").write_text(
        json.dumps(_SIDECAR_JSON), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected trace file count"):
        collect_traces(only_sidecars, 1 << 20, archive=True, pattern="trace_view.json")

    dir_segment = tmp_path / "dir-segment"
    (dir_segment / "trace_view").mkdir(parents=True)
    (dir_segment / "trace_view/other.json").write_text(json.dumps(_RANK0_TRACE), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected trace file count"):
        collect_traces(dir_segment, 1 << 20, archive=True, pattern="trace_view*")

    bounded = tmp_path / "bounded"
    trace_bytes = json.dumps(_RANK0_TRACE).encode("utf-8")
    for idx in range(MAX_TRACES):
        rank_dir = bounded / f"rank_{idx:02d}"
        rank_dir.mkdir(parents=True)
        (rank_dir / "trace_view.json").write_bytes(trace_bytes)
    (bounded / "profiler_info_0.json").write_text(json.dumps(_SIDECAR_JSON), encoding="utf-8")

    packed = collect_traces(bounded, 4 << 20, archive=True, pattern="trace_view.json")
    assert decode_bytes(packed, DecoderVersion.TORCH_NPU_DIRECTORY)["coverage"]["trace_count"] == 32

    overflow = bounded / "rank_32"
    overflow.mkdir()
    (overflow / "trace_view.json").write_bytes(trace_bytes)
    with pytest.raises(ValueError, match="exceeds limit"):
        collect_traces(bounded, 4 << 20, archive=True, pattern="trace_view.json")


def test_legacy_profiler_plan_and_driver_constraints():
    legacy_spec = {
        "version": 1,
        "backend": "torch-cuda",
        "driver": "http",
        "decoder_version": "kineto-dir-tar-v1",
        "workload": "diagnostic-legacy",
        "window": {"kind": "requests", "warmup": 1, "active": 2},
        "scopes": ["stage0"],
        "timeout_seconds": 30,
        "max_raw_bytes": 1 << 20,
        "metric": "duration",
        "unit": "us",
        "activities": ["cpu", "device"],
        "record_shapes": True,
        "with_stack": False,
    }
    plan = ProfilerPlan.parse(legacy_spec, _settings())
    assert plan.trace_pattern is None
    assert plan.decoder == DecoderVersion.KINETO_DIRECTORY

    npu_http_plan = ProfilerPlan.parse(_plan_spec(), _settings())
    assert npu_http_plan.driver == "http"
    assert npu_http_plan.decoder == DecoderVersion.TORCH_NPU_DIRECTORY
    assert npu_http_plan.trace_pattern == "trace_view.json"

    for bad_driver in ("script", "wrap"):
        with pytest.raises(ValueError):
            ProfilerPlan.parse(_plan_spec(driver=bad_driver), _settings())
        with pytest.raises(ValueError, match="http capture driver"):
            ProfilerPlan(
                driver=bad_driver,
                backend="torch-npu",
                decoder=DecoderVersion.TORCH_NPU_DIRECTORY,
                workload="diagnostic",
                window={"kind": "requests", "active": 1},
                scopes=("stage0",),
                timeout=30,
                limit=1 << 20,
                options={},
                metric="duration",
                unit="us",
                trace_pattern="trace_view.json",
            )


def test_torch_npu_dir_tar_v1_rejects_sidecar_member_without_pattern(tmp_path):
    trace_root = tmp_path / "traces"
    _write_multi_rank_traces(trace_root)
    unfiltered = collect_traces(trace_root, 1 << 20, archive=True, pattern=None)
    with pytest.raises(ValueError):
        decode_bytes(unfiltered, DecoderVersion.TORCH_NPU_DIRECTORY)


def _tar_member_bytes(members: dict[str, dict]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tar:
        for name, payload in members.items():
            raw = json.dumps(payload).encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def test_torch_npu_v2_rank_attribution_and_v1_invariance():
    raw0 = json.dumps(_RANK0_TRACE).encode("utf-8")
    v1 = decode_bytes(raw0, DecoderVersion.TORCH_NPU)
    v2 = decode_bytes(raw0, DecoderVersion.TORCH_NPU_V2)
    assert v1 == _RANK0_GOLDEN_SUMMARY
    assert v1["coverage"]["rank"] is None
    assert v2["decoder_version"] == "torch-npu-trace-v2"
    assert v2["coverage"]["rank"] == 0
    assert project(v2, ["prefill"])["breakdown"] == {"prefill": 30}

    no_rank = {k: v for k, v in _RANK0_TRACE.items() if k != "distributedInfo"}
    v2_no_rank = decode_bytes(json.dumps(no_rank).encode("utf-8"), DecoderVersion.TORCH_NPU_V2)
    assert v2_no_rank["coverage"]["rank"] is None


@pytest.mark.parametrize("bad_rank", [True, False, -1, "0", 1.5, [0]])
def test_torch_npu_v2_rejects_invalid_distributed_rank(bad_rank):
    bad_trace = {**_RANK0_TRACE, "distributedInfo": {"rank": bad_rank}}
    raw = json.dumps(bad_trace).encode("utf-8")
    with pytest.raises(ValueError, match="invalid distributed trace rank"):
        decode_bytes(raw, DecoderVersion.TORCH_NPU_V2)
    archive_raw = _tar_member_bytes({"worker0/trace_view.json": bad_trace})
    with pytest.raises(ValueError, match="invalid distributed trace rank"):
        decode_bytes(archive_raw, DecoderVersion.TORCH_NPU_DIRECTORY_V2)


def test_torch_npu_dir_tar_v2_plan_requires_http_and_trace_pattern():
    spec_v2 = _plan_spec(decoder_version="torch-npu-dir-tar-v2")
    plan = ProfilerPlan.parse(spec_v2, _settings())
    assert plan.decoder == DecoderVersion.TORCH_NPU_DIRECTORY_V2
    assert plan.trace_pattern == "trace_view.json"

    missing_pattern = {k: v for k, v in spec_v2.items() if k != "trace_pattern"}
    with pytest.raises(ValueError, match="explicit trace_pattern"):
        ProfilerPlan.parse(missing_pattern, _settings())
    with pytest.raises(ValueError):
        ProfilerPlan.parse(_plan_spec(driver="script", decoder_version="torch-npu-dir-tar-v2"),
                           _settings())


def test_select_trace_rank_selection_and_rejections():
    from inferrsi.harness.profiler import select_trace

    archive_raw = _tar_member_bytes({
        "ts100_w0/trace_view.json": _RANK0_TRACE,
        "ts100_w1/trace_view.json": _RANK1_TRACE,
    })
    archive_summary = decode_bytes(archive_raw, DecoderVersion.TORCH_NPU_DIRECTORY_V2)
    member, trace = select_trace(archive_summary, rank="1")
    assert member == "ts100_w1/trace_view.json"
    assert trace["coverage"]["rank"] == 1

    with pytest.raises(ValueError, match="does not match"):
        select_trace(archive_summary, member="ts100_w0/trace_view.json", rank="1")
    with pytest.raises(ValueError, match="unambiguous"):
        select_trace(archive_summary, rank="2")
    with pytest.raises(ValueError, match="boolean"):
        select_trace(archive_summary, rank=True)

    dup_raw = _tar_member_bytes({
        "a/trace_view.json": _RANK0_TRACE,
        "b/trace_view.json": _RANK0_TRACE,
    })
    dup_summary = decode_bytes(dup_raw, DecoderVersion.TORCH_NPU_DIRECTORY_V2)
    with pytest.raises(ValueError, match="unambiguous"):
        select_trace(dup_summary, rank="0")

    v1_summary = decode_bytes(archive_raw, DecoderVersion.TORCH_NPU_DIRECTORY)
    with pytest.raises(ValueError, match="unambiguous"):
        select_trace(v1_summary, rank="None")


def test_torch_npu_dir_tar_v2_cross_prefix_compare_suggestions_and_panels(tmp_path):
    from inferrsi.apps.views.profile_report import profile_panels
    from inferrsi.harness.analyzer.attribution import suggestions
    from inferrsi.harness.analyzer.profile_diagnostics import compare_manifest

    cand_rank0 = json.loads(json.dumps(_RANK0_TRACE))
    cand_rank0["traceEvents"][1]["dur"] = 18

    root = tmp_path / "campaign"
    root.mkdir()
    bindings = {}
    baseline_caps, candidate_caps = [], []

    for arm, rev, prefix, trace0 in (
        ("baseline", "rev-base", "runA_ts1000", _RANK0_TRACE),
        ("candidate", "rev-cand", "runB_ts9999", cand_rank0),
    ):
        for rep in (1, 2):
            raw = _tar_member_bytes({
                f"{prefix}_r{rep}_w0/trace_view.json": trace0,
                f"{prefix}_r{rep}_w1/trace_view.json": _RANK1_TRACE,
            })
            src = tmp_path / f"{arm}-{rep}.tar"
            src.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            cap_id = f"cap-{arm}-{rep}"
            att_id = f"att-{arm}-{rep}"
            receipt = ProfileReceipt(
                capture_id=cap_id,
                attempt_id=att_id,
                service_id="svc-1",
                revision=rev,
                metric="duration",
                unit="us",
                capture_started_at="2026-12-10T00:00:00Z",
                capture_ended_at="2026-12-10T00:00:01Z",
                artifact_ready_at="2026-12-10T00:00:02Z",
                raw_sha256=digest,
                decoder_version=DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
            )
            retain_profile(root, src, receipt, decode=decode_profile)
            entry = {
                "capture_id": cap_id,
                "repetition": rep,
                "comparison": "cmp-rank0",
                "workload": "diag-prefill",
                "rank": "0",
                "clock": "ascend_trace_us",
                "window": "active=2",
            }
            bindings[att_id] = {**entry, "revision": rev}
            (baseline_caps if arm == "baseline" else candidate_caps).append(entry)

    bindings_path = root / "profile-evidence" / "diagnostic-bindings.json"
    bindings_bytes = json.dumps(bindings, sort_keys=True).encode("utf-8")
    bindings_path.write_bytes(bindings_bytes)
    bindings_sha = hashlib.sha256(bindings_bytes).hexdigest()

    manifest = {
        "baseline_revision": "rev-base",
        "candidate_revision": "rev-cand",
        "repetitions": [1, 2],
        "scopes": ["prefill"],
        "reference_regions": [],
        "baseline": baseline_caps,
        "candidate": candidate_caps,
    }
    report = compare_manifest(
        root, manifest, bindings_sha256=bindings_sha, include_analysis=True,
    )
    assert report["analysis_report"]["status"] == "available", report
    refs = report["analysis_report"]["evidence_references"]
    assert {r["member"] for r in refs} == {
        "runA_ts1000_r1_w0/trace_view.json",
        "runA_ts1000_r2_w0/trace_view.json",
        "runB_ts9999_r1_w0/trace_view.json",
        "runB_ts9999_r2_w0/trace_view.json",
    }

    cand_receipt = ProfileReceipt(
        capture_id="cap-candidate-1",
        attempt_id="att-candidate-1",
        service_id="svc-1",
        revision="rev-cand",
        metric="duration",
        unit="us",
        capture_started_at="2026-12-10T00:00:00Z",
        capture_ended_at="2026-12-10T00:00:01Z",
        artifact_ready_at="2026-12-10T00:00:02Z",
        raw_sha256=hashlib.sha256((tmp_path / "candidate-1.tar").read_bytes()).hexdigest(),
        decoder_version=DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
    )
    decoded = replay_profile(root, cand_receipt)
    suggs = suggestions(decoded, "cap-candidate-1", cand_receipt.raw_sha256)
    assert {s["evidence"]["rank"] for s in suggs} == {0, 1}
    panels = profile_panels(root, [{"profiling": {"capture_id": "cap-candidate-1"}}])
    assert {t["rank"] for t in panels["cap-candidate-1"]["traces"]} == {0, 1}


def test_summarize_archive_ranked_kineto_and_torch_npu_v2():
    from inferrsi.harness.profiler import summarize_archive

    kineto_rank0 = {
        "distributedInfo": {"rank": 0},
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "gemm", "pid": 1, "tid": 1, "ts": 100, "dur": 10},
        ],
    }
    kineto_rank1 = {
        "distributedInfo": {"rank": 1},
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "gemm", "pid": 2, "tid": 1, "ts": 5000, "dur": 25},
        ],
    }
    kineto_archive = decode_bytes(
        _tar_member_bytes({"r0.json": kineto_rank0, "r1.json": kineto_rank1}),
        DecoderVersion.KINETO_DIRECTORY,
    )
    kineto_cross = summarize_archive(kineto_archive)
    assert kineto_cross["decoder_version"] == "kineto-dir-tar-v1"
    assert kineto_cross["formal_evidence"] is False
    assert kineto_cross["duration_metric"] == "device_active_us"
    assert kineto_cross["straggler_member"] == "r1.json"
    assert kineto_cross["straggler_rank"] == 1
    assert kineto_cross["distribution"] == {
        "observed_member_count": 2,
        "min_us": 10.0,
        "median_us": 17.5,
        "max_us": 25.0,
        "imbalance_ratio": pytest.approx(25.0 / 17.5),
    }
    assert kineto_cross["coverage"] == {
        "clock": "independent_trace_clocks",
        "trace_count": 2,
        "ranks_observed": [0, 1],
        "duplicate_ranks": [],
        "members_without_device_activity": [],
        "members_with_suppressed_device_activity": [],
    }

    slow_rank1 = json.loads(json.dumps(_RANK1_TRACE))
    slow_rank1["traceEvents"][4]["dur"] = 14
    rank2_trace = json.loads(json.dumps(_RANK0_TRACE))
    rank2_trace["distributedInfo"] = {"rank": 2}
    npu_v2_archive = decode_bytes(
        _tar_member_bytes(
            {
                "w0/trace_view.json": _RANK0_TRACE,
                "w1/trace_view.json": slow_rank1,
                "w2/trace_view.json": rank2_trace,
            }
        ),
        DecoderVersion.TORCH_NPU_DIRECTORY_V2,
    )
    npu_v2_cross = summarize_archive(npu_v2_archive)
    assert npu_v2_cross["decoder_version"] == "torch-npu-dir-tar-v2"
    assert npu_v2_cross["formal_evidence"] is False
    assert npu_v2_cross["straggler_member"] == "w1/trace_view.json"
    assert npu_v2_cross["straggler_rank"] == 1
    assert npu_v2_cross["distribution"] == {
        "observed_member_count": 3,
        "min_us": 6.0,
        "median_us": 6.0,
        "max_us": 18.0,
        "imbalance_ratio": 3.0,
    }
    assert npu_v2_cross["coverage"]["ranks_observed"] == [0, 1, 2]
    assert npu_v2_cross["coverage"]["duplicate_ranks"] == []


def test_summarize_archive_unranked_torch_npu_v1_and_msprof():
    from inferrsi.harness.profiler import summarize_archive

    slower_rank1 = json.loads(json.dumps(_RANK1_TRACE))
    slower_rank1["traceEvents"][4]["dur"] = 8
    v1_archive = decode_bytes(
        _tar_member_bytes(
            {
                "w0/trace_view.json": _RANK0_TRACE,
                "w1/trace_view.json": slower_rank1,
            }
        ),
        DecoderVersion.TORCH_NPU_DIRECTORY,
    )
    v1_cross = summarize_archive(v1_archive)
    assert v1_cross["decoder_version"] == "torch-npu-dir-tar-v1"
    assert v1_cross["formal_evidence"] is False
    assert v1_cross["straggler_member"] == "w1/trace_view.json"
    assert v1_cross["straggler_rank"] is None
    assert v1_cross["distribution"] == {
        "observed_member_count": 2,
        "min_us": 6.0,
        "median_us": 9.0,
        "max_us": 12.0,
        "imbalance_ratio": pytest.approx(12.0 / 9.0),
    }
    assert v1_cross["coverage"] == {
        "clock": "independent_trace_clocks",
        "trace_count": 2,
        "ranks_observed": [],
        "duplicate_ranks": [],
        "members_without_device_activity": [],
        "members_with_suppressed_device_activity": [],
    }

    msprof_a = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": {"name": "Ascend Hardware"}},
        {
            "ph": "X",
            "name": "Add",
            "pid": 12,
            "tid": 1,
            "ts": "1796306809783475.100",
            "dur": 0.04,
        },
    ]
    msprof_b = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": {"name": "Ascend Hardware"}},
        {
            "ph": "X",
            "name": "MatMul",
            "pid": 12,
            "tid": 1,
            "ts": "1796306809783999.200",
            "dur": 0.12,
        },
    ]
    msprof_archive = decode_bytes(
        _tar_member_bytes({"msprof_0.json": msprof_a, "msprof_1.json": msprof_b}),
        DecoderVersion.MSPROF,
    )
    msprof_cross = summarize_archive(msprof_archive)
    assert msprof_cross["decoder_version"] == "msprof-tar-v1"
    assert msprof_cross["straggler_member"] == "msprof_1.json"
    assert msprof_cross["straggler_rank"] is None
    assert msprof_cross["distribution"]["min_us"] == pytest.approx(0.04)
    assert msprof_cross["distribution"]["median_us"] == pytest.approx(0.08)
    assert msprof_cross["distribution"]["max_us"] == pytest.approx(0.12)
    assert msprof_cross["distribution"]["imbalance_ratio"] == pytest.approx(1.5)
    assert msprof_cross["coverage"]["ranks_observed"] == []
    assert msprof_cross["coverage"]["duplicate_ranks"] == []


def test_summarize_archive_multi_row_idle_and_overlap_exact_math():
    from inferrsi.harness.profiler import summarize_archive

    multi_row_member = {
        "distributedInfo": {"rank": 0},
        "traceEvents": [
            {
                "ph": "X",
                "cat": "kernel",
                "name": "gemm_a",
                "pid": 10,
                "tid": 1,
                "ts": 0,
                "dur": 10,
                "args": {"device": 0},
            },
            {
                "ph": "X",
                "cat": "communication",
                "name": "nccl_allreduce",
                "pid": 10,
                "tid": 2,
                "ts": 4,
                "dur": 10,
                "args": {"device": 0},
            },
            {
                "ph": "X",
                "cat": "kernel",
                "name": "gemm_b",
                "pid": 10,
                "tid": 1,
                "ts": 20,
                "dur": 5,
                "args": {"device": 0},
            },
            {
                "ph": "X",
                "cat": "gpu_memcpy",
                "name": "copy_h2d",
                "pid": 10,
                "tid": 3,
                "ts": 5,
                "dur": 5,
                "args": {"device": 1, "bytes": 256},
            },
            {
                "ph": "X",
                "cat": "gpu_memset",
                "name": "memset_zero",
                "pid": 10,
                "tid": 3,
                "ts": 15,
                "dur": 7,
                "args": {"device": 1},
            },
        ],
    }
    shifted_clock_member = {
        "distributedInfo": {"rank": 1},
        "traceEvents": [
            {
                "ph": "X",
                "cat": "kernel",
                "name": "gemm_c",
                "pid": 20,
                "tid": 1,
                "ts": 1_000_000,
                "dur": 10,
                "args": {"device": 0},
            },
        ],
    }
    archive = decode_bytes(
        _tar_member_bytes({"m0.json": multi_row_member, "m1.json": shifted_clock_member}),
        DecoderVersion.KINETO_DIRECTORY,
    )
    m0_devices = archive["traces"][0]["summary"]["devices"]
    assert len(m0_devices) == 2
    assert m0_devices[0]["category_us"] == {
        "communication": 4,
        "compute": 9,
        "idle": 6,
        "overlap": 6,
    }
    assert m0_devices[1]["category_us"] == {"copy": 5, "idle": 5, "memset": 7}
    expected_m0 = sum(
        (row["end_us"] - row["start_us"]) - row["category_us"].get("idle", 0)
        for row in m0_devices
    )
    assert expected_m0 == 31

    cross = summarize_archive(archive)
    assert cross["members"] == [
        {
            "member": "m0.json",
            "rank": 0,
            "device_active_us": 31.0,
            "device_activity_status": "observed",
            "device_row_count": 2,
        },
        {
            "member": "m1.json",
            "rank": 1,
            "device_active_us": 10.0,
            "device_activity_status": "observed",
            "device_row_count": 1,
        },
    ]
    assert cross["distribution"] == {
        "observed_member_count": 2,
        "min_us": 10.0,
        "median_us": 20.5,
        "max_us": 31.0,
        "imbalance_ratio": pytest.approx(31.0 / 20.5),
    }
    assert cross["straggler_member"] == "m0.json"
    assert cross["straggler_rank"] == 0


def test_summarize_archive_suppressed_device_rows_excluded_from_missing_and_distribution():
    from inferrsi.harness.profiler import summarize_archive

    active_0 = {
        "distributedInfo": {"rank": 0},
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "k0", "pid": 1, "tid": 1, "ts": 0, "dur": 10},
        ],
    }
    active_1 = {
        "distributedInfo": {"rank": 1},
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "k1", "pid": 1, "tid": 1, "ts": 0, "dur": 30},
        ],
    }
    suppressed_with_valid = {
        "distributedInfo": {"rank": 2},
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "k2", "pid": 1, "tid": 1, "ts": 0, "dur": 50},
            {"ph": "X", "cat": "kernel", "name": "bad", "pid": 1, "tid": 1, "ts": 60, "dur": 0},
        ],
    }
    suppressed_only_invalid = {
        "distributedInfo": {"rank": 3},
        "traceEvents": [
            {"ph": "X", "cat": "cpu_op", "name": "op", "pid": 1, "tid": 1, "ts": 0, "dur": 5},
            {"ph": "X", "cat": "kernel", "name": "bad", "pid": 1, "tid": 2, "ts": 10, "dur": 0},
        ],
    }
    archive = decode_bytes(
        _tar_member_bytes(
            {
                "m0.json": active_0,
                "m1.json": active_1,
                "m2.json": suppressed_with_valid,
                "m3.json": suppressed_only_invalid,
            }
        ),
        DecoderVersion.KINETO_DIRECTORY,
    )
    assert "incomplete_device_activity" in archive["traces"][2]["summary"]["coverage"]["notes"]
    assert archive["traces"][2]["summary"]["devices"] == []
    assert "incomplete_device_activity" in archive["traces"][3]["summary"]["coverage"]["notes"]
    assert "no_device_activity" in archive["traces"][3]["summary"]["coverage"]["notes"]
    assert archive["traces"][3]["summary"]["devices"] == []

    cross = summarize_archive(archive)
    assert cross["distribution"] == {
        "observed_member_count": 2,
        "min_us": 10.0,
        "median_us": 20.0,
        "max_us": 30.0,
        "imbalance_ratio": 1.5,
    }
    assert cross["straggler_member"] == "m1.json"
    assert cross["straggler_rank"] == 1
    assert cross["coverage"] == {
        "clock": "independent_trace_clocks",
        "trace_count": 4,
        "ranks_observed": [0, 1, 2, 3],
        "duplicate_ranks": [],
        "members_without_device_activity": [],
        "members_with_suppressed_device_activity": ["m2.json", "m3.json"],
    }
    by_member = {row["member"]: row for row in cross["members"]}
    assert by_member["m2.json"]["device_active_us"] is None
    assert by_member["m2.json"]["device_activity_status"] == "suppressed"
    assert by_member["m3.json"]["device_active_us"] is None
    assert by_member["m3.json"]["device_activity_status"] == "suppressed"


def test_summarize_archive_no_device_activity_and_zero_median_imbalance_ratio():
    from inferrsi.harness.profiler import summarize_archive

    active_trace = {
        "distributedInfo": {"rank": 0},
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "k0", "pid": 1, "tid": 1, "ts": 0, "dur": 20},
        ],
    }
    host_only_a = {
        "distributedInfo": {"rank": 1},
        "traceEvents": [
            {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 0, "dur": 8},
        ],
    }
    host_only_b = {
        "distributedInfo": {"rank": 2},
        "traceEvents": [
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": "aten::add",
                "pid": 1,
                "tid": 1,
                "ts": 0,
                "dur": 4,
            },
        ],
    }
    mixed = decode_bytes(
        _tar_member_bytes({"active.json": active_trace, "host_only.json": host_only_a}),
        DecoderVersion.KINETO_DIRECTORY,
    )
    mixed_cross = summarize_archive(mixed)
    assert mixed_cross["coverage"]["members_without_device_activity"] == ["host_only.json"]
    assert mixed_cross["coverage"]["members_with_suppressed_device_activity"] == []
    assert mixed_cross["distribution"] == {
        "observed_member_count": 1,
        "min_us": 20.0,
        "median_us": 20.0,
        "max_us": 20.0,
        "imbalance_ratio": 1.0,
    }
    assert mixed_cross["straggler_member"] == "active.json"
    assert mixed_cross["straggler_rank"] == 0

    all_host = decode_bytes(
        _tar_member_bytes({"a.json": host_only_a, "b.json": host_only_b}),
        DecoderVersion.KINETO_DIRECTORY,
    )
    all_host_cross = summarize_archive(all_host)
    assert all_host_cross["coverage"]["members_without_device_activity"] == ["a.json", "b.json"]
    assert all_host_cross["distribution"] == {
        "observed_member_count": 0,
        "min_us": None,
        "median_us": None,
        "max_us": None,
        "imbalance_ratio": None,
    }
    assert all_host_cross["straggler_member"] is None
    assert all_host_cross["straggler_rank"] is None

    zero_median_archive = {
        "decoder_version": DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
        "coverage": {"clock": "independent_trace_clocks", "trace_count": 3},
        "traces": [
            {
                "member": "r0.json",
                "summary": {
                    "devices": [{"start_us": 0, "end_us": 10, "category_us": {"idle": 10}}],
                    "coverage": {"rank": 0, "notes": []},
                },
            },
            {
                "member": "r1.json",
                "summary": {
                    "devices": [{"start_us": 0, "end_us": 10, "category_us": {"idle": 10}}],
                    "coverage": {"rank": 1, "notes": []},
                },
            },
            {
                "member": "r2.json",
                "summary": {
                    "devices": [{"start_us": 0, "end_us": 10, "category_us": {"compute": 10}}],
                    "coverage": {"rank": 2, "notes": []},
                },
            },
        ],
    }
    zero_med_cross = summarize_archive(zero_median_archive)
    assert zero_med_cross["distribution"] == {
        "observed_member_count": 3,
        "min_us": 0.0,
        "median_us": 0.0,
        "max_us": 10.0,
        "imbalance_ratio": None,
    }
    assert zero_med_cross["straggler_member"] == "r2.json"
    assert zero_med_cross["straggler_rank"] == 2
    assert zero_med_cross["coverage"]["members_without_device_activity"] == []


def test_summarize_archive_deterministic_straggler_tie_break_and_order_invariance():
    from inferrsi.harness.profiler import summarize_archive

    tied_ranked = {
        "decoder_version": DecoderVersion.KINETO_DIRECTORY.value,
        "coverage": {"clock": "independent_trace_clocks", "trace_count": 3},
        "traces": [
            {
                "member": "worker_b.json",
                "summary": {
                    "devices": [{"start_us": 0, "end_us": 20, "category_us": {"compute": 20}}],
                    "coverage": {"rank": 1, "notes": []},
                },
            },
            {
                "member": "worker_c.json",
                "summary": {
                    "devices": [{"start_us": 0, "end_us": 10, "category_us": {"compute": 10}}],
                    "coverage": {"rank": 2, "notes": []},
                },
            },
            {
                "member": "worker_a.json",
                "summary": {
                    "devices": [{"start_us": 0, "end_us": 20, "category_us": {"compute": 20}}],
                    "coverage": {"rank": 0, "notes": []},
                },
            },
        ],
    }
    reversed_ranked = {**tied_ranked, "traces": list(reversed(tied_ranked["traces"]))}
    result_a = summarize_archive(tied_ranked)
    result_b = summarize_archive(reversed_ranked)
    assert result_a == result_b
    assert result_a["straggler_member"] == "worker_a.json"
    assert result_a["straggler_rank"] == 0

    tied_unranked = {
        "decoder_version": DecoderVersion.TORCH_NPU_DIRECTORY.value,
        "coverage": {"clock": "independent_trace_clocks", "trace_count": 2},
        "traces": [
            {
                "member": "z.json",
                "summary": {
                    "devices": [{"start_us": 0, "end_us": 12, "category_us": {"compute": 12}}],
                    "coverage": {"rank": None, "notes": []},
                },
            },
            {
                "member": "a.json",
                "summary": {
                    "devices": [{"start_us": 0, "end_us": 12, "category_us": {"compute": 12}}],
                    "coverage": {"rank": None, "notes": []},
                },
            },
        ],
    }
    unranked_result = summarize_archive(tied_unranked)
    assert unranked_result["straggler_member"] == "a.json"
    assert unranked_result["straggler_rank"] is None


def test_summarize_archive_duplicate_ranks_none_handling_and_invalid_rank_rejection():
    from inferrsi.harness.profiler import summarize_archive

    def make_entry(member: str, rank: object, duration: float = 5.0) -> dict:
        return {
            "member": member,
            "summary": {
                "devices": [
                    {"start_us": 0, "end_us": duration, "category_us": {"compute": duration}}
                ],
                "coverage": {"rank": rank, "notes": []},
            },
        }

    dup_and_none = {
        "decoder_version": DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
        "coverage": {"clock": "independent_trace_clocks", "trace_count": 6},
        "traces": [
            make_entry("m0.json", 2, 10.0),
            make_entry("m1.json", None, 5.0),
            make_entry("m2.json", 0, 8.0),
            make_entry("m3.json", 2, 12.0),
            make_entry("m4.json", None, 7.0),
            make_entry("m5.json", 0, 9.0),
        ],
    }
    res = summarize_archive(dup_and_none)
    assert res["coverage"]["ranks_observed"] == [0, 2]
    assert res["coverage"]["duplicate_ranks"] == [0, 2]

    only_none = {
        "decoder_version": DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
        "coverage": {"clock": "independent_trace_clocks", "trace_count": 2},
        "traces": [make_entry("n0.json", None, 4.0), make_entry("n1.json", None, 8.0)],
    }
    res_none = summarize_archive(only_none)
    assert res_none["coverage"]["ranks_observed"] == []
    assert res_none["coverage"]["duplicate_ranks"] == []

    for bad_rank in (True, False, -1, "0", 1.5, [0]):
        bad = {
            "decoder_version": DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
            "traces": [make_entry("bad.json", bad_rank, 4.0)],
        }
        with pytest.raises(ValueError, match="invalid distributed trace rank"):
            summarize_archive(bad)


def test_summarize_archive_immutability_and_fail_closed_validation():
    import copy

    from inferrsi.harness.profiler import summarize_archive

    valid = decode_bytes(
        _tar_member_bytes({"w0.json": _RANK0_TRACE, "w1.json": _RANK1_TRACE}),
        DecoderVersion.TORCH_NPU_DIRECTORY_V2,
    )
    snapshot = copy.deepcopy(valid)
    _ = summarize_archive(valid)
    assert valid == snapshot

    single_trace = decode_bytes(
        json.dumps(_RANK0_TRACE).encode("utf-8"), DecoderVersion.TORCH_NPU_V2
    )
    with pytest.raises(ValueError, match="registered archive decoder"):
        summarize_archive(single_trace)

    def _archive(
        traces: object,
        *,
        version: object = "kineto-dir-tar-v1",
        coverage: object = None,
    ) -> dict:
        doc: dict = {"decoder_version": version, "traces": traces}
        if coverage is not None:
            doc["coverage"] = coverage
        return doc

    def _entry(
        devices: object = (),
        *,
        member: object = "a.json",
        rank: object = 0,
        notes: object = None,
    ) -> dict:
        cov: dict = {"rank": rank}
        if notes is not None:
            cov["notes"] = notes
        return {"member": member, "summary": {"devices": list(devices), "coverage": cov}}

    bad_inputs = [
        None,
        [],
        "archive",
        {**copy.deepcopy(valid), "decoder_version": "msprof-tar-v2"},
        {**copy.deepcopy(valid), "decoder_version": "kineto-summary-v1"},
        {**copy.deepcopy(valid), "decoder_version": "torch-npu-trace-v1"},
        {**copy.deepcopy(valid), "decoder_version": "torch-npu-trace-v2"},
        {**copy.deepcopy(valid), "decoder_version": "nsys-sqlite-v1"},
        {**copy.deepcopy(valid), "decoder_version": None},
        {"decoder_version": "kineto-dir-tar-v1"},
        _archive([]),
        _archive("not-a-list"),
        _archive(["not-a-dict"]),
        _archive([{"summary": {"devices": [], "coverage": {"rank": 0}}}]),
        _archive([_entry(member="   ")]),
        _archive([_entry(member=123)]),
        _archive([_entry(member="dup.json", rank=0), _entry(member="dup.json", rank=1)]),
        _archive([{"member": "a.json"}]),
        _archive([{"member": "a.json", "summary": {"devices": []}}]),
        _archive([{"member": "a.json", "summary": {"coverage": {"rank": 0}}}]),
        _archive([{"member": "a.json", "summary": {"devices": "bad", "coverage": {"rank": 0}}}]),
        _archive([_entry(notes="bad")]),
        _archive([_entry()], coverage="not-a-dict"),
        _archive([_entry()], coverage={"clock": "single_trace_us", "trace_count": 1}),
        _archive([_entry()], coverage={"clock": "independent_trace_clocks", "trace_count": 2}),
        _archive([_entry([{"start_us": 0, "end_us": 10, "category_us": {"compute": -1}}])]),
        _archive(
            [_entry([{"start_us": 0, "end_us": 10, "category_us": {"compute": float("nan")}}])]
        ),
        _archive(
            [_entry([{"start_us": 0, "end_us": 10, "category_us": {"compute": float("inf")}}])]
        ),
        _archive([_entry([{"start_us": 0, "end_us": 10, "category_us": {"compute": True}}])]),
        _archive([_entry([{"start_us": 0, "end_us": 10, "category_us": {"compute": 10**400}}])]),
        _archive(
            [_entry([{"category_us": {"compute": 1e308}}, {"category_us": {"compute": 1e308}}])]
        ),
        _archive([_entry([{"start_us": 10, "end_us": 5, "category_us": {"compute": 5}}])]),
        _archive([_entry([{"start_us": 0, "category_us": {"compute": 5}}])]),
        _archive(
            [
                _entry([{"category_us": {"compute": 1e-308}}], member="a.json", rank=0),
                _entry([{"category_us": {"compute": 1e-308}}], member="b.json", rank=1),
                _entry([{"category_us": {"compute": 1e308}}], member="c.json", rank=2),
            ]
        ),
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            summarize_archive(bad)


def test_profile_summarize_cross_rank_cli_contracts(tmp_path, capsys):
    from types import SimpleNamespace

    from inferrsi.apps.cli import main
    from inferrsi.apps.cli import profile as cli_profile

    slower_rank1 = json.loads(json.dumps(_RANK1_TRACE))
    slower_rank1["traceEvents"][4]["dur"] = 14
    archive_bytes = _tar_member_bytes(
        {
            "worker0/trace_view.json": _RANK0_TRACE,
            "worker1/trace_view.json": slower_rank1,
        }
    )
    archive_path = tmp_path / "npu-v2.tar"
    archive_path.write_bytes(archive_bytes)

    root = tmp_path / "campaign"
    root.mkdir()
    (root / "plan.json").write_text(
        json.dumps(
            {
                "profiler": {
                    "decoder_version": DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
                    "scopes": ["prefill"],
                }
            }
        ),
        encoding="utf-8",
    )
    archive_receipt = ProfileReceipt(
        capture_id="cap-archive-01",
        attempt_id="att-archive-01",
        service_id="svc-1",
        revision="rev-1",
        metric="duration",
        unit="us",
        capture_started_at="2026-12-10T00:00:00Z",
        capture_ended_at="2026-12-10T00:00:01Z",
        artifact_ready_at="2026-12-10T00:00:02Z",
        raw_sha256=hashlib.sha256(archive_bytes).hexdigest(),
        decoder_version=DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
    )
    retain_profile(root, archive_path, archive_receipt, decode=decode_profile)

    base_argv = [
        "profile",
        "summarize",
        "--directory",
        str(root),
        "--capture-id",
        "cap-archive-01",
    ]
    assert main(base_argv) == 0
    default_out = capsys.readouterr().out
    assert main(base_argv) == 0
    assert capsys.readouterr().out == default_out

    default_report = json.loads(default_out)
    assert "cross_rank_summary" not in default_report
    assert "suggestions" in default_report
    assert "summary" in default_report
    assert "projection" in default_report

    assert main([*base_argv, "--cross-rank"]) == 0
    cross_out = capsys.readouterr().out
    cross_report = json.loads(cross_out)
    cross_summary = cross_report.pop("cross_rank_summary")
    assert cross_report == default_report
    assert (json.dumps(cross_report, ensure_ascii=False, allow_nan=False, indent=2) + "\n") == (
        default_out
    )
    assert cross_summary["decoder_version"] == "torch-npu-dir-tar-v2"
    assert cross_summary["formal_evidence"] is False
    assert cross_summary["straggler_member"] == "worker1/trace_view.json"
    assert cross_summary["straggler_rank"] == 1
    assert cross_summary["distribution"] == {
        "observed_member_count": 2,
        "min_us": 6.0,
        "median_us": 12.0,
        "max_us": 18.0,
        "imbalance_ratio": 1.5,
    }
    assert cross_summary["coverage"]["clock"] == "independent_trace_clocks"
    assert cross_summary["coverage"]["ranks_observed"] == [0, 1]

    ext_argv = [
        "profile",
        "summarize",
        "--source",
        str(archive_path),
        "--decoder-version",
        DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
        "--capture-id",
        "ext-archive-01",
    ]
    assert main(ext_argv) == 0
    ext_default_out = capsys.readouterr().out
    assert main([*ext_argv, "--cross-rank"]) == 0
    ext_cross = json.loads(capsys.readouterr().out)
    ext_cross_summary = ext_cross.pop("cross_rank_summary")
    assert ext_cross == json.loads(ext_default_out)
    assert ext_cross_summary == cross_summary

    single_bytes = json.dumps(_RANK0_TRACE).encode("utf-8")
    single_path = tmp_path / "single.json"
    single_path.write_bytes(single_bytes)
    single_receipt = ProfileReceipt(
        capture_id="cap-single-01",
        attempt_id="att-single-01",
        service_id="svc-1",
        revision="rev-1",
        metric="duration",
        unit="us",
        capture_started_at="2026-12-10T00:00:00Z",
        capture_ended_at="2026-12-10T00:00:01Z",
        artifact_ready_at="2026-12-10T00:00:02Z",
        raw_sha256=hashlib.sha256(single_bytes).hexdigest(),
        decoder_version=DecoderVersion.TORCH_NPU_V2.value,
    )
    retain_profile(root, single_path, single_receipt, decode=decode_profile)

    with pytest.raises(ValueError, match="registered archive decoder"):
        cli_profile.report(
            SimpleNamespace(
                profile_action="summarize",
                directory=root,
                source=None,
                decoder_version=None,
                capture_id="cap-single-01",
                session_id=None,
                ledger=None,
                diagnosis_draft=False,
                cross_rank=True,
            )
        )
    with pytest.raises(SystemExit) as single_err:
        main(
            [
                "profile",
                "summarize",
                "--directory",
                str(root),
                "--capture-id",
                "cap-single-01",
                "--cross-rank",
            ]
        )
    assert single_err.value.code == 2
    assert "registered archive decoder" in capsys.readouterr().err

    with pytest.raises(SystemExit) as ext_single_err:
        main(
            [
                "profile",
                "summarize",
                "--source",
                str(single_path),
                "--decoder-version",
                DecoderVersion.TORCH_NPU_V2.value,
                "--capture-id",
                "ext-single-01",
                "--cross-rank",
            ]
        )
    assert ext_single_err.value.code == 2
    assert "registered archive decoder" in capsys.readouterr().err

    with pytest.raises(ValueError, match="--cross-rank cannot be combined with --diagnosis-draft"):
        cli_profile.report(
            SimpleNamespace(
                profile_action="summarize",
                directory=root,
                source=None,
                decoder_version=None,
                capture_id="cap-archive-01",
                session_id=None,
                ledger=None,
                diagnosis_draft=True,
                cross_rank=True,
            )
        )
    with pytest.raises(SystemExit) as combo_err:
        main([*base_argv, "--cross-rank", "--diagnosis-draft"])
    assert combo_err.value.code == 2
    assert "--cross-rank cannot be combined with --diagnosis-draft" in capsys.readouterr().err


def test_summarize_archive_expected_ranks_table_unexpected_suppressed_and_shuffled():
    import copy

    from inferrsi.harness.profiler import MAX_EXPECTED_RANKS, summarize_archive

    assert MAX_EXPECTED_RANKS == 1024
    assert "no conversion" in (summarize_archive.__doc__ or "").lower()

    def _trace_for_rank(rank: int | None, *, dur_extra: int = 0) -> dict:
        trace = copy.deepcopy(_RANK0_TRACE)
        if rank is None:
            trace.pop("distributedInfo", None)
        else:
            trace["distributedInfo"] = {"rank": rank}
        if dur_extra:
            trace["traceEvents"][5]["dur"] += dur_extra
        return trace

    def _decode_v2(members: dict[str, dict]) -> dict:
        return decode_bytes(
            _tar_member_bytes(members),
            DecoderVersion.TORCH_NPU_DIRECTORY_V2,
        )

    # Row 1: expected 0,2 against traces 0,2 -> exact_match=True; omitted path stays byte-identical.
    pair_0_2 = _decode_v2(
        {"w0/trace_view.json": _trace_for_rank(0), "w2/trace_view.json": _trace_for_rank(2)}
    )
    baseline = summarize_archive(pair_0_2)
    assert "rank_set" not in baseline["coverage"]

    expected_input = [2, 0]
    exact = summarize_archive(pair_0_2, expected_ranks=expected_input)
    assert expected_input == [2, 0]
    exact_without_rank_set = copy.deepcopy(exact)
    rank_set = exact_without_rank_set["coverage"].pop("rank_set")
    assert exact_without_rank_set == baseline
    assert rank_set == {
        "expected": [0, 2],
        "missing": [],
        "unexpected": [],
        "unranked_count": 0,
        "exact_match": True,
    }

    # Row 2: expected 0,1,2 against traces 0,2 -> missing [1], imbalance_ratio unchanged (1.0).
    missing_one = summarize_archive(pair_0_2, expected_ranks=[0, 1, 2])
    assert missing_one["distribution"]["imbalance_ratio"] == 1.0
    assert missing_one["formal_evidence"] is False
    assert missing_one["coverage"]["rank_set"] == {
        "expected": [0, 1, 2],
        "missing": [1],
        "unexpected": [],
        "unranked_count": 0,
        "exact_match": False,
    }

    # Row 3: expected 0,1,2 against traces 0,0,2 -> worked JSON from #1475.
    dup_0_0_2 = _decode_v2(
        {
            "w0a/trace_view.json": _trace_for_rank(0),
            "w0b/trace_view.json": _trace_for_rank(0),
            "w2/trace_view.json": _trace_for_rank(2),
        }
    )
    dup_res = summarize_archive(dup_0_0_2, expected_ranks=[0, 1, 2])
    assert dup_res["coverage"]["duplicate_ranks"] == [0]
    assert dup_res["coverage"]["rank_set"] == {
        "expected": [0, 1, 2],
        "missing": [1],
        "unexpected": [],
        "unranked_count": 0,
        "exact_match": False,
    }
    # Same duplicate archive against expected [0, 2]: duplicate_ranks still breaks exact_match.
    dup_eq_res = summarize_archive(dup_0_0_2, expected_ranks=[0, 2])
    assert dup_eq_res["coverage"]["rank_set"] == {
        "expected": [0, 2],
        "missing": [],
        "unexpected": [],
        "unranked_count": 0,
        "exact_match": False,
    }

    # Row 4: expected 0,1,2 against traces 0,2,unknown -> unranked member stays out of unexpected,
    # still contributes to distribution and can be straggler with straggler_rank=None.
    with_unknown = _decode_v2(
        {
            "w0/trace_view.json": _trace_for_rank(0),
            "w2/trace_view.json": _trace_for_rank(2),
            "wu/trace_view.json": _trace_for_rank(None, dur_extra=12),
        }
    )
    unk_res = summarize_archive(with_unknown, expected_ranks=[0, 1, 2])
    assert unk_res["straggler_member"] == "wu/trace_view.json"
    assert unk_res["straggler_rank"] is None
    assert unk_res["distribution"] == {
        "observed_member_count": 3,
        "min_us": 6.0,
        "median_us": 6.0,
        "max_us": 18.0,
        "imbalance_ratio": 3.0,
    }
    assert unk_res["coverage"]["rank_set"] == {
        "expected": [0, 1, 2],
        "missing": [1],
        "unexpected": [],
        "unranked_count": 1,
        "exact_match": False,
    }
    unk_eq_res = summarize_archive(with_unknown, expected_ranks=[0, 2])
    assert unk_eq_res["coverage"]["rank_set"]["exact_match"] is False
    assert unk_eq_res["coverage"]["rank_set"]["unranked_count"] == 1

    # Unexpected ranks and shuffled member order invariance.
    shuffled_a = _decode_v2(
        {
            "w5/trace_view.json": _trace_for_rank(5),
            "w0/trace_view.json": _trace_for_rank(0),
            "w3/trace_view.json": _trace_for_rank(3),
            "w2/trace_view.json": _trace_for_rank(2),
        }
    )
    shuffled_b = {**shuffled_a, "traces": list(reversed(shuffled_a["traces"]))}
    res_a = summarize_archive(shuffled_a, expected_ranks=[2, 0, 2048])
    res_b = summarize_archive(shuffled_b, expected_ranks=[2048, 0, 2])
    assert res_a == res_b
    assert res_a["coverage"]["rank_set"] == {
        "expected": [0, 2, 2048],
        "missing": [2048],
        "unexpected": [3, 5],
        "unranked_count": 0,
        "exact_match": False,
    }

    # Suppressed device activity: identified member keeps its rank; unranked suppressed counts
    # toward unranked_count and never enters unexpected.
    suppressed_ranked = {
        "distributedInfo": {"rank": 2},
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "k2", "pid": 1, "tid": 1, "ts": 0, "dur": 20},
            {"ph": "X", "cat": "kernel", "name": "bad", "pid": 1, "tid": 1, "ts": 30, "dur": 0},
        ],
    }
    suppressed_unranked = {
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "ku", "pid": 1, "tid": 1, "ts": 0, "dur": 20},
            {"ph": "X", "cat": "kernel", "name": "bad", "pid": 1, "tid": 1, "ts": 30, "dur": 0},
        ],
    }
    active_0 = {
        "distributedInfo": {"rank": 0},
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "k0", "pid": 1, "tid": 1, "ts": 0, "dur": 10},
        ],
    }
    sup_archive_ranked = decode_bytes(
        _tar_member_bytes({"m0.json": active_0, "m2.json": suppressed_ranked}),
        DecoderVersion.KINETO_DIRECTORY,
    )
    sup_exact = summarize_archive(sup_archive_ranked, expected_ranks=[0, 2])
    assert sup_exact["coverage"]["members_with_suppressed_device_activity"] == ["m2.json"]
    assert sup_exact["coverage"]["rank_set"] == {
        "expected": [0, 2],
        "missing": [],
        "unexpected": [],
        "unranked_count": 0,
        "exact_match": True,
    }

    sup_archive_mixed = decode_bytes(
        _tar_member_bytes(
            {
                "m0.json": active_0,
                "m2.json": suppressed_ranked,
                "mu.json": suppressed_unranked,
            }
        ),
        DecoderVersion.KINETO_DIRECTORY,
    )
    sup_mixed = summarize_archive(sup_archive_mixed, expected_ranks=[0, 2])
    assert sup_mixed["coverage"]["members_with_suppressed_device_activity"] == [
        "m2.json",
        "mu.json",
    ]
    assert sup_mixed["coverage"]["rank_set"] == {
        "expected": [0, 2],
        "missing": [],
        "unexpected": [],
        "unranked_count": 1,
        "exact_match": False,
    }


def test_summarize_archive_expected_ranks_64_on_32_traces_and_api_bounds():
    import copy

    from inferrsi.harness.profiler import MAX_EXPECTED_RANKS, summarize_archive

    even_traces: dict[str, dict] = {}
    for rank in range(0, 64, 2):
        trace = copy.deepcopy(_RANK0_TRACE)
        trace["distributedInfo"] = {"rank": rank}
        even_traces[f"worker{rank:02d}/trace_view.json"] = trace
    assert len(even_traces) == MAX_TRACES == 32
    archive_32 = decode_bytes(
        _tar_member_bytes(even_traces),
        DecoderVersion.TORCH_NPU_DIRECTORY_V2,
    )
    res_64 = summarize_archive(archive_32, expected_ranks=list(range(64)))
    assert res_64["coverage"]["trace_count"] == 32
    assert res_64["coverage"]["ranks_observed"] == list(range(0, 64, 2))
    assert res_64["coverage"]["rank_set"] == {
        "expected": list(range(64)),
        "missing": list(range(1, 64, 2)),
        "unexpected": [],
        "unranked_count": 0,
        "exact_match": False,
    }

    # Exact 1,024 / 1,025 API boundary.
    max_res = summarize_archive(archive_32, expected_ranks=list(range(MAX_EXPECTED_RANKS)))
    assert len(max_res["coverage"]["rank_set"]["expected"]) == 1024
    assert len(max_res["coverage"]["rank_set"]["missing"]) == 1024 - 32
    assert max_res["coverage"]["rank_set"]["exact_match"] is False

    for bad_expected in (
        [],
        (),
        "",
        "0,1",
        b"0",
        bytearray(b"0"),
        memoryview(b"0"),
        {0, 1},
        {0: 1},
        0,
        (rank for rank in (0, 1)),
        [True],
        [False],
        [0, True],
        [1.0],
        [1.5],
        [-1],
        ["0"],
        [None],
        [0, 0],
        list(range(MAX_EXPECTED_RANKS + 1)),
        [0] * (MAX_EXPECTED_RANKS + 1),
    ):
        with pytest.raises(ValueError):
            summarize_archive(archive_32, expected_ranks=bad_expected)


def test_profile_summarize_expected_ranks_cli_contracts(tmp_path, capsys):
    from inferrsi.apps.cli import main

    slower_rank1 = json.loads(json.dumps(_RANK1_TRACE))
    slower_rank1["traceEvents"][4]["dur"] = 14
    archive_bytes = _tar_member_bytes(
        {
            "worker0/trace_view.json": _RANK0_TRACE,
            "worker1/trace_view.json": slower_rank1,
        }
    )
    archive_path = tmp_path / "npu-v2.tar"
    archive_path.write_bytes(archive_bytes)

    base_argv = [
        "profile",
        "summarize",
        "--source",
        str(archive_path),
        "--decoder-version",
        DecoderVersion.TORCH_NPU_DIRECTORY_V2.value,
        "--capture-id",
        "cap-expected-01",
    ]

    # Help text documents that no global/subgroup rank conversion is performed.
    with pytest.raises(SystemExit) as help_exit:
        main(["profile", "summarize", "--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "--expected-ranks" in help_text
    assert "global/subgroup" in help_text

    # Baseline without --expected-ranks stays byte-for-byte identical (no rank_set key).
    assert main([*base_argv, "--cross-rank"]) == 0
    no_expected_out = capsys.readouterr().out
    no_expected_report = json.loads(no_expected_out)
    assert "rank_set" not in no_expected_report["cross_rank_summary"]["coverage"]

    # Recorded-ID comparison table: 0,1 matches; 4,6 reports recorded-ID mismatch without
    # altering timing statistics, exit status, suggestions, or formal_evidence.
    assert main([*base_argv, "--cross-rank", "--expected-ranks", "0,1"]) == 0
    match_report = json.loads(capsys.readouterr().out)
    match_cross = match_report["cross_rank_summary"]
    assert match_cross["coverage"]["rank_set"] == {
        "expected": [0, 1],
        "missing": [],
        "unexpected": [],
        "unranked_count": 0,
        "exact_match": True,
    }
    assert match_cross["distribution"] == no_expected_report["cross_rank_summary"]["distribution"]
    assert match_cross["straggler_member"] == (
        no_expected_report["cross_rank_summary"]["straggler_member"]
    )
    assert match_cross["straggler_rank"] == (
        no_expected_report["cross_rank_summary"]["straggler_rank"]
    )
    assert match_cross["formal_evidence"] is False
    assert match_report["suggestions"] == no_expected_report["suggestions"]

    assert main([*base_argv, "--cross-rank", "--expected-ranks", "4,6"]) == 0
    mismatch_report = json.loads(capsys.readouterr().out)
    mismatch_cross = mismatch_report["cross_rank_summary"]
    assert mismatch_cross["coverage"]["rank_set"] == {
        "expected": [4, 6],
        "missing": [4, 6],
        "unexpected": [0, 1],
        "unranked_count": 0,
        "exact_match": False,
    }
    assert (
        mismatch_cross["distribution"] == no_expected_report["cross_rank_summary"]["distribution"]
    )
    assert mismatch_cross["straggler_member"] == (
        no_expected_report["cross_rank_summary"]["straggler_member"]
    )
    assert mismatch_cross["straggler_rank"] == (
        no_expected_report["cross_rank_summary"]["straggler_rank"]
    )
    assert mismatch_cross["formal_evidence"] is False
    assert mismatch_report["suggestions"] == no_expected_report["suggestions"]

    # Leading zeros parsed in base 10, spaces around commas allowed, sparse IDs accepted.
    assert main([*base_argv, "--cross-rank", "--expected-ranks", "01"]) == 0
    lead_zero_report = json.loads(capsys.readouterr().out)
    assert lead_zero_report["cross_rank_summary"]["coverage"]["rank_set"] == {
        "expected": [1],
        "missing": [],
        "unexpected": [0],
        "unranked_count": 0,
        "exact_match": False,
    }

    assert main([*base_argv, "--cross-rank", "--expected-ranks", " 0 , 01 , 2048 "]) == 0
    spaced_report = json.loads(capsys.readouterr().out)
    assert spaced_report["cross_rank_summary"]["coverage"]["rank_set"] == {
        "expected": [0, 1, 2048],
        "missing": [2048],
        "unexpected": [],
        "unranked_count": 0,
        "exact_match": False,
    }

    # Exact 1,024 / 1,025 CLI boundary (counted before duplicate check).
    ids_1024 = ",".join(str(i) for i in range(1024))
    assert main([*base_argv, "--cross-rank", "--expected-ranks", ids_1024]) == 0
    max_cli_report = json.loads(capsys.readouterr().out)
    assert len(max_cli_report["cross_rank_summary"]["coverage"]["rank_set"]["expected"]) == 1024
    assert len(max_cli_report["cross_rank_summary"]["coverage"]["rank_set"]["missing"]) == 1022

    ids_1025 = ",".join(str(i) for i in range(1025))
    dup_1025 = ",".join(["0"] * 1025)
    for over_limit in (ids_1025, dup_1025):
        with pytest.raises(SystemExit) as over_err:
            main([*base_argv, "--cross-rank", "--expected-ranks", over_limit])
        assert over_err.value.code == 2
        assert "1024" in capsys.readouterr().err

    # Invalid flag combinations and repeated flag rejection.
    for bad_argv in (
        [*base_argv, "--expected-ranks", "0,1"],
        [*base_argv, "--expected-ranks", "0,1", "--diagnosis-draft"],
        [*base_argv, "--cross-rank", "--expected-ranks", "0,1", "--diagnosis-draft"],
        [*base_argv, "--cross-rank", "--expected-ranks", "0", "--expected-ranks", "1"],
        [*base_argv, "--cross-rank", "--expected-ranks", "", "--expected-ranks", "0"],
    ):
        with pytest.raises(SystemExit) as err:
            main(bad_argv)
        assert err.value.code == 2
        capsys.readouterr()

    # Invalid --expected-ranks values.
    for bad_value in (
        "",
        "   ",
        "0,,2",
        "0, ,2",
        ",0",
        "0,",
        "+1",
        "-1",
        "0,-1",
        "0,+1",
        "1,1",
        "1,01",
        "1.0",
        "0x1",
        "1_0",
        "1 2",
        "0,\t1",
        "0,\n1",
        "٠",
        "０",
        "²",
    ):
        with pytest.raises(SystemExit) as val_err:
            main([*base_argv, "--cross-rank", f"--expected-ranks={bad_value}"])
        assert val_err.value.code == 2
        capsys.readouterr()

    # Single-trace capture still fails closed with --cross-rank --expected-ranks.
    single_path = tmp_path / "single.json"
    single_path.write_bytes(json.dumps(_RANK0_TRACE).encode("utf-8"))
    with pytest.raises(SystemExit) as single_err:
        main(
            [
                "profile",
                "summarize",
                "--source",
                str(single_path),
                "--decoder-version",
                DecoderVersion.TORCH_NPU_V2.value,
                "--capture-id",
                "single-expected-01",
                "--cross-rank",
                "--expected-ranks",
                "0",
            ]
        )
    assert single_err.value.code == 2
    assert "registered archive decoder" in capsys.readouterr().err


