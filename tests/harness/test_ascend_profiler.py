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
    real_iter = archive_decoder.iter_profile_events

    def spy_iter(raw, compressed, *, metadata=None):
        observed_metadata.append(metadata)
        return real_iter(raw, compressed, metadata=metadata)

    monkeypatch.setattr(archive_decoder, "iter_profile_events", spy_iter)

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
