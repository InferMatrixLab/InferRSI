"""CPU checks for the managed, unscored Ascend TTFT diagnostic."""

import json
from unittest.mock import Mock, call

import pytest

from inferrsi.harness.executor import _profile_child
from inferrsi.harness.executor.serving import ascend_profile as ascend
from inferrsi.harness.profiler import search_evidence as evidence

WINDOW = {"dispatch_ns": 100_001, "first_token_ns": 120_002, "epoch_offset_ns": 0}
EVENTS = "Device_id,OP Type,Task Type,Task ID,Task Start Time(us),Task Duration(us)\n"
HEADER = "Device_id,OP Type,Count,Total Time(us)\n"


def _worker(root, rank, *, device=None):
    out = root / f"PROF_{rank}/mindstudio_profiler_output"
    out.mkdir(parents=True)
    d = rank if device is None else device
    (out / "op_summary.csv").write_text(
        EVENTS + f"{d},Cast,AI_CORE,2,99.001,3\n"
        f"{d},MatMul,AI_CORE,3,119.002,5\n"
        f"{d},Before,AI_CORE,4,94,1\n"
        f"{d},After,AI_CORE,5,121,2\n"
        f"{d},hcom_allReduce_,COMMUNICATION,N/A,103,10\n"
        f"{d},hcom_allReduce_,COMMUNICATION,6,103,10\n"
    )
    (out / "op_statistic.csv").write_text(
        HEADER + f"{d},Cast,1,3\n{d},MatMul,1,5\n{d},Before,1,1\n{d},After,1,2\n"
    )
    (out / "communication_statistic.csv").write_text(HEADER + f"{d},hcom_allReduce_,1,10\n")
    return out


def _devices(root):
    return {root / f"PROF_{i}": i for i in (0, 1)}


def test_ttft_rank_coverage_and_interval_intersection(tmp_path):
    for rank in (0, 1):
        out = _worker(tmp_path, rank)
        with (out / "msprof_0.json").open("wb") as timeline:
            timeline.truncate(evidence.raw_limit(evidence.DecoderVersion.MSPROF) + 1)
    capture, details = evidence.worker_statistics(tmp_path, _devices(tmp_path), WINDOW)
    assert capture["devices"] == [0, 1] and capture["ttft_ns"] == 20_001
    # Count each logical collective once, ignoring its backing kernel.
    assert capture["operators"] == [
        {"name": "hcom_allReduce_", "calls": 2, "total_us": 20},
        {"name": "Cast", "calls": 2, "total_us": 4},
        {"name": "MatMul", "calls": 2, "total_us": 2},
    ]
    for device in details["devices"]:
        assert device["clipped"] == 2
        assert device["excluded_before"] == device["excluded_after"] == 1
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture))
    assert evidence.read_capture(path) == capture
    for invalid in ([0, 0], [False, 1], [], [-1, 1], [1, 0], "01"):
        path.write_text(json.dumps({**capture, "devices": invalid}))
        assert evidence.read_capture(path)["reason"] == "invalid_diagnostic_output"


@pytest.mark.parametrize("problem", ["missing", "duplicate", "comm", "events", "statistic"])
def test_incomplete_workers_do_not_supply_operators(tmp_path, problem):
    _worker(tmp_path, 0)
    if problem != "missing":
        out = _worker(tmp_path, 1, device=0 if problem == "duplicate" else 1)
        if problem == "comm":
            (out / "communication_statistic.csv").unlink()
        if problem == "statistic":
            (out / "op_statistic.csv").unlink()
        if problem == "events":
            with (out / "op_summary.csv").open("a") as f:
                f.write("1,Cast,AI_CORE,7,103,10\n")
    capture, details = evidence.worker_statistics(tmp_path, _devices(tmp_path), WINDOW)
    assert capture == {"available": False, "reason": "incomplete_device_coverage"}
    assert details is None


def test_capture_worker_pairs_cannot_be_swapped(monkeypatch):
    workers = [{"pid": 100 + i, "device": f"npu:{i}"} for i in range(2)]
    assert ascend._matches_workers({"first": (1, 101), "second": (0, 100)}, workers)
    assert not ascend._matches_workers({"first": (1, 100), "second": (0, 101)}, workers)
    monkeypatch.setattr(ascend, "_lease_devices", lambda count, env: ("npu-4", "npu-5"))
    assert ascend._matches_workers({"first": (4, 100), "second": (5, 101)}, workers)
    assert not ascend._matches_workers({"first": (4, 101), "second": (5, 100)}, workers)


def test_swapped_device_reports_do_not_match_their_cann_captures(tmp_path):
    raw, traces = tmp_path / "raw", tmp_path / "traces"
    traces.mkdir()
    for i in range(2):
        source = raw / f"worker{i}_ascend_pt"
        d = source / f"PROF_{i}/device_{i}"
        d.mkdir(parents=True)
        (d / f"info.json.{i}").write_text(json.dumps({"pid": 100 + i, "devices": i}))
        _worker(source, i, device=1 - i)
    workers = ascend._take_traces(raw, traces)
    assert workers == {path: (i, 100 + i) for path, i in _devices(traces).items()}
    devices = {path: device for path, (device, _) in workers.items()}
    capture, details = evidence.worker_statistics(traces, devices, WINDOW)
    assert capture == {"available": False, "reason": "incomplete_device_coverage"}
    assert details is None and len(list(traces.rglob("op_summary.csv"))) == 2


@pytest.mark.parametrize("replacement", ["0", "1", "5.002"])
def test_preclip_duration_must_agree_with_the_full_statistic(tmp_path, replacement):
    _worker(tmp_path, 0)
    path = _worker(tmp_path, 1) / "op_summary.csv"
    # Only 1 us of this MatMul is in the TTFT window. Compare all 5 us first.
    path.write_text(path.read_text().replace("119.002,5", "119.002," + replacement))
    if replacement == "0":
        with pytest.raises(ValueError, match="task duration"):
            evidence.worker_statistics(tmp_path, _devices(tmp_path), WINDOW)
    else:
        capture, details = evidence.worker_statistics(tmp_path, _devices(tmp_path), WINDOW)
        assert not capture["available"] and details is None


def test_independent_nanosecond_rounding_of_collective_totals():
    key = ("hcom_allGather_", True)
    expected = {key: (4, 10_000, 1)}
    assert evidence._consistent_totals({key: (4, 9_998)}, expected)
    assert not evidence._consistent_totals({key: (4, 9_997)}, expected)


def test_csv_epoch_precision_and_clock_drift():
    assert evidence._nanoseconds("1798687370111604.083\t") == 1_798_687_370_111_604_083
    sample = {**WINDOW, "last_token_ns": WINDOW["first_token_ns"]}
    assert ascend._ttft_window(sample, 1, 200_000, (-2, 2), (0, 1))["offset_range_ns"] == 1
    with pytest.raises(ValueError, match="unaligned"):
        ascend._ttft_window(sample, 1, 200_000, (-2, 2), (4, 6))


def test_capture_is_opted_in_by_the_frozen_box_task_only():
    policy = {"adapter": "ascend_ttft", "box": "auto"}
    plan = {"task_source": "benchmark", "round_execution": policy,
            "evaluation_settings": {"box_profile": "ttft-first-token-v1"}}
    assert _profile_child.resident_ttft(plan)
    assert not _profile_child.resident_ttft({**plan, "evaluation_settings": {}})
    assert not _profile_child.resident_ttft({**plan, "task_source": "project"})
    for update in ({"box": "off"}, {"ineligible_reason": "lease"}, {"adapter": "python_worker"}):
        assert not _profile_child.resident_ttft({**plan, "round_execution": {**policy, **update}})


def test_cann_export_isolated_from_framework_and_untrusted_links(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    target.mkdir()
    worker = source / "rank0_ascend_pt"
    (worker / "FRAMEWORK").mkdir(parents=True)
    capture = worker / "PROF_only"
    device = capture / "device_0"
    device.mkdir(parents=True)
    (device / "info.json.0").write_text('{"pid": "100", "devices": "0"}')
    link = capture / "escape"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="Invalid Box"):
        ascend._take_traces(source, target)
    assert not list(target.iterdir())
    link.unlink()
    assert ascend._take_traces(source, target) == {target / "PROF_only": (0, 100)}
    assert [p.name for p in target.iterdir()] == ["PROF_only"]
    assert (worker / "FRAMEWORK").is_dir()


def test_capture_stops_and_drains_on_request_failure(tmp_path):
    source = tmp_path / "profile-traces"
    source.mkdir(mode=0o700)
    target = tmp_path / "output"
    target.mkdir()
    proxy = Mock(directory=tmp_path)
    proxy.profile_start.return_value = {"trace_directory": source.name}
    proxy.profile_drain.return_value = {"drained": True}
    with pytest.raises(RuntimeError, match="request failed"):
        with ascend._capture(target, {}, proxy, "stage", 42):
            raise RuntimeError("request failed")
    assert proxy.method_calls == [
        call.profile_start("stage", 42), call.profile_stop("stage", 42),
        call.profile_drain("stage", 42),
    ]


def test_duplicate_worker_directory_is_rejected(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    target.mkdir()
    for rank in (0, 1):
        path = source / f"rank{rank}_ascend_pt/PROF_{rank}/device_0"
        path.mkdir(parents=True)
        (path / "info.json.0").write_text('{"pid":"111","devices":"0"}')
    with pytest.raises(ValueError, match="Duplicate"):
        ascend._take_traces(source, target)
