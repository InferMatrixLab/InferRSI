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


def test_pd_decode_worker_statistics_and_read_capture(tmp_path):
    for rank in (0, 1):
        _worker(tmp_path, rank)
    decode_window = {"start_ns": 100_001, "end_ns": 120_002, "epoch_offset_ns": 0}
    capture, details = evidence.worker_statistics(
        tmp_path,
        _devices(tmp_path),
        decode_window,
        decoder=evidence.MSPROF_PD_DECODE,
        require_communication=True,
    )
    assert capture["decoder"] == evidence.MSPROF_PD_DECODE
    assert capture["devices"] == [0, 1]
    assert capture["decode_span_ns"] == 20_001
    assert capture["communication"] is True
    assert details["window"] == decode_window
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture))
    assert evidence.read_capture(path) == capture
    path.write_text(json.dumps({**capture, "communication": False}))
    assert evidence.read_capture(path)["reason"] == "invalid_diagnostic_output"
    path.write_text(json.dumps({**capture, "decode_span_ns": 0}))
    assert evidence.read_capture(path)["reason"] == "invalid_diagnostic_output"


def test_ascend_pd_decode_predicate_and_cleanup_failure_propagation(tmp_path, monkeypatch):
    plan = {
        "task_source": "benchmark",
        "evaluation_settings": {"decode_profile": "pd-decode-span-v1", "decode_device_count": 2},
    }
    assert _profile_child.ascend_pd_decode(plan)
    assert not _profile_child.ascend_pd_decode({**plan, "task_source": "project"})
    assert not _profile_child.ascend_pd_decode({**plan, "evaluation_settings": {}})

    root = tmp_path / "session"
    frozen = root / "frozen"
    prepared = tmp_path / "prepared"
    frozen.mkdir(parents=True)
    prepared.mkdir(parents=True)
    (frozen / "benchmark.py").write_text("def main(args):\n    return 86\n", encoding="utf-8")
    directory = root / "search-profiles/cap1"
    directory.mkdir(parents=True)
    cand = directory / "candidate.py"
    cand.write_text("''\n", encoding="utf-8")
    from inferrsi.harness.records.artifact_primitives import sha256

    full_plan = {
        "task_source": "benchmark",
        "candidate_name": "candidate.py",
        "frozen_files": {"benchmark.py": sha256(frozen / "benchmark.py")},
        "evaluation_settings": {
            "prepared": str(prepared),
            "prepared_files": {},
            "decode_profile": "pd-decode-span-v1",
            "decode_device_count": 2,
        },
    }
    binding = {"source_sha256": sha256(cand)}
    traces = directory / "traces"
    traces.mkdir()
    with pytest.raises(RuntimeError, match="Unconfirmed 1P1D diagnostic cleanup"):
        ascend.run_pd_decode(directory, full_plan, binding, ["evaluate"], traces, "msprof")


def test_pd_decode_two_request_window_clipping_and_clock_misalignment(tmp_path):
    """Match throughput decode_span [min(first_token), max(last_token)) and clip CANN events."""
    import runpy

    from inferrsi.benchmark import registry

    pd_bench = registry.task_resources("qwen4-35b-pd-decode-npu") / "benchmark.py"
    pd_mod = runpy.run_path(str(pd_bench))
    ms = 1_000_000
    epoch_offset_ns = 1_700_000_000_000_000_000
    records = [
        {
            "success": True,
            "dispatch_ns": 5 * ms,
            "first_token_ns": 10 * ms,
            "last_token_ns": 30 * ms,
            "ttft_ms": 5.0,
            "tpot_ms": 1.0,
            "chunk_itl_median_ms": 1.0,
            "e2e_ms": 25.0,
            "usage": {"prompt_tokens": 1024, "completion_tokens": 21},
            "repetition_ratio": 0.0,
            "cached_tokens": 0,
        },
        {
            "success": True,
            "dispatch_ns": 6 * ms,
            "first_token_ns": 20 * ms,
            "last_token_ns": 50 * ms,
            "ttft_ms": 14.0,
            "tpot_ms": 1.5,
            "chunk_itl_median_ms": 1.5,
            "e2e_ms": 44.0,
            "usage": {"prompt_tokens": 1024, "completion_tokens": 21},
            "repetition_ratio": 0.0,
            "cached_tokens": 0,
        },
    ]
    cohort = pd_mod["summarize_throughput_cohort"](records, 0.06, 2, 4)
    start_ns = min(r["first_token_ns"] for r in records)
    end_ns = max(r["last_token_ns"] for r in records)
    assert (start_ns, end_ns) == (10 * ms, 50 * ms)
    assert cohort["decode_span_seconds"] == pytest.approx((end_ns - start_ns) / 1e9)

    def _fmt_us(ns: int) -> str:
        return f"{ns // 1000}.{ns % 1000:03d}"

    for rank in (0, 1):
        out = tmp_path / f"PROF_{rank}/mindstudio_profiler_output"
        out.mkdir(parents=True)
        t_comm = _fmt_us(epoch_offset_ns + 49 * ms)
        (out / "op_summary.csv").write_text(
            EVENTS
            + f"{rank},MatMulV2,AI_CORE,1,{_fmt_us(epoch_offset_ns + 8 * ms)},4000\n"
            + f"{rank},PostOp,AI_CORE,2,{_fmt_us(epoch_offset_ns + 50 * ms)},5000\n"
            + f"{rank},hcom_allReduce_,COMMUNICATION,N/A,{t_comm},5000\n"
            + f"{rank},hcom_allReduce_,COMMUNICATION,3,{t_comm},5000\n"
        )
        (out / "op_statistic.csv").write_text(
            HEADER + f"{rank},MatMulV2,1,4000\n{rank},PostOp,1,5000\n"
        )
        (out / "communication_statistic.csv").write_text(
            HEADER + f"{rank},hcom_allReduce_,1,5000\n"
        )

    aligned = {"start_ns": start_ns, "end_ns": end_ns, "epoch_offset_ns": epoch_offset_ns}
    for arm_condition in ("current-agent-with-rsi", "software-control"):
        plan = {
            "task_source": "benchmark",
            "condition": arm_condition,
            "evaluation_settings": {
                "decode_profile": "pd-decode-span-v1",
                "decode_device_count": 2,
            },
        }
        assert _profile_child.ascend_pd_decode(plan)
        assert not _profile_child.resident_ttft(plan)
        capture, details = evidence.worker_statistics(
            tmp_path,
            _devices(tmp_path),
            aligned,
            decoder=evidence.MSPROF_PD_DECODE,
            require_communication=True,
        )
        assert capture["available"] is True
        assert capture["decode_span_ns"] == 40 * ms
        assert capture["operators"] == [
            {"name": "MatMulV2", "calls": 2, "total_us": 4000.0},
            {"name": "hcom_allReduce_", "calls": 2, "total_us": 2000.0},
        ]
        for dev in details["devices"]:
            assert dev["excluded_after"] == 1
            assert dev["clipped"] == 2
            assert {op["name"]: op["total_ns"] for op in dev["operators"]} == {
                "MatMulV2": 2 * ms,
                "hcom_allReduce_": 1 * ms,
            }

    unaligned = {"start_ns": start_ns, "end_ns": end_ns, "epoch_offset_ns": 0}
    miss_capture, miss_details = evidence.worker_statistics(
        tmp_path,
        _devices(tmp_path),
        unaligned,
        decoder=evidence.MSPROF_PD_DECODE,
        require_communication=True,
    )
    assert miss_capture == {"available": False, "reason": "incomplete_device_coverage"}
    assert miss_details is None


def test_pd_decode_device_allocation_matching_and_manager_exit_86_blocks_reuse(
    tmp_path, monkeypatch
):
    import stat
    import sys
    import time

    from inferrsi.harness.manager import _search_profile as profile_manager
    from inferrsi.harness.profiler import search as search_policy
    from inferrsi.harness.records.artifact_primitives import digest, sha256

    # Device attribution accepts rank-local, allocated RT, or verified physical IDs only.
    env_vis = {"ASCEND_VISIBLE_DEVICES": "4,5,6,7"}
    assert ascend._matches_pd_decode_devices({0, 1}, [2, 3], env_vis)
    assert ascend._matches_pd_decode_devices({2, 3}, [2, 3], env_vis)
    assert ascend._matches_pd_decode_devices({6, 7}, [2, 3], env_vis)
    assert not ascend._matches_pd_decode_devices({40, 41}, [2, 3], env_vis)
    assert not ascend._matches_pd_decode_devices({4, 5}, [2, 3], env_vis)

    # Manager-level regression: exit 86 across the real profile child preserves inflight.json
    # and blocks subsequent allocation reuse via check().
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    msprof = bin_dir / "msprof"
    msprof.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    msprof.chmod(msprof.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:{ascend.os.environ.get('PATH', '')}")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    session = tmp_path / "session-exit86"
    frozen = session / "frozen"
    prepared = tmp_path / "prepared"
    frozen.mkdir(parents=True)
    prepared.mkdir(parents=True)
    (frozen / "benchmark.py").write_text("def main(args):\n    return 86\n", encoding="utf-8")
    (frozen / "optimization.py").write_text(
        "def arguments(candidate, output, settings, **kw):\n"
        "    return ['evaluate', '--candidate', str(candidate), '--output-dir', str(output)]\n",
        encoding="utf-8",
    )
    best_rel = "baseline.py"
    (session / best_rel).write_text("''\n", encoding="utf-8")
    best_sha = sha256(session / best_rel)
    frozen_files = {p.name: sha256(p) for p in frozen.iterdir() if p.is_file()}
    plan = {
        "schema_version": 2,
        "task_source": "benchmark",
        "candidate_name": "candidate.py",
        "python": sys.executable,
        "baseline_sha256": best_sha,
        "round_limit": 2,
        "evaluation_prefix": [],
        "evaluation_timeout_seconds": 30,
        "final_reserve_seconds": 5,
        "evaluation_settings": {
            "prepared": str(prepared),
            "prepared_files": {},
            "decode_profile": "pd-decode-span-v1",
            "decode_device_count": 2,
        },
        "frozen_files": frozen_files,
        **search_policy.freeze("auto"),
    }
    (session / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    state = {
        "plan_digest": digest(plan),
        "state": "active",
        "deadline": time.time() + 120,
        "best": {"path": best_rel, "sha256": best_sha},
        "rounds": [],
    }
    (session / "state.json").write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(ValueError, match="Unconfirmed 1P1D diagnostic cleanup"):
        profile_manager.capture(session, plan, state)
    assert (session / "search-profiles/inflight.json").is_file()
    with pytest.raises(ValueError, match="Diagnostic cleanup unconfirmed"):
        profile_manager.check(session, plan, state)
