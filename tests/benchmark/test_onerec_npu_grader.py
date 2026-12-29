"""CPU-only AB/BA controls for OneRec receipt validation and adjudication."""

import gzip
import json
import math
import statistics

import pytest

from tests.benchmark.engineering_task_support import load_task_module

grader = load_task_module("vllm-gr-onerec-npu", "grader")


def _case(batch, length, latency, prompts):
    def stats(n):
        size = batch * length
        return {
            "mode": "acl_graph",
            "decode_mode": "xllm",
            "decode_shapes": [[batch, 128]],
            "prefill_shapes": [["TND", size, 0]],
            "gr_prefill_captures": [[size, batch]],
            "gr_prefill_kv_bounds": {f"{size}:{batch}": length},
            "replays": {"TND": n, "decode": 2 * n, "BSND": 0},
            "full_dispatches": 2 * n,
            "misses": 0,
            "fallbacks": 0,
        }

    def sample(i, ms):
        ranked = [[[[0, j, i, sid, 4], -sid] for sid in range(128)] for j in range(batch)]
        obs = {
            "i": i,
            "ms": ms,
            "inputs": prompts[i],
            "raw_lengths": [length - 1] * batch,
            "effective_lengths": [length] * batch,
            "texts": "f" * 64,
            "ranked": ranked,
        }
        if i:
            obs["graph_after"] = stats(7 + i)
        return obs

    return {
        "before": stats(7),
        "after": stats(9),
        "warmup": [sample(0, 900)],
        "samples": [sample(1, latency - 1), sample(2, latency + 1)],
    }


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _environment(plan):
    return {
        "inputs": plan["inputs"],
        "device": "fixture",
        "cann": "test",
        "versions": {
            **dict.fromkeys(("vllm", "torch", "torch-npu", "transformers"), "fixture"),
            "vllm-ascend": "absent",
        },
    }


def _campaign(root, second=98, *, control=False, gate=1, timings=None):
    plan = {
        "protocol": grader.protocol(),
        "shapes": grader.SHAPES,
        "pairs": 2,
        "warmup": 1,
        "samples": 2,
        "min_improvement_pct": gate,
        "inputs": {"catalog": "a" * 64},
        "options": {"seed": 0},
        "sources": {"baseline": "a" * 64, "candidate": "b" * 64},
        "prompts": {f"b{b}n{n}": [f"{i:064x}" for i in range(3)] for b, n in grader.SHAPES},
    }
    if control:
        plan["sources"]["candidate"] = plan["sources"]["baseline"]
    _write(root / "plan.json", plan)
    digest = grader.sha256(root / "plan.json")
    slots = ["001-baseline", "001-candidate", "002-candidate", "002-baseline"]
    for i, (slot, cycle) in enumerate(zip(slots, [100, 98, second, 100], strict=True)):
        directory = root / "trials" / slot
        directory.mkdir(parents=True)
        raw = {
            "uid": slot,
            "slot": slot,
            "start": 2 * i + 1,
            "end": 2 * i + 2,
            "init": 1,
            "plan_sha256": digest,
            "source": plan["sources"][slot.split("-")[1]],
            "env": _environment(plan),
            "opts": plan["options"],
            "cases": {},
        }
        for batch, length in plan["shapes"]:
            key = f"b{batch}n{length}"
            latency = cycle - 50 if key == "b8n1024" else 10
            raw["cases"][key] = _case(batch, length, latency, plan["prompts"][key])
        if timings is not None:
            for case, times in zip(raw["cases"].values(), timings[slot], strict=True):
                for sample, ms in zip(case["samples"], times, strict=True):
                    sample["ms"] = ms
            cycle = math.fsum(map(statistics.median, timings[slot]))
        _store(directory, raw, cycle)
        _write(
            directory / "execution.json",
            {
                "status": "completed",
                "returncode": 0,
                "cleanup_verified": True,
                "metric": cycle,
                "metric_error": None,
            },
        )
    return digest


def _store(directory, raw, cycle):
    path = directory / "observations.json.gz"
    path.write_bytes(gzip.compress(json.dumps(raw).encode(), compresslevel=1))
    _write(
        directory / "result.json", {"sha256": grader.sha256(path), "metrics": {"cycle_ms": cycle}}
    )


@pytest.mark.parametrize(("second", "expected"), [(98, "PASS"), (99, "FAIL")])
def test_every_pair_must_strictly_beat_the_gate(tmp_path, second, expected):
    result = grader.assess(tmp_path, _campaign(tmp_path, second))
    assert result["verdict"] == expected
    assert result["quality_passed"] is True
    assert result["pair_reductions_pct"] == pytest.approx([2, 100 - second])
    assert result["per_arm"] == {
        "requests": 104,
        "prefill_replays": 24,
        "decode_replays": 48,
        "fallbacks": 0,
    }


@pytest.mark.parametrize(
    ("gate_bps", "baseline_ms"),
    [(100, [85, 100, 115, 90, 135, 160]), (70, [100] * 6), (100, [100] * 6)],
)
@pytest.mark.parametrize(("shift_ns", "expected"), [(-1, "PASS"), (0, "FAIL"), (1, "FAIL")])
def test_gate_uses_decimal_samples(tmp_path, gate_bps, baseline_ms, shift_ns, expected):
    def samples(reduction_bps, offset_ns=0):
        rows = []
        for i, ms in enumerate(baseline_ms):
            center_ns = ms * 1_000_000 * (10_000 - reduction_bps) // 10_000
            if i == 0:
                center_ns += offset_ns
            rows.append([(center_ns + delta) / 1_000_000 for delta in (-1_000_000, 1_000_000)])
        return rows

    gate = gate_bps / 100
    timings = {
        "001-baseline": samples(0),
        "001-candidate": samples(200),
        "002-baseline": samples(0),
        "002-candidate": samples(gate_bps, shift_ns),
    }
    result = grader.assess(tmp_path, _campaign(tmp_path, gate=gate, timings=timings))
    assert result["quality_passed"] and result["graph_passed"]
    assert result["verdict"] == expected
    if shift_ns == 0:
        assert result["pair_reductions_pct"] == [2.0, gate]


@pytest.fixture
def evidence(tmp_path):
    digest = _campaign(tmp_path)
    directory = tmp_path / "trials/002-candidate"
    raw = grader.read(directory / "observations.json.gz")
    return digest, directory, raw, raw["cases"]["b8n1024"]


@pytest.mark.parametrize("fault", ["sid_order", "score", "tiny_score", "text"])
def test_quality_failure_despite_lower_latency(tmp_path, evidence, fault):
    digest, directory, raw, case = evidence
    sample = case["samples"][-1]
    row = sample["ranked"][-1]
    if fault == "sid_order":
        row[0], row[1] = row[1], row[0]
    elif fault == "score":
        row[1][1] += 1e-5
    elif fault == "tiny_score":
        row[-1][1] += 1e-8
    else:
        sample["texts"] = "0" * 64
    _store(directory, raw, 98)
    result = grader.assess(tmp_path, digest)
    assert result["verdict"] == "FAIL" and result["quality_passed"] is False


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("missing_snapshot", "Missing graph snapshot"),
        ("missing_counter", "Missing replay"),
        ("missing_fallback", "Missing or invalid graph counter"),
        ("renamed_counter", "Missing replay"),
        ("partial_shape", "Missing required graph"),
        ("inconsistent_counter", "inconsistent replay counters"),
        ("wrong_mode", "ACL graph"),
        ("wrong_shape", "Missing required graph"),
        ("wrong_kv", "KV bound"),
        ("reset", "counter reset"),
        ("missing_tail", "Final graph"),
        ("bool_counter", "invalid graph counter"),
        ("extra_replay", "topology changed"),
        ("raw_length", "raw_lengths"),
        ("effective_length", "effective_lengths"),
        ("missing_output", "Missing Beam"),
        ("missing_prompt", "input|order"),
        ("duplicate", "input|order"),
        ("missing", "Missing"),
        ("latency", "cycle"),
        ("overlap", "overlapping"),
    ],
)
def test_invalid_measurements_are_not_a_verdict(tmp_path, evidence, fault, error):
    digest, directory, raw, case = evidence
    sample = case["samples"][0]
    stats = sample["graph_after"]
    if fault == "missing_snapshot":
        del sample["graph_after"]
    elif fault == "missing_counter":
        del stats["replays"]["TND"]
    elif fault == "missing_fallback":
        del stats["fallbacks"]
    elif fault == "renamed_counter":
        stats["replays"]["Decode"] = stats["replays"].pop("decode")
    elif fault == "partial_shape":
        del stats["prefill_shapes"]
    elif fault == "inconsistent_counter":
        stats["replays"]["other"] = 0
    elif fault == "wrong_mode":
        stats["mode"] = "eager"
    elif fault == "wrong_shape":
        stats["gr_prefill_captures"] = [[8192, 4]]
    elif fault == "wrong_kv":
        stats["gr_prefill_kv_bounds"]["8192:8"] = 1023
    elif fault == "reset":
        stats["replays"]["decode"] = 0
    elif fault == "missing_tail":
        del case["after"]
    elif fault == "bool_counter":
        stats["fallbacks"] = False
    elif fault == "extra_replay":
        for end in (case["samples"][-1]["graph_after"], case["after"]):
            end["replays"]["TND"] += 1
    elif fault == "raw_length":
        sample["raw_lengths"][-1] += 1
    elif fault == "effective_length":
        sample["effective_lengths"][-1] -= 1
    elif fault == "missing_output":
        sample["ranked"][-1].pop()
    elif fault == "missing_prompt":
        sample["inputs"] = ""
    elif fault == "duplicate":
        case["samples"][1] = case["samples"][0]
    elif fault == "missing":
        case["samples"].pop()
    elif fault == "latency":
        case["samples"][0]["ms"] += 2
    else:
        raw["start"] = 1
    _store(directory, raw, 98)
    with pytest.raises(ValueError, match=error):
        grader.assess(tmp_path, digest)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "failed"),
        ("returncode", 1),
        ("returncode", False),
        ("returncode", 0.0),
        ("cleanup_verified", False),
        ("metric_error", "bad"),
    ],
)
def test_incomplete_execution(tmp_path, evidence, field, value):
    digest, directory, _, _ = evidence
    path = directory / "execution.json"
    _write(path, {**grader.read(path), field: value})
    with pytest.raises(ValueError, match="Incomplete trial"):
        grader.assess(tmp_path, digest)


def test_modified_observations_without_matching_digest(tmp_path, evidence):
    digest, directory, _, _ = evidence
    path = directory / "observations.json.gz"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Changed evidence"):
        grader.assess(tmp_path, digest)


@pytest.mark.parametrize(
    ("second", "code", "verdict"), [(98, 0, "PASS"), (99, 1, "FAIL"), (None, 2, "INCONCLUSIVE")]
)
def test_native_reassessment_is_read_only(tmp_path, capfd, second, code, verdict):
    from inferrsi.apps.cli import main

    digest = _campaign(tmp_path, second or 98)
    if second is None:
        digest = "0" * 64
    receipt = tmp_path / "result.json"
    receipt.write_bytes(b"original")
    assert (
        main(
            [
                "benchmarks",
                "run",
                "vllm-gr-onerec-npu",
                "assess",
                "--output-dir",
                str(tmp_path),
                "--plan-sha256",
                digest,
            ]
        )
        == code
    )
    assert json.loads(capfd.readouterr().out)["verdict"] == verdict
    assert receipt.read_bytes() == b"original"


@pytest.mark.parametrize(("counter", "adjust"), [("TND", -1), ("decode", -1), ("TND", 1)])
def test_compensating_replays_cannot_hide_a_missed_batch(tmp_path, evidence, counter, adjust):
    digest, directory, raw, case = evidence
    stats = case["samples"][0]["graph_after"]
    stats["replays"][counter] += adjust
    if counter == "decode":
        stats["full_dispatches"] += adjust
    _store(directory, raw, 98)
    result = grader.assess(tmp_path, digest)
    assert result["verdict"] == "FAIL" and result["graph_passed"] is False
    assert result["quality_passed"] is True and "speedup" not in result
    assert f"002-candidate: b8n1024 measured batch {int(adjust > 0)}" in result["error"]


@pytest.mark.parametrize("counter", ["misses", "fallbacks", "TND", "decode"])
def test_confirmed_candidate_graph_failure(tmp_path, evidence, counter):
    digest, directory, raw, case = evidence
    for end in (case["samples"][-1]["graph_after"], case["after"]):
        if counter in ("misses", "fallbacks"):
            end[counter] += 1
        elif counter == "TND":
            end["replays"]["TND"] -= 1
        else:
            end["replays"]["decode"] -= 2
            end["full_dispatches"] -= 2
    _store(directory, raw, 98)
    result = grader.assess(tmp_path, digest)
    assert result["verdict"] == "FAIL" and result["graph_passed"] is False
    assert "speedup" not in result and "measured batch 1" in result["error"]


@pytest.mark.parametrize("fault", ["quality", "graph", "incomplete"])
def test_invalid_final_baseline_overrides_candidate_failure(tmp_path, evidence, fault):
    digest, directory, raw, case = evidence
    case["samples"][0]["graph_after"]["replays"]["TND"] -= 1
    _store(directory, raw, 98)
    baseline = directory.parent / "002-baseline"
    control = grader.read(baseline / "observations.json.gz")
    obs = control["cases"]["b8n1024"]["samples"][0]
    if fault == "quality":
        obs["ranked"][0][1][1] += 1e-5
    elif fault == "graph":
        obs["graph_after"]["replays"]["TND"] -= 1
    else:
        del obs["graph_after"]
    _store(baseline, control, 100)
    with pytest.raises(ValueError, match="Unstable baseline|Missing graph snapshot"):
        grader.assess(tmp_path, digest)


@pytest.mark.parametrize(
    ("missing", "code", "verdict"), [(True, 2, "INCONCLUSIVE"), (False, 1, "FAIL")]
)
def test_cli_distinguishes_missing_evidence_from_missed_replay(
    tmp_path, capfd, evidence, missing, code, verdict
):
    from inferrsi.apps.cli import main

    digest, directory, raw, case = evidence
    sample = case["samples"][0]
    if missing:
        del sample["graph_after"]
    else:
        sample["graph_after"]["replays"]["TND"] -= 1
    _store(directory, raw, 98)
    rc = main(
        [
            "benchmarks",
            "run",
            "vllm-gr-onerec-npu",
            "assess",
            "--output-dir",
            str(tmp_path),
            "--plan-sha256",
            digest,
        ]
    )
    assert rc == code
    assert json.loads(capfd.readouterr().out)["verdict"] == verdict


def test_tied_beams_must_keep_reference_order(tmp_path):
    digest = _campaign(tmp_path)
    for slot in (tmp_path / "trials").iterdir():
        raw = grader.read(slot / "observations.json.gz")
        row = raw["cases"]["b1n128"]["samples"][0]["ranked"][0]
        row[1][1] = row[0][1]
        if slot.name == "001-candidate":
            row[0], row[1] = row[1], row[0]
        _store(slot, raw, 100 if slot.name.endswith("baseline") else 98)
    result = grader.assess(tmp_path, digest)
    assert result["verdict"] == "FAIL" and result["quality_passed"] is False
    assert result["graph_passed"] is True and "001-candidate" in result["error"]


def test_identical_sources_measure_noise_but_never_pass(tmp_path):
    result = grader.assess(tmp_path, _campaign(tmp_path, control=True))
    assert result["control"] and result["verdict"] == "FAIL"
    assert result["pair_reductions_pct"] == [2.0, 2.0]


def test_vllm_ascend_drift_is_inconclusive(tmp_path):
    digest = _campaign(tmp_path)
    slot = tmp_path / "trials" / "001-candidate"
    raw = grader.read(slot / "observations.json.gz")
    raw["env"]["versions"]["vllm-ascend"] = "0.36.0"
    _store(slot, raw, 98)
    with pytest.raises(ValueError, match="Different runtime or device"):
        grader.assess(tmp_path, digest)


@pytest.mark.parametrize("missing", ["torch-npu", "vllm-ascend"])
def test_missing_runtime_on_both_sides_is_incomplete(tmp_path, missing):
    digest = _campaign(tmp_path)
    for slot in (tmp_path / "trials").iterdir():
        raw = grader.read(slot / "observations.json.gz")
        del raw["env"]["versions"][missing]
        _store(slot, raw, 100 if slot.name.endswith("baseline") else 98)
    with pytest.raises(ValueError, match="runtime identity"):
        grader.assess(tmp_path, digest)


def test_standalone_checks_both_source_trees(tmp_path):
    base, other = [tmp_path / arm for arm in grader.ARMS]
    for root in (base, other):
        (root / "vllm_gr/platforms/npu").mkdir(parents=True)
        (root / "vllm_gr/__init__.py").touch()
    valid = other / "vllm_gr/platforms/npu/extra.py"
    valid.write_text("x = 1", encoding="utf-8")
    sources = grader.checked_sources(base, other)
    assert sources["baseline"] != sources["candidate"]
    with pytest.raises(ValueError, match="outside NPU"):
        grader.checked_sources(other, base)
    (other / "vllm_gr/__init__.py").write_text("x = 2", encoding="utf-8")
    with pytest.raises(ValueError, match="outside NPU"):
        grader.checked_sources(base, other)
