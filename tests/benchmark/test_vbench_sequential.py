"""Full-result replay and real dispatch-count savings with explicit synthetic workers."""

import random
import shutil
import sys
import time
from pathlib import Path

import pytest

from inferrsi.benchmark.artifacts import sha256, write_json
from inferrsi.benchmark.validators import vbench, vbench_device, vbench_worker
from inferrsi.benchmark.validators import vbench_sequential as seq
from inferrsi.benchmark.video_quality import evaluate, identity
from inferrsi.harness.evaluator.quality_risk import allocate
from tests.benchmark.test_vbench_fixed_target import constants


class SyntheticWorkers:
    """Injected Harness boundary: records every dispatch; no devices or subprocesses."""

    def __init__(self, plan):
        self.plan, self.generated, self.scored = plan, [], []
        self.interrupt_at = None
        self.wrong_identity_for = None

    def __call__(self, argv, protocol, step, deadline, _, **kwargs):
        assert time.monotonic() < deadline
        if self.interrupt_at and step.name == self.interrupt_at:
            step.mkdir(parents=True)
            raise ValueError("synthetic interruption after launch")
        step.mkdir(parents=True)
        write_json(kwargs["launch_path"], {"synthetic_launch": step.name})
        if "--probe" in argv:
            result = self.plan["scoring_context"]
        elif "--request" in argv:
            request = vbench.read(argv[argv.index("--request") + 1])
            source = Path(argv[argv.index("--candidate") + 1])
            config = vbench.read(source / "config.json")
            if "scene_pattern" in config:
                config["scene_quality"] = config["scene_pattern"][request["ordinal"]]
            write_json(request["output"], config)
            self.generated.append((source.name, request["id"]))
            result = {"identity": request["identity"]}
            if source.name == self.wrong_identity_for:
                result["identity"] = {**request["identity"], "attempt": "another-attempt"}
            device = config.get("inference_device", self.plan["generation"].get("device"))
            if device is not None:
                result["inference_device"] = device
        else:
            run = Path(argv[argv.index("--run") + 1])
            if "--scope" in argv:
                scope_path = Path(argv[argv.index("--scope") + 1])
                scope = vbench.read(scope_path)
                metadata = vbench.read(scope_path.with_suffix(".metadata.json"))
                dims = scope["dimensions"]
            else:
                metadata = vbench.read(run / "metadata.json")
                dims = vbench.DIMENSIONS
            scores = {}
            for dim in dims:
                rows = []
                for entry in metadata:
                    if dim not in entry["dimension"]:
                        continue
                    for video in entry["video_list"]:
                        quality = vbench.read(video)
                        value = quality["quality"]
                        if dim == "scene":
                            count = round(quality["scene_quality"] * 16)
                            rows.append({"video_path": video, "video_results": count / 16,
                                         "success_frame_count": count, "frame_count": 16})
                        else:
                            rows.append({"video_path": video, "video_results": value})
                scores[dim] = [sum(r["video_results"] for r in rows) / len(rows), rows]
            self.scored.append(step.name)
            result = {"identity": vbench.read(run / "identity.json"),
                      "media_contract_passed": True,
                      "scoring_context": self.plan["scoring_context"],
                      "dimensions": scores}
        write_json(step / "result.json", result)
        receipt = {"status": "completed", "returncode": 0, "cleanup_verified": True}
        write_json(step / "execution.json", receipt)
        return receipt


@pytest.fixture
def incremental(tmp_path, monkeypatch):
    monkeypatch.delenv("VBENCH_CACHE_DIR", raising=False)
    metadata = [{"prompt_en": "exact anchor", "dimension": [d for d in vbench.DIMENSIONS
                                                             if d != "scene"]}]
    metadata += [{"prompt_en": f"scene {i}", "dimension": ["scene"]} for i in range(64)]
    plan = vbench.make_plan(metadata, constants(), prompt_count=65, selection_seed=7,
                           max_loss_pct=1, generation={"layout": "batch1", "steps": 8},
                           media_contract={"width": 8, "height": 8, "frames": 16, "fps": "8/1"},
                           provenance={"fixture": "synthetic quality only"})
    # Test-only capability. Production configure() requires audited source hashes.
    plan["sequential"] = {"method": "finite-betting-v1", "risk_pct": 1, "batch_size": 8,
                          "bounded_dimensions": ["scene"]}
    plan["statistical_risk"] = {"status": "allocated_per_attempt", "total_pct": 1}
    protocol = tmp_path / "protocol"
    (protocol / "adapter").mkdir(parents=True)
    (protocol / "adapter/generate.py").write_text("# injected synthetic generator\n")
    (protocol / "score.py").write_text("# injected synthetic scorer\n")
    asset = tmp_path / "weights"
    asset.write_bytes(b"synthetic weights")
    plan.update(scorer_cache={"path": str(tmp_path / "model-cache")}, scorer_python=sys.executable,
                scorer_runtime_roots=[], device="cpu", worker_timeout_seconds=100,
                scoring_context={"runtime": {}, "artifacts": {}},
                assets=[{"path": str(asset), "sha256": sha256(asset)}])
    plan["resource_identity"] = vbench.protocol_resources_identity(protocol)
    write_json(protocol / "quality.json", plan)
    write_json(protocol / "resources.json", vbench.executable_files_identity(protocol))
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    for source in (baseline, candidate):
        source.mkdir()
        write_json(source / "config.json", {"quality": 1, "scene_quality": 1})
    workers = SyntheticWorkers(plan)
    ledger = tmp_path / "session-quality-risk.json"

    def run(*, phase="search", attempt="r1", directory=None, force_full=False):
        directory = directory or tmp_path / attempt
        return evaluate(protocol, candidate, baseline, directory, tmp_path / "cache",
                        phase=phase, attempt=attempt, launch=workers, force_full=force_full,
                        deadline=time.monotonic() + 100, python=sys.executable,
                        allocate_risk=lambda binding, token: allocate(
                            ledger, binding, 1, execution_token=token,
                            read=vbench.read, digest=vbench.digest))

    return plan, protocol, baseline, candidate, workers, ledger, run


@pytest.fixture
def device_incremental(incremental):
    plan, protocol, _, candidate, workers, _, run = incremental
    plan["generation"]["device"] = "cpu"
    plan["scoring_device_policy"] = vbench_device.POLICY
    write_json(protocol / "quality.json", plan)
    resources = vbench.executable_files_identity(protocol)
    resources.pop("resources.json")
    write_json(protocol / "resources.json", resources)
    return plan, candidate, workers, run


@pytest.mark.parametrize("phase", ["search", "final"])
@pytest.mark.parametrize("device,detail", [(None, "Inference device"), ("cuda:1", "frozen device")])
def test_sequential_device_must_match_before_scoring(device_incremental, tmp_path,
                                                    phase, device, detail):
    _, candidate, workers, run = device_incremental
    write_json(candidate / "config.json", {"quality": 1, "scene_quality": 1,
                                           "inference_device": device})
    for _ in range(2):
        with pytest.raises(ValueError, match=detail):
            run(phase=phase)
    assert sum(source == "candidate" for source, _ in workers.generated) == 1
    assert not any(stage.startswith("score-batch-") for stage in workers.scored)
    assert not (tmp_path / "r1/candidate-quality/completed.json").exists()


@pytest.mark.parametrize("side,force_full", [
    ("baseline", False), ("candidate", False), ("candidate", True),
])
def test_generation_identity_checked_before_scoring(device_incremental, tmp_path, side, force_full):
    _, _, workers, run = device_incremental
    workers.wrong_identity_for = side
    with pytest.raises(ValueError, match="Generated output identity"):
        run(force_full=force_full)
    assert sum(source == side for source, _ in workers.generated) == 1
    if side == "baseline":
        assert not workers.scored
        assert not list((tmp_path / "cache").glob("*/completed.json"))
    else:
        assert workers.scored.count("score") == 1
        assert not any(stage.startswith("score-batch-") for stage in workers.scored)
        assert not (tmp_path / "r1/candidate-quality/completed.json").exists()


@pytest.mark.parametrize("phase,force_full", [("search", False), ("final", False), ("final", True)])
def test_retained_generation_matches_frozen_execution(device_incremental, tmp_path,
                                                      phase, force_full):
    plan, _, _, run = device_incremental
    result = run(phase=phase, force_full=force_full)
    assert result["verdict"] == "PASS"
    if force_full:
        assert result["assessment_basis"] == "full_target_measurement"
    else:
        assert result["generation_requests_saved"] > 0
    for side in ("baseline", "candidate"):
        _check_generation_evidence(plan, result, tmp_path / "r1", side)


def _check_generation_evidence(plan, result, directory, side):
    paths = {name: directory / f"{name}-evidence" for name in ("baseline", "candidate")}
    paths[side] = shutil.copytree(paths[side], directory / f"{side}-copy")
    completed = paths[side] / "completed.json"
    manifest = vbench.read(completed)
    relative = next(path for path in manifest["evidence"]
                    if path.startswith("steps/generate-") and path.endswith("/result.json"))
    receipt = paths[side] / relative
    original = vbench.read(receipt)
    assert original["inference_device"] == "cpu"
    assert original["identity"] == result[f"{side}_identity"]

    def reject(value, detail, *, listed=True):
        write_json(receipt, value)
        if listed:
            manifest["evidence"][relative] = sha256(receipt)
        else:
            manifest["evidence"].pop(relative)
        write_json(completed, manifest)
        replay = vbench.assess(plan, paths["baseline"], paths["candidate"],
                               result["baseline_identity"], result["candidate_identity"])
        assert replay["verdict"] == "INCONCLUSIVE" and replay["quality_passed"] is None
        assert detail in replay["detail"]

    other = {**original["identity"], "source_sha256": "0" * 64}
    reject({**original, "identity": other}, "Generated output identity")
    reject({"inference_device": "cpu"}, "Generated output identity")
    if manifest.get("mode") == "sequential":
        reject({"identity": original["identity"]}, "Inference device")
        reject({**original, "inference_device": "cuda:1"}, "frozen device")
        reject([], "Expected a JSON object")
        reject(original, "complete stopping evidence", listed=False)
    else:
        reject(original, "Missing retained generation result", listed=False)


@pytest.mark.parametrize("scene_quality,verdict", [(1, "PASS"), (0, "FAIL")])
def test_online_stop_saves_generation_and_replays_offline(incremental, tmp_path,
                                                        scene_quality, verdict, monkeypatch):
    plan, protocol, baseline, candidate, workers, ledger, run = incremental
    write_json(candidate / "config.json", {"quality": 1, "scene_quality": scene_quality})
    result = run()
    assert result["verdict"] == verdict
    assert result["generation_requests_saved"] > 0
    actual_calls = sum(source == "candidate" for source, _ in workers.generated)
    assert actual_calls == result["completed"]["videos"] < len(plan["requests"])
    first = workers.generated.copy()
    assert run()["verdict"] == verdict
    assert workers.generated == first
    assert len(vbench.read(ledger)["allocations"]) == 1
    # Retained copies must work after the original run/cache no longer exists.
    retained = tmp_path / "r1"
    base_copy, candidate_copy = tmp_path / "base-copy", tmp_path / "candidate-copy"
    shutil.copytree(retained / "baseline-evidence", base_copy)
    shutil.copytree(retained / "candidate-evidence", candidate_copy)
    shutil.rmtree(retained)
    shutil.rmtree(tmp_path / "cache")
    monkeypatch.setattr(SyntheticWorkers, "__call__",
                        lambda *a, **k: pytest.fail("offline dispatch"))
    assessed = vbench.assess(plan, base_copy, candidate_copy,
                             identity(plan, baseline, phase="baseline_cache",
                                      attempt="immutable_baseline"),
                             identity(plan, candidate, phase="search", attempt="r1"))
    assert assessed["verdict"] == verdict
    (candidate_copy / "risk-allocation.json").write_text("{}")
    assert vbench.assess(plan, base_copy, candidate_copy,
                         assessed["baseline_identity"], assessed["candidate_identity"])[
                             "verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("stage", ["generate-", "score-batch-"])
def test_non_object_execution_receipt_is_inconclusive(incremental, tmp_path, monkeypatch, stage):
    plan, _, _, _, _, _, run = incremental
    result = run()
    assert result["verdict"] == "PASS"
    baseline = tmp_path / "r1/baseline-evidence"
    candidate = tmp_path / "r1/candidate-evidence"
    completed = candidate / "completed.json"
    manifest = vbench.read(completed)
    assert manifest["mode"] == "sequential"
    relative = next(path for path in manifest["evidence"]
                    if path.startswith(f"steps/{stage}") and path.endswith("/execution.json"))
    execution = candidate / relative
    monkeypatch.setattr(SyntheticWorkers, "__call__",
                        lambda *a, **k: pytest.fail("offline dispatch"))

    def check_rejection(detail):
        before = sha256(execution), sha256(completed)
        assessed = vbench.assess(plan, baseline, candidate,
                                 result["baseline_identity"], result["candidate_identity"])
        assert assessed["verdict"] == "INCONCLUSIVE"
        assert assessed["quality_passed"] is None
        assert assessed["reason"] == "incomplete_or_invalid_quality_evidence"
        assert assessed["detail"] == detail
        assert (sha256(execution), sha256(completed)) == before

    for receipt in ([], None, 1):
        write_json(execution, receipt)
        check_rejection("Sequential retained evidence changed")
        manifest["evidence"][relative] = sha256(execution)
        write_json(completed, manifest)
        check_rejection("Incomplete sequential worker or unconfirmed cleanup")


def test_final_is_independent_and_missing_ledger_cannot_restart(incremental):
    _, _, _, _, workers, ledger, run = incremental
    result = run()
    before = len(workers.generated)
    final = run(phase="final", attempt="f1")
    assert final["verdict"] == "PASS"
    assert len(workers.generated) > before
    assert final["candidate_identity"] != result["candidate_identity"]
    assert final["statistical_risk"]["ordinal"] == 2
    ledger.unlink()
    with pytest.raises(ValueError, match="cannot reset"):
        run(attempt="r2")


def test_attempt_cannot_buy_a_fresh_order_by_changing_directory(incremental, tmp_path):
    _, _, _, _, _, ledger, run = incremental
    run()
    with pytest.raises(ValueError, match="different execution/order"):
        run(directory=tmp_path / "different-run-directory")
    assert len(vbench.read(ledger)["allocations"]) == 1


def test_full_result_replay_agrees_and_does_not_claim_real_savings(incremental, tmp_path):
    plan, _, baseline, candidate, _, _, run = incremental
    exact = run(force_full=True)
    assert exact["assessment_basis"] == "full_target_measurement"
    report = seq.replay(plan, tmp_path / "r1/baseline-evidence", tmp_path / "r1/candidate-evidence",
                        identity(plan, baseline, phase="baseline_cache",
                                 attempt="immutable_baseline"),
                        identity(plan, candidate, phase="search", attempt="r1"),
                        repetitions=4, order_seed=9, alpha=.005)
    assert report["actual_generation_saved"] == 0
    assert report["decision_disagreements"] == report["coverage_failures"] == 0
    assert all(r["simulated_requests_saved"] > 0 for r in report["runs"])


def test_replay_preserves_early_inconclusive_and_actual_observed_prefix(
        incremental, tmp_path, monkeypatch):
    from argparse import Namespace

    from inferrsi.apps.workflows.video_quality import run as app_run
    from inferrsi.harness.executor.trials import external

    plan, protocol, baseline, candidate, workers, ledger, run = incremental
    plan["max_loss_pct"] = .35
    write_json(protocol / "quality.json", plan)
    resources = vbench.executable_files_identity(protocol)
    resources.pop("resources.json", None)
    write_json(protocol / "resources.json", resources)
    _, _, order = seq.layout(plan)
    random.Random(19).shuffle(order)
    pattern = [1] * len(plan["requests"])
    for key in order[32:]:
        pattern[int(key)] = 0
    write_json(candidate / "config.json", {"quality": 1, "scene_quality": 1,
                                           "scene_pattern": pattern})
    monkeypatch.setattr(random.SystemRandom, "shuffle",
                        lambda self, values: values.__setitem__(slice(None), order))
    monkeypatch.setattr(external, "execute_trial", workers)
    args = Namespace(result=tmp_path / "online/result.json", cache=tmp_path / "cache",
                     candidate=candidate, baseline=baseline, risk_ledger=ledger, full_target=False,
                     side="candidate", phase="search", attempt="online")
    online = app_run(args, protocol)
    assert online["verdict"] == "INCONCLUSIVE"
    assert "Empty confidence sequence" in online["detail"]
    assert online["completed"]["videos"] == 57
    assert sum(source == "candidate" for source, _ in workers.generated) == 57
    exact = run(force_full=True, attempt="exact-control")
    assert exact["verdict"] == "FAIL"
    report = seq.replay(
        plan, tmp_path / "exact-control/baseline-evidence",
        tmp_path / "exact-control/candidate-evidence",
        identity(plan, baseline, phase="baseline_cache", attempt="immutable_baseline"),
        identity(plan, candidate, phase="search", attempt="exact-control"),
        repetitions=1, order_seed=19, alpha=.005)
    simulated = report["runs"][0]
    assert report["full_verdict"] == "FAIL"
    assert simulated["verdict"] == online["verdict"]
    assert simulated["observations"] == online["completed"]["videos"]
    assert simulated["simulated_requests_saved"] == 65 - 57
    assert simulated["statistical_prefix"] == 56
    assert simulated["quality_passed"] is None
    assert simulated["agrees_with_full_result"] is False
    assert report["coverage_failures"] == report["inconclusive_runs"] == 1


def test_near_boundary_runs_full_original_scorer(incremental, tmp_path, monkeypatch):
    from inferrsi.benchmark.confidence_sequence import FiniteBettingCS

    plan, _, baseline, candidate, workers, _, run = incremental
    original_interval = FiniteBettingCS.interval

    def interval_before_exhaustion(self):
        if len(self.values) == self.size:
            pytest.fail("Full coverage must use the exact scorer, without another statistical gate")
        return original_interval(self)

    monkeypatch.setattr(FiniteBettingCS, "interval", interval_before_exhaustion)
    # Scene has 1/45 of total weight: losing half gives 1.111...%, just over the gate.
    write_json(candidate / "config.json", {"quality": 1, "scene_quality": .5})
    result = run()
    assert result["verdict"] == "FAIL"
    assert result["assessment_basis"] == "full_target_measurement"
    assert workers.scored[-1] == "score"
    assert workers.scored.count("score") == 2  # Baseline once, candidate exact once.
    _, _, remaining = seq.layout(plan)
    last = len(seq.blocks(plan, remaining)) - 1
    assert f"score-batch-{last:06d}" not in workers.scored
    assert sum(source == "candidate" for source, _ in workers.generated) == 65
    assert len(list((tmp_path / "r1/candidate-quality/media").glob("*/*.mp4"))) == 65
    report = seq.replay(
        plan, tmp_path / "r1/baseline-evidence", tmp_path / "r1/candidate-evidence",
        identity(plan, baseline, phase="baseline_cache", attempt="immutable_baseline"),
        identity(plan, candidate, phase="search", attempt="r1"),
        repetitions=1, order_seed=19, alpha=.005)
    assert report["runs"][0]["verdict"] == result["verdict"]
    assert report["runs"][0]["observations"] == 65
    assert report["runs"][0]["simulated_requests_saved"] == 0


def test_interrupted_launch_is_not_reissued_or_risk_refunded(incremental):
    _, _, _, _, workers, ledger, run = incremental
    workers.interrupt_at = "score-batch-000001"
    with pytest.raises(ValueError, match="synthetic interruption"):
        run()
    calls = workers.generated.copy()
    workers.interrupt_at = None
    with pytest.raises(ValueError, match="Unconfirmed quality launch"):
        run()
    assert workers.generated == calls
    assert len(vbench.read(ledger)["allocations"]) == 1


def test_unknown_scorer_is_exact_only_and_normalization_is_not_a_bound(incremental, tmp_path):
    plan, _, _, _, _, _, _ = incremental
    seq.configure(plan, tmp_path, risk_pct=1, batch_size=8)
    assert plan["sequential"]["bounded_dimensions"] == []
    _, mandatory, rest = seq.layout(plan)
    assert len(mandatory) == 65 and rest == []


def test_dimension_count_and_order_errors_fail_closed(incremental):
    plan, _, _, _, _, _, _ = incremental
    with pytest.raises(ValueError, match="16-frame"):
        seq.count_value("scene", {"success_frame_count": 1, "frame_count": 2, "video_results": .5})
    with pytest.raises(ValueError, match="permutation"):
        seq.blocks(plan, ["000000"])


@pytest.mark.parametrize("pattern", [[0] * 65, [i % 2 for i in range(65)],
                                     [0 if i < 3 else 1 for i in range(65)]])
def test_full_replay_bad_heterogeneous_and_rare_degradation(incremental, tmp_path, pattern):
    plan, _, baseline, candidate, _, _, run = incremental
    write_json(candidate / "config.json", {"quality": 1, "scene_quality": 1,
                                            "scene_pattern": pattern})
    full = run(force_full=True)
    report = seq.replay(plan, tmp_path / "r1/baseline-evidence", tmp_path / "r1/candidate-evidence",
                        identity(plan, baseline, phase="baseline_cache",
                                 attempt="immutable_baseline"),
                        identity(plan, candidate, phase="search", attempt="r1"),
                        repetitions=2, order_seed=23, alpha=.005)
    assert report["full_verdict"] == full["verdict"]
    assert report["decision_disagreements"] == report["coverage_failures"] == 0


def test_confirmed_batch_recovers_without_regeneration(incremental, monkeypatch):
    from inferrsi.benchmark import video_quality_sequential as runner

    _, _, _, _, workers, ledger, run = incremental
    real_write = runner.atomic_write_json

    def interrupt(path, value):
        if path.name == "completed.json":
            raise ValueError("synthetic interruption before stopping receipt commit")
        real_write(path, value)

    monkeypatch.setattr(runner, "atomic_write_json", interrupt)
    with pytest.raises(ValueError, match="before stopping receipt"):
        run()
    generated = workers.generated.copy()
    monkeypatch.setattr(runner, "atomic_write_json", real_write)
    assert run()["verdict"] == "PASS"
    assert workers.generated == generated
    assert len(vbench.read(ledger)["allocations"]) == 1


def test_apps_injects_shared_risk_allocator(incremental, tmp_path, monkeypatch):
    from argparse import Namespace

    from inferrsi.apps.workflows.video_quality import run as app_run
    from inferrsi.harness.executor.trials import external

    _, protocol, baseline, candidate, workers, ledger, _ = incremental
    monkeypatch.setattr(external, "execute_trial", workers)
    args = Namespace(result=tmp_path / "app-round/result.json", cache=tmp_path / "cache",
                     candidate=candidate, baseline=baseline, risk_ledger=ledger, full_target=False,
                     side="candidate", phase="search", attempt="app-round")
    result = app_run(args, protocol)
    assert result["verdict"] == "PASS"
    assert result["statistical_risk"]["ordinal"] == 1
    assert result["generation_requests_saved"] > 0


def test_real_worker_scores_only_declared_scope_and_media(incremental, tmp_path, monkeypatch):
    from types import SimpleNamespace

    plan, protocol, _, candidate, _, _, _ = incremental
    run = tmp_path / "worker-run"
    run.mkdir()
    write_json(run / "identity.json", identity(plan, candidate, phase="search", attempt="r1"))
    selected = plan["requests"][:2]
    scope = {"request_ids": [r["id"] for r in selected], "dimensions": ["scene"]}
    path = run / "scope.json"
    write_json(path, scope)
    write_json(path.with_suffix(".metadata.json"), [{"synthetic": "complete scope metadata"}])
    computed, checked = [], []
    modules = []
    for dimension in vbench.DIMENSIONS:
        def compute(metadata_path, device, submodules, dim=dimension):
            assert Path(metadata_path) == path.with_suffix(".metadata.json")
            computed.append(dim)
            return .5, []
        modules.append(SimpleNamespace(**{"compute_" + dimension: compute}))
    monkeypatch.setattr(vbench_worker, "setup", lambda *a: (
        modules, {d: {} for d in vbench.DIMENSIONS}, plan["scoring_context"]))
    monkeypatch.setattr(vbench_worker, "load_clip", lambda file, _: checked.append(file))
    monkeypatch.setattr(vbench_worker, "_contract_errors", lambda *a: [])
    result = vbench_worker.score(protocol, run, path)
    assert computed == ["scene"]
    assert checked == [run / r["media"] for r in selected]
    assert set(result["dimensions"]) == {"scene"}


def test_only_complete_frozen_prefix_is_consumed(incremental):
    plan, _, _, _, _, _, _ = incremental
    _, mandatory, remaining = seq.layout(plan)
    order = remaining.copy()
    scores = {d: [1, []] for d in vbench.DIMENSIONS}
    base_values = {"scene": {key: seq.rational(1) for key in remaining}}
    engine = seq.Decision(plan, scores, base_values, order, {"alpha": ".005"})
    first_scope = seq.blocks(plan, order)[0]
    engine.add(first_scope, {d: scores[d] for d in first_scope["dimensions"]}, {})
    wrong = {"request_ids": [order[1]], "dimensions": ["scene"]}
    with pytest.raises(ValueError, match="contiguous prefix"):
        engine.add(wrong, {"scene": [1, []]}, {"scene": {order[1]: seq.rational(1)}})
    assert engine.seen == set(mandatory)


@pytest.mark.parametrize("mismatch", ["counts", "exact_score"])
def test_unqualified_scorer_falls_back_to_full_without_spending_risk(
        incremental, monkeypatch, mismatch):
    plan, _, _, _, workers, ledger, run = incremental
    original = SyntheticWorkers.__call__

    def order_sensitive(self, argv, protocol, step, deadline, _, **kwargs):
        record = original(self, argv, protocol, step, deadline, _, **kwargs)
        if step.name.startswith("qualify-"):
            raw = vbench.read(step / "result.json")
            if mismatch == "counts" and "scene" in raw["dimensions"]:
                score = raw["dimensions"]["scene"]
                score[1][0]["success_frame_count"] -= 1
                score[1][0]["video_results"] -= 1 / 16
                score[0] = sum(row["video_results"] for row in score[1]) / len(score[1])
            if mismatch == "exact_score" and "imaging_quality" in raw["dimensions"]:
                raw["dimensions"]["imaging_quality"][0] -= .001
            write_json(step / "result.json", raw)
        return record

    monkeypatch.setattr(SyntheticWorkers, "__call__", order_sensitive)
    result = run()
    assert result["verdict"] == "PASS"
    assert result["assessment_basis"] == "full_target_measurement"
    assert result["scorer_batching_qualification"]["qualified"] is False
    assert not ledger.exists()
    qualification_calls = [stage for stage in workers.scored if stage.startswith("qualify-")]
    assert len(qualification_calls) == (2 if mismatch == "counts" else 1)
    assert not any(stage.startswith("score-batch-") for stage in workers.scored)
    assert sum(source == "candidate" for source, _ in workers.generated) == len(plan["requests"])


def test_scorer_qualification_is_cached_for_the_same_retained_baseline(incremental):
    _, _, _, _, workers, _, run = incremental
    assert run()["scorer_batching_qualification"]["qualified"] is True
    qualified_stages = [stage for stage in workers.scored if stage.startswith("qualify-")]
    assert qualified_stages
    assert run(attempt="r2")["verdict"] == "PASS"
    assert [stage for stage in workers.scored if stage.startswith("qualify-")] == qualified_stages


def test_qualification_unknown_launch_prevents_candidate_dispatch(incremental):
    _, _, _, _, workers, ledger, run = incremental
    workers.interrupt_at = "qualify-000001"
    with pytest.raises(ValueError, match="synthetic interruption"):
        run()
    workers.interrupt_at = None
    with pytest.raises(ValueError, match="Unconfirmed quality launch"):
        run()
    assert not ledger.exists()
    assert not any(source == "candidate" for source, _ in workers.generated)


@pytest.mark.parametrize("change", ["missing", "other_baseline"])
def test_partial_admission_requires_bound_qualification_evidence(incremental, tmp_path, change):
    plan, _, _, _, _, _, run = incremental
    result = run()
    directory = tmp_path / "r1/candidate-quality"
    certificate = directory / "scorer-qualification/completed.json"
    manifest = vbench.read(directory / "completed.json")
    if change == "missing":
        certificate.unlink()
        manifest["evidence"].pop("scorer-qualification/completed.json")
    else:
        record = vbench.read(certificate)
        record["identity"]["baseline_evidence_sha256"] = "different synthetic corpus"
        write_json(certificate, record)
        manifest["evidence"]["scorer-qualification/completed.json"] = sha256(certificate)
    write_json(directory / "completed.json", manifest)
    assert vbench.assess(plan, tmp_path / "r1/baseline-evidence", directory,
                         result["baseline_identity"], result["candidate_identity"])[
                             "verdict"] == "INCONCLUSIVE"


def test_decision_empty_confidence_sequence_retains_inconclusive_instead_of_false_pass():
    metadata = [{"prompt_en": "exact anchor",
                 "dimension": [d for d in vbench.DIMENSIONS if d != "scene"]}]
    metadata += [{"prompt_en": f"scene {i}", "dimension": ["scene"]} for i in range(100)]
    plan = vbench.make_plan(metadata, constants(), prompt_count=101, selection_seed=7,
                            max_loss_pct=1.9, generation={"layout": "batch1", "steps": 8},
                            media_contract={"width": 8, "height": 8, "frames": 16, "fps": "8/1"},
                            provenance={"fixture": "synthetic quality only"})
    plan["sequential"] = {"method": "finite-betting-v1", "risk_pct": 1, "batch_size": 10,
                          "bounded_dimensions": ["scene"]}
    exact, first, order = seq.layout(plan)
    scores = {d: [1.0, []] for d in vbench.DIMENSIONS}
    base_values = {"scene": {key: seq.rational(1) for key in order}}
    exact_scope = {"request_ids": first, "dimensions": exact}
    exact_scores = {d: [1.0, []] for d in exact}

    # Lower-tail empty CS: previously collapsed hi down to lo and returned false PASS.
    lower_engine = seq.Decision(plan, scores, base_values, order, {"alpha": ".05"})
    lower_engine.add(exact_scope, exact_scores, {})
    lower_engine.add(
        {"request_ids": order[:20], "dimensions": ["scene"]},
        {"scene": [0.0, []]},
        {"scene": {key: seq.rational(0) for key in order[:20]}},
    )
    assert lower_engine.result()["verdict"] == "INCONCLUSIVE"
    previous_lower = (lower_engine.cs["scene"].lower, lower_engine.cs["scene"].upper)
    lower_engine.add(
        {"request_ids": order[20:70], "dimensions": ["scene"]},
        {"scene": [1.0, []]},
        {"scene": {key: seq.rational(1) for key in order[20:70]}},
    )
    with pytest.raises(ValueError, match="Empty confidence sequence; retain INCONCLUSIVE evidence"):
        lower_engine.result()
    assert (lower_engine.cs["scene"].lower, lower_engine.cs["scene"].upper) == previous_lower

    # Upper-tail empty CS: previously collapsed lo up to hi and returned false PASS.
    upper_engine = seq.Decision(plan, scores, base_values, order, {"alpha": ".005"})
    upper_engine.add(exact_scope, exact_scores, {})
    upper_engine.add(
        {"request_ids": order[:10], "dimensions": ["scene"]},
        {"scene": [1.0, []]},
        {"scene": {key: seq.rational(1) for key in order[:10]}},
    )
    upper_engine.result()
    previous_upper = (upper_engine.cs["scene"].lower, upper_engine.cs["scene"].upper)
    upper_engine.add(
        {"request_ids": order[10:62], "dimensions": ["scene"]},
        {"scene": [0.0, []]},
        {"scene": {key: seq.rational(0) for key in order[10:62]}},
    )
    with pytest.raises(ValueError, match="Empty confidence sequence; retain INCONCLUSIVE evidence"):
        upper_engine.result()
    assert (upper_engine.cs["scene"].lower, upper_engine.cs["scene"].upper) == previous_upper


def test_online_app_and_replay_retain_inconclusive_on_bisection_empty_cs(
        incremental, tmp_path, monkeypatch):
    from argparse import Namespace

    from inferrsi.apps.workflows.video_quality import run as app_run
    from inferrsi.harness.executor.trials import external

    plan, protocol, baseline, candidate, workers, ledger, run = incremental
    plan["max_loss_pct"] = 1.4
    write_json(protocol / "quality.json", plan)
    resources = vbench.executable_files_identity(protocol)
    resources.pop("resources.json", None)
    write_json(protocol / "resources.json", resources)
    _, _, order = seq.layout(plan)
    random.Random(19).shuffle(order)
    pattern = [0] * len(plan["requests"])
    for key in order[:8]:
        pattern[int(key)] = 1
    write_json(candidate / "config.json", {"quality": 1, "scene_quality": 1,
                                           "scene_pattern": pattern})
    monkeypatch.setattr(random.SystemRandom, "shuffle",
                        lambda self, values: values.__setitem__(slice(None), order))
    monkeypatch.setattr(external, "execute_trial", workers)
    args = Namespace(result=tmp_path / "bisect-online/result.json", cache=tmp_path / "cache",
                     candidate=candidate, baseline=baseline, risk_ledger=ledger, full_target=False,
                     side="candidate", phase="search", attempt="bisect-online")
    online = app_run(args, protocol)
    assert online["verdict"] == "INCONCLUSIVE"
    assert online["quality_passed"] is None
    assert "Empty confidence sequence" in online["detail"]
    assert online["completed"]["videos"] == 57
    assert sum(source == "candidate" for source, _ in workers.generated) == 57
    exact = run(force_full=True, attempt="bisect-exact-control")
    assert exact["verdict"] == "FAIL"
    report = seq.replay(
        plan, tmp_path / "bisect-exact-control/baseline-evidence",
        tmp_path / "bisect-exact-control/candidate-evidence",
        identity(plan, baseline, phase="baseline_cache", attempt="immutable_baseline"),
        identity(plan, candidate, phase="search", attempt="bisect-exact-control"),
        repetitions=1, order_seed=19, alpha=.005)
    simulated = report["runs"][0]
    assert report["full_verdict"] == "FAIL"
    assert simulated["verdict"] == online["verdict"] == "INCONCLUSIVE"
    assert simulated["observations"] == online["completed"]["videos"] == 57
    assert simulated["statistical_prefix"] == 56
    assert simulated["quality_passed"] is None
    assert report["coverage_failures"] == report["inconclusive_runs"] == 1
