"""Role-specific S4 confidence, continuous measurements, diagnostics and replay."""

import json
import shutil
import time
from collections import Counter
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import _s4_diagnostic as diagnostic
from inferrsi.harness.evaluator import _s4_isolated as isolated
from inferrsi.harness.evaluator import _s4_matrix, _s4_review, median_ci, s4, service
from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence as replay
from inferrsi.harness.evaluator.service import assess_service_performance
from inferrsi.harness.evaluator.service_evidence import evaluation_reason
from inferrsi.harness.executor.serving import _isolated as client
from inferrsi.harness.executor.serving import s4 as driver
from inferrsi.harness.executor.serving.profile_receipt import read_service_attempt_profile
from tests.fixtures.service_reuse import campaign as campaign
from tests.harness.test_s4 import configuration, repetitions, start, submit, task_profile


def test_candidate_simultaneous_coverage_and_tail():
    paths = Counter({0: 1})
    for n in range(1, 65):
        rank = median_ci._candidate_rank(n)
        keep = 0 if rank is None else rank + 1
        paths = Counter({k: paths[k] + paths[k - 1] for k in range(keep, n - keep + 1)})
        assert sum(paths.values()) / 2**n >= 0.9
        if n == 16:
            assert sum(paths.values()) == 59280


def test_candidate_coverage_controls_driver_and_replay_after_slow_start(tmp_path):
    cfg = configuration(builtin=False)
    repetitions(cfg, 9)
    cfg["scenarios"][0]["minimum_waves"] = 8
    del cfg["sampling"]["s4"]
    cfg["sampling"].update(adaptive=True, s4_mode="task", early_reject=True)
    objective = cfg["objectives"][0]
    del objective["bucket_regression_pct"]
    objective.update(key="throughput", unit="tokens/s", gain_threshold=4)
    with pytest.raises(ValueError, match="early_reject"):
        _s4_matrix.sampling_policy(cfg)
    del cfg["sampling"]["early_reject"]
    plan = {"baseline_rule": s4.BASELINE_RULE, "evaluation_settings": cfg,
            "s4_policy": {"initial": _s4_matrix.sampling_policy(cfg)}}
    policy = s4.sampling_policy(plan, "candidate")
    ref = {"measurements": {"values": {"a": 100}}}
    attempt = {"kind": "round", "role": "candidate", "parent": ref, "initial": ref}
    rates = iter([103] * 3 + [105] * 6)

    def stage(name):
        return {"scenarios": {"text": {"workload": "mixed", "requests": 32, "successes": 32,
                                       "units": {"a": "tokens/s"}, "throughput": next(rates)}}}

    docs, stop, _ = driver.evaluate(tmp_path, tmp_path, cfg, attempt, {}, stage, policy=policy)
    assert stop is None and len(docs) == 8
    for n in (3, 5, 7):
        with pytest.raises(ValueError, match="Missing required"):
            service.aggregate_service_measurements(cfg, docs[:n], "candidate", matrix_policy=policy)
    measured = service.aggregate_service_measurements(cfg, docs, "candidate", matrix_policy=policy)
    assert measured["median_ci"]["n"] == 8 and measured["median_ci"]["confidence"] == 0.9
    assert service.service_trial_gate(plan, attempt, measured)["passed"]
    with pytest.raises(ValueError, match="Extra"):
        service.aggregate_service_measurements(cfg, docs + [stage("measure-009")], "candidate",
                                               matrix_policy=policy)


def test_role_specific_minima_and_budget():
    cfg = configuration()
    repetitions(cfg, 7)
    cfg["sampling"]["candidate"]["repetitions"] = 5
    cfg["sampling"]["adaptive"] = True
    plan = {"baseline_rule": s4.BASELINE_RULE, "evaluation_settings": cfg,
            "s4_policy": {"initial": _s4_matrix.sampling_policy(cfg)}}
    policy = s4.sampling_policy(plan, "candidate")
    assert median_ci.stopped([80] * 3, policy) is None
    assert median_ci.verify([80] * 5, policy)["confidence"] == 0.9
    for role in ("baseline", "final"):
        strict = s4.sampling_policy(plan, role)
        assert median_ci.stopped([80] * 5, strict) is None
        assert median_ci.verify([80] * 7, strict)["confidence"] == 0.95
    cfg["sampling"]["candidate"]["repetitions"] = 4
    with pytest.raises(ValueError, match="candidate"):
        _s4_matrix.sampling_policy(cfg)


@pytest.mark.parametrize("parent,gain,score", [(100, 10, 110), (0.1, 3, 0.103)])
def test_isolated_gain_boundary_passes(parent, gain, score):
    cfg = driver.configure_isolated(configuration())
    cfg["objectives"][0]["gain_threshold"] = gain
    ref = {"values": {"a": parent}, "s4_e2e_ms": dict.fromkeys(isolated.KINDS, 1000 / parent)}
    measured = {"values": {"a": score}, "s4_e2e_ms": dict.fromkeys(isolated.KINDS, 1000 / score)}
    assert assess_service_performance(cfg, measured, ref, ref)["passed"]


def test_legacy_adaptive_candidate_still_needs_seven():
    config = configuration()
    repetitions(config, 10)
    config["sampling"]["adaptive"] = True
    plan = {"baseline_rule": "paired-service/v1", "evaluation_settings": config,
            "s4_policy": {"initial": {"sampling": "adaptive", "ci_half_width_pct": 4}}}
    policy = s4.sampling_policy(plan, "candidate")
    assert median_ci.stopped([100] * 5, policy) is None
    assert median_ci.verify([100] * 7, policy)["confidence"] == 0.95


def test_review_requires_explicit_baseline_rule(tmp_path):
    with pytest.raises(TypeError, match="required keyword-only argument: 'baseline_rule'"):
        _s4_review.evaluate(tmp_path, tmp_path / "round", {}, {}, [], {}, None, None, replay=False)


@pytest.mark.parametrize("sampled,remaining", [(True, 4), (False, 4), (True, 0)])
def test_nonfinite_probability_is_a_replayable_violation(tmp_path, sampled, remaining):
    settings = configuration()
    config = settings["sampling"]["s4"]
    chosen = _s4_matrix.select(isolated.CASES)
    case = next(r for r in isolated.CASES if (r.ordinal in chosen) == sampled)
    scope = {"binding": {}, "config": config, "binding_quality": True,
             "reference": None, "repetitions": remaining + 1, "repetition": 1, "enforce": True}
    row = {"ordinal": case.ordinal}
    top = [[i, -2.0] for i in range(5)]

    def send(request, top_k, emit):
        for i in range(request.output_tokens):
            top[0][1] = float("nan") if i == 1 else -2.0
            emit(0, top)
        top.clear()
        return {"binding": {}}

    sample = client._send(scope, row, case, 5, sampled, send, lambda: 1)
    if sampled:
        assert sample[0][1][0] == [0, -2.0] and sample[1][1] == "nonfinite"
    else:
        assert sample == [] and row["probability_error"] == "nonfinite"
    rows = [{"id": r.ordinal} for r in isolated.CASES]
    for r in isolated.CASES:
        if r.ordinal in chosen:
            valid = [[0, [[i, -2.0] for i in range(5)]]] * r.output_tokens
            rows[r.ordinal - 1]["sample"] = sample if r == case else valid
    ledger = {"binding": {}, "repetition": 1, "selected": chosen, "rows": rows, "streams": []}
    summary = isolated._quality(scope, ledger, [row], 10)
    assert summary["violations"] == 1
    if remaining:
        assert summary["interrupted"] and s4.stop_assessment(summary)["verdict"] == "FAIL"
        return

    directory = tmp_path / "round"
    wave = s4.private_directory(tmp_path, directory) / "measure-001"
    wave.mkdir(parents=True)
    (wave / "s4.json").write_text(json.dumps(ledger))
    docs = [{"binding": {}, "s4": summary}]
    for replaying in (False, True):
        review = _s4_review.evaluate(
            tmp_path, directory, settings, {"role": "candidate"}, docs,
            {"samples": {"a": [100]}}, None, None, baseline_rule=s4.BASELINE_RULE, replay=replaying,
        )
        assert review["review_skipped"] == "invalid_probabilities"
        assert s4.quality_result(settings, {}, docs, review=review)["violations"] == 1


def test_private_unselected_errors_retain_only_the_strongest_marker():
    row, sample = {}, []
    top = [[i, -2.0] for i in range(5)]
    client._task_step(row, sample, False, [0, top, [[5, -4.0]]])
    assert row == {}
    client._task_step(row, sample, False, [0, top[:-1]])
    assert row == {"probability_error": "invalid"}
    client._task_step(row, sample, False, [0, top, [[5, float("-inf")]]])
    client._task_step(row, sample, False, [0, None])
    assert row == {"probability_error": "nonfinite"} and sample == []


@pytest.mark.parametrize("sampled", [True, False])
def test_private_task_nonfinite_survives_replay(tmp_path, monkeypatch, sampled):
    cfg = configuration()
    del cfg["sampling"]["s4"]
    driver.configure_task(cfg, "mixed")
    driver.configure_isolated(cfg, concurrency=2)
    load = isolated.options(cfg)
    driver.prepare_inputs(tmp_path, range(20000), range(30000, 50000))
    monkeypatch.chdir(tmp_path)
    target = None
    top = [[i, -2.0] for i in range(5)]
    ids = count()

    def prepare(kind, prefix):
        return {"binding": {}, "reset": True, "primed_tokens": len(prefix),
                "request_id": str(next(ids))}

    def send(request, top_k, emit):
        time.sleep(0.001)
        for _ in range(request.output_tokens - 1):
            emit(0, top)
        emit(0, [[0, float("nan")], *top[1:]] if request.ordinal == target else top)
        return {"binding": {}, "request_id": str(next(ids)), "input_tokens": request.input_tokens,
                "top_k": top_k,
                "cached_tokens": request.prefix_tokens if request.kind == "P" else 0,
                "chunks": 2, "kv_tokens": request.input_tokens, "overlap_steps": 4}

    result = tmp_path / "result.json"

    def collect(window, waves):
        docs = []
        for _ in range(waves):
            context = window.context({})
            client.measure(context, result, send, prepare)
            docs.append(json.loads(result.read_text()))
            window.append(docs[-1])
        return docs, Path(context["ledger"])

    baseline = tmp_path / "baseline"
    initial = _s4_review.TaskWindow(tmp_path, baseline, "mixed", None, load=load)
    clean, _ = collect(initial, 2)
    _s4_review.evaluate(tmp_path, baseline, cfg, {"role": "baseline"}, clean,
                        {"samples": {"a": [100, 100]}}, None, initial,
                        baseline_rule=s4.BASELINE_RULE, replay=False)
    anchor = {"binding": {}, "path": "baseline/attempt.json"}
    directory = tmp_path / "candidate"
    task = _s4_review.TaskWindow(tmp_path, directory, "mixed", anchor, load=load)
    target = next(r.ordinal for r in isolated.CASES if (r.ordinal in task.selected) == sampled)
    docs, path = collect(task, 7)
    ledger = json.loads(path.read_text())
    row = next(r for s in ledger["streams"] for r in s["rows"] if r["ordinal"] == target)
    logical = ledger["requests"][target - 1]
    assert "sample" not in row
    if sampled:
        assert logical["sample"][-1] == [0, "nonfinite"]
        assert "probability_error" not in row
    else:
        assert row["probability_error"] == "nonfinite" and "sample" not in logical
    assert "NaN" not in path.read_text() and "probability_error" not in result.read_text()

    def review(window, replaying):
        return _s4_review.evaluate(
            tmp_path, directory, cfg, {"role": "candidate", "initial": anchor}, docs,
            {"samples": {"a": [100] * 7}}, None, window,
            baseline_rule=s4.BASELINE_RULE, replay=replaying,
        )

    def replay_window():
        window = _s4_review.TaskWindow(
            tmp_path, directory, "mixed", anchor, load=load, replay=True,
        )
        for doc in docs:
            window.append(doc)
        return window

    live = review(task, False)
    assert s4.quality_result(cfg, {}, docs, review=live)["violations"] == 7
    replayed = replay_window()
    assert review(replayed, True) == live
    for window in (task, replayed):
        diagnostics = _s4_review.probability_review(window, cfg)
        assessment, quality = s4.exhausted(cfg, {}, docs, {"max_pilots": 7}, review=diagnostics)
        assert quality["violations"] == 7 and assessment["reason"] == "quality_gate_not_met"
    if sampled:
        assert live["review_skipped"] == "invalid_probabilities"
        logical["sample"][-1] = [0, top]
    else:
        del row["probability_error"]
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="evidence changed"):
        review(replay_window(), True)
    if sampled:
        cfg["commands"]["quality"] = ["business"]
        diagnostics = review(replay_window(), False)
        assert diagnostics["probability_errors"] == {"nonfinite": 6}
        assert review(replay_window(), True) == diagnostics
        assessment, quality = s4.exhausted(cfg, {}, docs, {"max_pilots": 7}, review=diagnostics)
        assert quality is None and assessment["verdict"] == "INCONCLUSIVE"
        return
    row["probability_error"] = "invalid"
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="Invalid task probability"):
        review(replay_window(), False)
    cfg["commands"]["quality"] = ["business"]
    diagnostics = review(replay_window(), False)
    assert diagnostics["probability_errors"] == {"nonfinite": 6, "invalid": 1}
    assert review(replay_window(), True) == diagnostics


def test_frozen_task_replays_recorded_v1_bucket_gate_and_v2_includes_boundary():
    fixture = Path(__file__).parents[1] / "fixtures/s4_v1_gate.json"
    recorded = json.loads(fixture.read_text())
    cfg = configuration()
    del cfg["sampling"]["s4"]
    driver.configure_task(cfg, "mixed")
    cfg["objectives"][0].update(
        gain_threshold=1, bucket_regression_pct=dict.fromkeys(isolated.KINDS, 5),
    )
    plan = {"baseline_rule": "paired-service/v1", "evaluation_settings": cfg,
            "s4_policy": {"initial": {"sampling": "fixed"}}}
    ref = {"measurements": recorded["parent"]}
    attempt = {"kind": "round", "role": "candidate", "parent": ref, "initial": ref}
    gate = service.service_trial_gate(plan, attempt, recorded["candidate"])
    assert gate == recorded["gate"]
    assert gate["metrics"]["a"]["gain_passed"] and not gate["passed"]
    plan["baseline_rule"] = s4.BASELINE_RULE
    current = service.service_trial_gate(plan, attempt, recorded["candidate"])
    assert current["passed"] and current["metrics"]["a"]["buckets"]["S"]["limits_passed"]


@pytest.mark.parametrize("reference", ["parent", "initial", "final"])
def test_decimal_bucket_limit_is_inclusive_for_each_reference(reference):
    obj = {"id": "a", "bucket_regression_pct": {"S": 5}}
    kwargs = dict.fromkeys(("parent", "initial", "final"))
    kwargs[reference] = {"values": {"a": 10}, "s4_e2e_ms": {"S": 0.3}}
    for value, allowed in [(0.315, True), (0.31500000000000006, False)]:
        measured = {"values": {"a": 11}, "s4_e2e_ms": {"S": value}}
        report = _s4_matrix.compare_buckets(obj, measured, **kwargs)
        assert report["buckets"]["S"]["limits_passed"] is allowed


def test_refill_and_third_window_only_above_limit():
    assert not isolated.extra([97.5, 102.5], 5)
    assert isolated.extra([97.5, 102.50000000000001], 5)
    cfg = isolated.options(driver.configure_isolated(configuration(), concurrency=2))
    for second, expected in [(110, [100, 110]), (130, [100, 130, 105])]:
        stream = isolated.Stream(cfg, "S")
        for i in range(2):
            assert stream.issue() == (0, None, 18 + i)
            stream.finish(i, 0, 10)
        for wave, ms in enumerate([100, second, 105], 1):
            for i in range(6):
                window, ordinal, _ = stream.issue()
                assert window == wave
                assert bool(ordinal) == (wave <= 2)
                stream.finish(i % 2, window, ms)
            if stream.done:
                break
        assert stream.means == expected and stream.done


@pytest.mark.parametrize("task", ["matrix", "private", "plain"])
def test_campaign_isolates_streams_replays_and_profiles_only_due_failures(campaign, task):
    if task == "private":
        cfg = task_profile(campaign, 7, "mixed", False)
    else:
        cfg = configuration(builtin=task == "matrix")
        if task == "plain":
            del cfg["sampling"]["s4"]
            cfg["sampling"]["s4_mode"] = "task"
    repetitions(cfg, 7)
    driver.configure_isolated(cfg, concurrency=2, profile_after_failures=2)
    cfg["sampling"]["ci_half_width_pct"] = 10000
    campaign["start"][campaign["start"].index("25")] = "80"
    protocol = campaign["repo"].parent / "protocol"
    tokens = range(20000)
    driver.prepare_inputs(protocol, tokens, range(30000, 50000))
    name = "s4_isolated_client.py"
    shutil.copy(Path(__file__).parents[1] / "fixtures" / name, protocol)
    for command in ("measure", "profile"):
        cfg["commands"][command][1] = "{protocol}/" + name
    # This corpus maps each decode slot to a distinct first token. Guards may drain alone.
    load = isolated.options(cfg)
    _, offset = isolated.inputs(tokens, load, "D")
    first_guard = tokens[offset + isolated.Stream(load, "D").next_guard]
    cfg["commands"]["measure"].insert(3, str(first_guard))
    start(campaign, cfg)
    root = campaign["root"]
    plan = json.loads((root / "plan.json").read_text())
    for i in (1, 2):
        record = submit(campaign, a=110 + i)["latest_observation"]
        assert record["assessment"]["reason"] == "performance_gate_not_met"
        execution = record["execution"]
        ci = execution["measurements"]["median_ci"]
        assert ci["converged"] and ci["n"] == 5
        assert not record["selected"]
        assert execution["profile_decision"] == {
            "failures": i, "kinds": [] if i == 1 else ["X", "S"],
        }
        assert bool(execution["profile"]) == (i == 2)
        assert evaluation_reason(root, plan, record) is None
        execution["profile_decision"]["failures"] += 1
        assert evaluation_reason(root, plan, record)
        execution["profile_decision"]["failures"] -= 1
    assert replay(root, record["path"])["status"] == "verified"
    receipt = root / record["path"] / "execution/profile/result.json"
    original = receipt.read_text()
    changed = json.loads(original)
    assert read_service_attempt_profile(root, record)
    changed["s4_diagnostic"]["classes"][0]["requests"] += 1
    receipt.write_text(json.dumps(changed))
    assert evaluation_reason(root, plan, record)
    assert read_service_attempt_profile(root, record) is None
    receipt.unlink()
    assert evaluation_reason(root, plan, record)
    receipt.write_text(original)
    assert evaluation_reason(root, plan, record) is None
    folder = root / ".private/s4" / record["path"] / "execution/measure-001"
    path = folder / ("requests.json" if task == "private" else "s4.json")
    if task == "plain":
        path = root / record["path"] / "execution/measure-001/load.json"
    evidence = json.loads(path.read_text())
    assert [s["kind"] for s in evidence["streams"]] == list(isolated.KINDS)
    for stream in evidence["streams"]:
        counts = Counter(r["window"] for r in stream["rows"])
        assert counts[0] >= 2 and counts[1] == counts[2] == 6 and counts[3] in (0, 6)
        if stream["kind"] == "D":
            scored = [r for r in stream["rows"] if r["window"]]
            for a, b in zip(scored[::2], scored[1::2], strict=True):
                assert a["lane"] != b["lane"]
                assert max(a["first"], b["first"]) < min(a["last"], b["last"])
    evidence["streams"][0]["rows"][0]["window"] = 1
    path.write_text(json.dumps(evidence))
    assert evaluation_reason(root, plan, record)


def test_diagnostic_requests_use_unique_suffixes_and_reserve_prime(tmp_path, monkeypatch):
    cfg = driver.configure_isolated(configuration(), concurrency=2)
    context = diagnostic.context(cfg, tmp_path, ["P"])
    driver.prepare_inputs(tmp_path, range(20000), range(30000, 50000))
    monkeypatch.setenv("INFERRSI_S4_DIAGNOSTIC", json.dumps(context))
    window = {"kind": "requests", "count": 15}
    monkeypatch.setenv("INFERRSI_PROFILE_WINDOW", json.dumps(window))
    sent = []

    def prepare(kind, prefix):
        assert kind == "P" and len(prefix) == 1024 and prefix[0] >= 30000
        return {"reset": True, "primed_tokens": len(prefix)}

    receipt = driver.diagnostic_load(prepare, sent.append)
    diagnostic.check({"s4_diagnostic": receipt}, context["load"], ["P"], window)
    assert len(sent) == len({r.token_ids for r in sent}) == 14
    assert len({r.token_ids[:1024] for r in sent}) == 1
    with pytest.raises(ValueError, match="unique"):
        diagnostic.counts(context["load"], ["P"], {**window, "count": 52})
    assert diagnostic.counts(context["load"], ["X", "D"], {**window, "count": 3}) == {
        "X": 1, "D": 2,
    }
    with pytest.raises(ValueError, match="unique"):
        diagnostic.counts(context["load"], ["D"], {**window, "count": 1})


def test_seconds_diagnostic_replenishes_until_each_class_finishes(tmp_path, monkeypatch):
    cfg = driver.configure_isolated(configuration(), concurrency=2)
    context = diagnostic.context(cfg, tmp_path, ["S", "X"])
    driver.prepare_inputs(tmp_path, range(20000), range(30000, 50000))
    monkeypatch.setenv("INFERRSI_S4_DIAGNOSTIC", json.dumps(context))
    window = {"kind": "seconds", "count": 2}
    monkeypatch.setenv("INFERRSI_PROFILE_WINDOW", json.dumps(window))
    clock = iter([0, 0.5, 1, 2, 3])
    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    sent = []
    receipt = driver.diagnostic_load(
        lambda k, p: {"reset": True, "primed_tokens": 0}, lambda r: sent.append(r.kind),
    )
    diagnostic.check({"s4_diagnostic": receipt}, context["load"], context["kinds"], window)
    assert sent == ["S"] * 12 + ["X"] * 6


def test_replay_checks_each_planned_profile_phase(tmp_path):
    cfg = driver.configure_isolated(configuration(), concurrency=2)
    cfg["profiler"] = {
        "workload": "trace", "window": {"kind": "requests", "warmup": 2, "active": 4},
    }
    execution = {"profile": {"attempt": "1"}, "binding": {}, "profile_decision": {"kinds": ["D"]}}
    output = tmp_path / "execution/profile"
    output.mkdir(parents=True)
    doc = {"binding": {}, "status": "completed", "validated": True}
    (output / "result.json").write_text(json.dumps(doc))
    for phase, n in (("warmup", 2), ("active", 4)):
        (output / phase).mkdir()
        (output / phase / "result.json").write_text(json.dumps({
            **doc, "workload": "trace", "window": {"kind": "requests", "phase": phase, "count": n},
            "s4_diagnostic": {
                "corpus": isolated.DIAGNOSTIC, "classes": [{"kind": "D", "requests": n}],
            },
        }))
    diagnostic.verify(tmp_path, cfg, execution)
    (output / "warmup/result.json").write_text((output / "active/result.json").read_text())
    with pytest.raises(ValueError, match="window"):
        diagnostic.verify(tmp_path, cfg, execution)
    diagnostic.verify(tmp_path, cfg, {**execution, "profile": None})


def test_streak_resets_on_promotion_and_epoch_and_skips_retries():
    load = isolated.options(driver.configure_isolated(configuration()))
    assert load["profile_after_failures"] == 3
    latencies = dict.fromkeys(isolated.KINDS, 100)
    parent = {"measurements": {"s4_e2e_ms": latencies}}
    attempt = {"kind": "round", "parent": parent, "round_number": 7, "reference_epoch": 2}
    fail = {"verdict": "FAIL", "reason": "performance_gate_not_met"}
    previous = [
        {**attempt, "round_number": n, "assessment": fail} for n in range(1, 7)
    ]
    measured = {"s4_e2e_ms": {**latencies, "H2": 120, "M": 110, "D": 94}}
    choose = diagnostic.profile_decision
    assert choose(load, previous, attempt, fail, measured)["failures"] == 1
    previous[-1]["assessment"] = {"verdict": "INCONCLUSIVE"}
    assert choose(load, previous, attempt, fail, measured)["kinds"] == ["H2", "D"]
    previous[3]["assessment"] = {"verdict": "PASS", "reason": "fixed_checks_satisfied"}
    assert choose(load, previous, attempt, fail, measured) == {"failures": 2, "kinds": []}
    previous[4]["reference_epoch"] = 1
    assert choose(load, previous, attempt, fail, measured)["failures"] == 1
    measured["s4_e2e_ms"]["D"] = 100
    assert choose(load, previous[:2], attempt, fail, measured)["kinds"] == ["H2"]


def test_reject_duplicate_corpus_and_invalid_configuration(tmp_path):
    cfg = configuration()
    driver.configure_isolated(cfg)
    driver.prepare_inputs(tmp_path, range(20000), range(20000))
    with pytest.raises(ValueError, match="prefix"):
        isolated.validate_inputs(cfg, tmp_path)
    cfg["sampling"]["isolated_mixed"]["profile_after_failures"] = False
    with pytest.raises(ValueError, match="profile_after"):
        isolated.options(cfg)


def test_duplicate_prefix_suffix_and_excess_guards_are_rejected(tmp_path):
    cfg = driver.configure_isolated(configuration(), concurrency=2)
    load = isolated.options(cfg)
    tokens = list(range(20000))
    _, offset = isolated.inputs(tokens, load, "P")
    tokens[offset:offset + 17] = [42] * 17
    driver.prepare_inputs(tmp_path, tokens, range(30000, 50000))
    with pytest.raises(ValueError, match="prefix"):
        isolated.validate_inputs(cfg, tmp_path)
    stream = isolated.Stream(load, "P")
    for _ in range(32):
        assert stream.issue()[0] == 0
        stream.finish(0, 0, 1)
    with pytest.raises(ValueError, match="guard budget"):
        stream.issue()


def test_replay_needs_scored_overlap_and_all_guards_but_excludes_drain_latency():
    cfg = isolated.options(driver.configure_isolated(configuration(), concurrency=2))
    segment = {"kind": "D", "reset": True, "primed_tokens": 0, "rows": []}
    rows = segment["rows"]
    state = isolated.Stream(cfg, "D")
    case = state.cases[0]
    active = {}

    def enqueue(lane, start):
        window, ordinal, _ = state.issue()
        end = start + [15, 100, 120, 101][window]
        row = {
            "lane": lane, "reserved": start - 1, "released": end + 2,
            "start": start, "first": start + 1, "last": end - 1, "end": end,
            "request_id": str(len(rows)), "window": window, "ordinal": ordinal,
            "cached_tokens": 0, "input_tokens": case.input_tokens,
            "output_tokens": case.output_tokens, "overlap_steps": 4 if window else 0, "top_k": 0,
        }
        rows.append(row)
        active[lane] = row

    enqueue(0, 1)
    enqueue(1, 1)
    position = 0
    while active:
        lane = min(active, key=lambda i: active[i]["end"])
        row = active.pop(lane)
        row["completion"] = position
        position += 1
        state.finish(lane, row["window"], row["end"] - row["start"])
        if not state.done:
            enqueue(lane, row["released"] + 1)
    result, _ = isolated._stream(cfg, segment, 0, 0, {}, [])
    assert result == {"e2e": 101, "windows_ms": [100, 120, 101]}
    scored = next(r for r in rows if r["window"] == 2)
    scored["overlap_steps"] = 0
    with pytest.raises(ValueError, match="decode"):
        isolated._stream(cfg, segment, 0, 0, {}, [])
    scored["overlap_steps"] = 4
    scored["reserved"] -= 1
    with pytest.raises(ValueError, match="dispatch"):
        isolated._stream(cfg, segment, 0, 0, {}, [])
    scored["reserved"] += 1
    rows.pop()
    with pytest.raises(ValueError, match="continuous"):
        isolated._stream(cfg, segment, 0, 0, {}, [])
