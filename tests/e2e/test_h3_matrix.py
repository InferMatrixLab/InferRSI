import json
import shutil
import sqlite3
import subprocess
import sys
import time
from argparse import Namespace
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace

import benchmark_profile
import h3_matrix as matrix
import pytest
from optimization_artifacts import h3_usage, packaged_attempt, packaged_metrics

from inferrsi.apps.cli import main
from inferrsi.benchmark.summary import POLICY
from inferrsi.harness.manager import _state
from inferrsi.harness.records.artifact_primitives import digest as object_digest
from tests.apps.test_optimization_session import task as task  # noqa: F401


def arguments(**changes):
    return Namespace(
        **(
            dict(
                strong_model="strong",
                weak_model=None,
                rounds=2,
                arm_minutes=420,
                profile_timeout=2400,
                evaluation_timeout=4800,
                target_speedup=1.1,
                effort="high",
            )
            | changes
        )
    )


def test_h3_matrix_order_cost_and_bounds(tmp_path):
    pair = matrix.plan(arguments())
    assert [a["id"] for a in pair["arms"]] == ["strong-direct", "strong-rsi"]
    assert pair["max_device_hours"] == pair["max_execution_s"] * 4 / 3600
    assert pair["task_files"]["baseline.py"] == pair["baseline_sha256"]
    four = matrix.plan(arguments(weak_model="small"))
    assert [a["id"] for a in four["arms"]][2:] == ["weak-direct", "weak-rsi"]
    for opts in (
        {"weak_model": "strong"},
        {"rounds": 7},
        {"target_speedup": float("nan")},
        {"arm_minutes": 100},
        {"output": matrix.ROOT / "private"},
        {"deadline": time.time() + pair["max_execution_s"] - 1},
    ):
        with pytest.raises(ValueError):
            matrix.plan(arguments(**opts))
    usage = h3_usage(
        dict(
            source="codex_exec_turn_completed",
            coverage="complete",
            input_tokens=100,
            cached_input_tokens=90,
            output_tokens=20,
        )
    )
    assert usage["total_tokens"] is None and usage["observed_tokens"] == 120
    rates = dict(
        source="contract-A",
        currency="USD",
        input_per_million=10,
        cache_read_per_million=1,
        output_per_million=20,
    )
    assert matrix.estimate(usage, rates)["amount"] == pytest.approx(590 / 1e6)
    assert matrix.estimate(usage, None) is None
    assert matrix.estimate(dict(usage, turn_coverage="partial"), rates) is None
    assert matrix.estimate(dict(usage, cached_input_tokens=120), rates) is None
    with pytest.raises(ValueError):
        matrix.estimate(usage, dict(rates, source=""))
    with pytest.raises(FileExistsError):
        matrix.run(arguments(output=tmp_path), pair)


def test_h3_profile_is_bound_not_a_score_and_never_retried(tmp_path, monkeypatch):
    from inferrsi.harness.executor.trials import external

    retained = tmp_path / "retained.py"
    retained.write_text("''")
    reference = tmp_path / "reference.json"
    reference.write_text("{}")
    output = tmp_path / "one/artifacts/h3_round-profile-5.json"
    output.parent.mkdir(parents=True)
    calls = []

    def replay(argv, cwd, trial_dir, deadline, key, **kwargs):
        assert "--diagnostic-only" in argv and kwargs["include_cleanup"]
        assert 0 < deadline - time.monotonic() <= 42
        calls.append(argv)
        folder = Path(argv[-1])
        folder.mkdir()
        traces = Path(argv[1].split("=", 1)[1])
        assert "--type=db" in argv
        for i in range(4):
            capture = traces / f"PROF_{i}"
            capture.mkdir()
            db = capture / "msprof_1.db"
            with closing(sqlite3.connect(db)) as conn:
                conn.executescript("""
                    CREATE TABLE TASK (deviceId,globalTaskId,startNs,endNs);
                    CREATE TABLE COMPUTE_TASK_INFO(name,globalTaskId);
                    CREATE TABLE STRING_IDS(id,value);
                    INSERT INTO STRING_IDS VALUES(11,'MatMul');
                    INSERT INTO COMPUTE_TASK_INFO VALUES(11,1),(11,2);
                """)
                slot = i if len(calls) != 3 else 0
                conn.executemany(
                    "insert into TASK values (?,?,?,?)",
                    [(slot, 1, 1000, 2000), (slot, 2, 2000, 11000)],
                )
                if len(calls) == 4:
                    conn.execute("delete from TASK where globalTaskId=2")
                conn.commit()
        if len(calls) == 1:
            return {"status": "timeout", "cleanup_verified": False}
        receipt = dict(
            candidate_sha256=matrix.digest(retained),
            scenarios=["8step", "50step"],
            reference_sha256=matrix.digest(reference),
        )
        (folder / "diagnostic.json").write_text(json.dumps(receipt))
        if len(calls) == 2:
            (folder / "result.json").write_text("{}")
        result = dict(status="completed", cleanup_verified=True, returncode=0)
        save(trial_dir / "execution.json", result)
        return result

    monkeypatch.setattr(external, "execute_trial", replay)
    monkeypatch.setenv("H3_PROFILE_TIMEOUT_SECONDS", "42")

    def run():
        return benchmark_profile.profile_retained(
            matrix.TASK,
            f"--reference {tmp_path}",
            retained,
            len(calls) + 1,
            output,
            time.monotonic() + 300,
        )

    with pytest.raises(RuntimeError, match="did not settle"):
        run()
    assert len(calls) == 1 and not output.exists()
    with pytest.raises(RuntimeError, match="Unbound"):
        run()
    assert len(calls) == 2 and not output.exists()
    for _ in range(2):
        with pytest.raises(benchmark_profile.KernelTimingError):
            run()
        assert not output.exists()
    summary = run()
    assert summary["kernels"][0]["total_us"] == 40 and len(calls) == 5
    assert {rank: data["tasks"] for rank, data in summary["ranks"].items()} == dict.fromkeys(
        "0123", 2
    )

    expected = (
        tmp_path / "one",
        {"reference_sha256": matrix.digest(reference)},
        5,
        matrix.digest(retained),
        summary["evidence_id"],
    )
    evidence = json.dumps({"profile": summary})
    assert matrix.profile_id(*expected, evidence) == summary["evidence_id"]
    # An export from the other arm can have the same retained baseline and profile ID.
    mismatch = json.dumps({"profile": {**summary, "kernels": []}})
    assert matrix.profile_id(*expected, mismatch) is None
    (db,) = (tmp_path / "one/workspace/profile-5/traces/PROF_0").glob("*.db")
    db.write_bytes(b"lost rank")
    assert matrix.profile_id(*expected, evidence) is None and len(calls) == 5


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def prepare_reference(root, spec):
    ref = root / "reference"
    videos = {k: f"{k}.mp4" for k in ("8step", "50step")}
    save(
        ref / "reference.json",
        dict(
            build={"commit": spec["revision"]},
            e2e={"8step": 100.0, "50step": 200.0},
            reference_videos=videos,
        ),
    )
    for name in videos.values():
        (ref / name).write_bytes(b"reference")
    save(
        root / "prepare/execution.json",
        dict(
            status="completed",
            cleanup_verified=True,
            returncode=0,
            elapsed_seconds=2,
            argv=[matrix.TASK, "--repo", "engine", "--model", "assets", "--output-dir", str(ref)],
        ),
    )
    receipt = root / "prepare/execution.json"
    save(receipt.with_name("settled.json"), {"execution": matrix.digest(receipt)})


def frozen(root, rounds=1):
    spec = matrix.plan(arguments(rounds=rounds, target_speedup=5.0))
    save(root / "plan.json", spec)
    prepare_reference(root, spec)
    spec = matrix.bind(root, spec)
    save(root / "bound.json", spec)
    return spec


def arm_session(root, spec, arm, outcome="improved", *, omit=None):
    # Real session commits and selection; only the trial is synthetic.
    directory = root / arm["id"]
    session = directory / "workspace/session"
    resources = Path(str(matrix.registry.task_resources(matrix.TASK)))
    shutil.copytree(
        resources, session / "frozen", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    _state.initialize(
        session,
        dict(
            schema_version=2,
            task=matrix.TASK,
            task_source="benchmark",
            condition=arm["mode"],
            knowledge_allowed=arm["mode"] == "rsi",
            round_mode="up_to",
            round_limit=spec["rounds"],
            max_seconds=spec["arm_minutes"] * 60,
            final_reserve_seconds=4800,
            evaluation_timeout_seconds=4800,
            selection=dict(metric="speedup", direction="maximize", initial_score=1.0),
            baseline_path="frozen/baseline.py",
            candidate_kind="file",
            candidate_name="candidate.py",
            working_candidate="candidate.py",
            frozen_files=spec["task_files"],
            report_metadata={"benchmark_metrics": POLICY},
            evaluation_settings=dict(
                **spec["source"],
                tier="strict",
                target_speedup=5.0,
                reference_files=spec["reference_files"],
            ),
        ),
    )
    candidate = session / "candidate.py"
    candidate.write_text("raise AssertionError('never execute candidates')")
    _state.record_diagnosis(session, "Synthetic diagnosis", root / "reference/reference.json")
    baseline = outcome == "baseline_retained"

    def execute(root, directory, plan, deadline):
        final = directory.parent.name == "final"
        rejected = (baseline and not final) or (final and outcome == "final_rejected")
        source = directory / "candidate.py"
        output = directory / "measurement"
        execution = dict(
            status="failed" if rejected else "completed",
            returncode=2 if rejected else 0,
            cwd=str(root),
            elapsed_seconds=1,
            argv=[
                "--candidate",
                str(source),
                "--output-dir",
                str(output),
                "--tier",
                "strict",
                "--target-speedup",
                "5.0",
                "--repo",
                "engine",
                "--model",
                "assets",
                "--reference",
                spec["source"]["reference"],
            ],
        )
        save(directory / "execution/execution.json", execution)
        shutil.copytree(session / "frozen", output / "snapshot")
        shutil.copyfile(source, output / "snapshot/candidate.py")
        save(output / "identity.json", matrix.reference_files(output / "snapshot"))
        (output / "engine.patch").write_bytes(b"" if final and baseline else b"patch")
        scenarios = {}
        flat = baseline or (final and outcome == "no_improvement")
        for k, b in spec["medians_s"].items():
            median = b if flat or k == "8step" else 8.0
            scenarios[k] = dict(baseline_s=b, median_s=median, samples_s=[median] * 3)
            save(output / f"raw/{k}_measure.json", dict(scenario=k))
            for tag in ("warmup1", "run1", "run2", "run3"):
                save(output / f"mp4/measure_{k}_{tag}.mp4", k)
            for repeat in ((1,) if rejected else (1, 2)):
                save(output / f"mp4/quality{repeat}_{k}_run1.mp4", k)
                save(output / f"raw/{k}_quality{repeat}.json", dict(scenario=k))
        if final and omit:
            (output / omit).unlink()
        quality = dict(
            tier="strict",
            passed=not rejected,
            scenarios={k: {"passed": not rejected} for k in scenarios},
        )
        save(output / "quality.json", quality)
        score = None if rejected else 1.0 if flat else 5.0
        met = score == 5.0
        save(
            output / "result.json",
            dict(
                status="candidate_failure" if rejected else "completed",
                verdict="PASS" if met else "FAIL",
                reason="quality_rejected_8step"
                if rejected
                else "target_reached"
                if met
                else "target_not_reached",
                eligible=met,
                target_speedup=5.0,
                target_met=met,
                score=score,
                speedup=score,
                scenarios=scenarios,
                media_sha256=matrix.reference_files(output / "mp4"),
                revision=spec["revision"],
                quality=quality,
                quality_passed=not rejected,
                patch_sha256=matrix.digest(output / "engine.patch"),
                candidate_sha256=matrix.digest(source),
                reference_sha256=spec["reference_sha256"],
            ),
        )
        return execution

    def assess(root, directory, plan, execution):
        files = matrix.reference_files(directory / "measurement")
        return {
            **matrix.load(directory / "measurement/result.json"),
            "evidence_files": {"measurement/" + k: v for k, v in files.items()},
        }

    reason = "round_budget_exhausted" if spec["rounds"] == 1 else "no_engine_changes"
    for final in (False, True):
        _state.evaluate_round(
            session,
            candidate=candidate,
            hypothesis="synthetic",
            usage=None,
            execute=execute,
            assess=assess,
            final=final,
            reason=reason,
        )
    state = matrix.load(session / "state.json")
    final = state["final"]["assessment"]
    save(
        directory / "artifacts/h3_optimization-metrics.json",
        dict(
            **arm,
            task=matrix.TASK,
            status=outcome,
            session_state=state["state"],
            requested_effort="high",
            tier="strict",
            baseline_revision=spec["revision"],
            reference_sha256=spec["reference_sha256"],
            rounds=1,
            stop_reason=reason,
            timing={"total_seconds": 10.0},
            codex_usage={"coverage": "unknown"},
            attempts=[packaged_attempt(state["rounds"][0], 1, None)],
            final={**packaged_metrics(final), "reason": final["reason"]},
        ),
    )
    receipt = root / (arm["id"] + "-execution/execution.json")
    save(
        receipt,
        dict(
            status="completed",
            cleanup_verified=True,
            returncode=0,
            result_path=str(receipt.with_name("result.json")),
        ),
    )
    metrics = matrix.load(directory / "artifacts/h3_optimization-metrics.json")
    save(
        receipt.with_name("settled.json"),
        {"execution": matrix.digest(receipt), "accounting": matrix.accounting(metrics, None)},
    )
    return session


def test_recollect_uses_native_observations_never_cached_delivery(tmp_path, monkeypatch):
    spec = frozen(tmp_path)
    assert not matrix.reread(tmp_path)
    direct, managed = [arm_session(tmp_path, spec, a) for a in spec["arms"]]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("offline only"))
    monkeypatch.setattr(matrix.sys, "argv", ["h3_matrix", "--report-only", str(tmp_path)])
    matrix.main()
    summary = matrix.load(tmp_path / "matrix.json")
    assert summary["pairs"]["strong"]["final_ratio_rsi_over_direct"] == 1
    assert summary["pairs"]["strong"]["wall_delta_s"] == 0
    assert all(
        r["profile_coverage"] == "unknown" and r["final"]["score"] == 5 for r in summary["arms"]
    )
    md = tmp_path / "matrix.md"
    original = md.read_bytes()
    assert matrix.reread(tmp_path) and md.read_bytes() == original
    # Controller timings and turn usage are not part of the native final assessment.
    metrics = tmp_path / "strong-direct/artifacts/h3_optimization-metrics.json"
    previous = metrics.read_bytes()
    modified = matrix.load(metrics)
    modified["timing"]["total_seconds"] *= 2
    modified["codex_usage"]["observed_tokens"] = 1000
    save(metrics, modified)
    assert matrix.reread(tmp_path)
    changed = matrix.load(tmp_path / "matrix.json")
    assert changed["arms"][0]["final"] == summary["arms"][0]["final"]
    assert changed["arms"][0]["usage"] == {"coverage": "unknown"}
    assert changed["arms"][0]["timing"] == {}
    assert changed["pairs"]["strong"]["wall_delta_s"] is None
    metrics.write_bytes(previous)
    assert matrix.reread(tmp_path) and md.read_bytes() == original
    state = matrix.load(direct / "state.json")
    for record in (state["rounds"][0], state["final"]):
        for name in (
            "observation.json",
            "candidate.py",
            "execution/execution.json",
            "measurement/result.json",
            "measurement/mp4/measure_8step_run1.mp4",
            "measurement/raw/50step_measure.json",
        ):
            path = direct / record["path"] / name
            contents = path.read_bytes()
            path.write_bytes(b"tampered")
            assert not matrix.reread(tmp_path), name
            invalid = matrix.load(tmp_path / "matrix.json")
            assert invalid["pairs"] == {} and invalid["arms"][0]["final"] is None
            path.write_bytes(contents)
    for path in (
        direct / "frozen/optimization.py",
        tmp_path / "reference/8step.mp4",
        tmp_path / "prepare/settled.json",
        tmp_path / "strong-direct-execution/settled.json",
    ):
        contents = path.read_bytes()
        path.write_bytes(b"raise AssertionError('never execute frozen code')")
        assert not matrix.reread(tmp_path)
        path.write_bytes(contents)
    for pending in ({"kind": "round"}, None):
        save(
            direct / "state.json", dict(state, pending=pending, cleanup_unconfirmed=pending is None)
        )
        assert not matrix.reread(tmp_path)
    save(direct / "state.json", state)
    plan = matrix.load(managed / "plan.json")
    for change in (
        dict(condition="direct"),
        dict(knowledge_allowed=False),
        dict(round_limit=2),
        dict(task_source="project"),
        dict(max_seconds=123),
        dict(evaluation_settings=dict(plan["evaluation_settings"], tier="parity")),
    ):
        edited = {**plan, **change}
        save(managed / "plan.json", edited)
        for name in ("state.json", "campaign.json"):
            save(
                managed / name, dict(matrix.load(managed / name), plan_digest=object_digest(edited))
            )
        assert not matrix.reread(tmp_path), change
    assert matrix.load(tmp_path / "matrix.json")["arms"][1]["status"] == "incomplete"

    # Neither malformed input nor stale exported data may leave a previous win visible.
    for filename in ("plan.json", "bound.json"):
        save(tmp_path / filename, {})
    save(tmp_path / "matrix.json", summary)
    assert not matrix.reread(tmp_path)
    invalid = matrix.load(tmp_path / "matrix.json")
    assert not invalid["all_complete"] and not invalid["pairs"] and not invalid["arms"]


@pytest.mark.parametrize("missing", ["mp4/measure_8step_warmup1.mp4", "raw/50step_quality2.json"])
def test_successful_final_cannot_omit_required_evidence(tmp_path, missing):
    spec = frozen(tmp_path)
    for arm in spec["arms"]:
        arm_session(tmp_path, spec, arm, omit=missing if arm["mode"] == "direct" else None)
    assert not matrix.reread(tmp_path)
    assert not matrix.load(tmp_path / "matrix.json")["pairs"]


@pytest.mark.parametrize("case", ["intact", "tie", "lost_clip", "lost_reference"])
def test_live_report_rechecks_all_attempts(tmp_path, monkeypatch, case):
    import test_benchmark_optimization as driver

    root = tmp_path / "run"
    args = arguments(
        rounds=1, target_speedup=5.0, weak_model="small", output=root, deadline=time.time() + 200000
    )
    spec = matrix.plan(args)
    monkeypatch.setattr(matrix, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(matrix.shutil, "which", lambda name: name)
    monkeypatch.setattr(driver, "_check_sandbox", lambda *a: None)
    monkeypatch.setattr(driver, "h3_provider", lambda env: {})
    monkeypatch.setattr(driver, "h3_inputs", lambda *a: tmp_path / "assets")
    monkeypatch.setenv("H3_REPO", str(tmp_path / "engine"))
    (tmp_path / "engine").mkdir()
    attempts = []

    def trial(command, directory, seconds, env, **kwargs):
        if directory.name == "prepare":
            prepare_reference(root, spec)
            return
        arm = spec["arms"][len(attempts)]
        attempts.append(arm["id"])
        if case == "lost_reference" and len(attempts) == 3:
            assert matrix.load(root / "matrix.json")["pairs"]["strong"]
            (root / "reference/8step.mp4").unlink()
            raise RuntimeError("trial failed")
        outcome = "no_improvement" if case == "tie" and len(attempts) == 1 else "improved"
        arm_session(root, matrix.load(root / "bound.json"), arm, outcome)
        if case == "lost_clip" and len(attempts) == 2:
            final = root / "strong-direct/workspace/session/final"
            (clip,) = final.glob("*/measurement/mp4/measure_8step_run1.mp4")
            clip.unlink()

    monkeypatch.setattr(matrix, "run_trial", trial)
    success = case in ("intact", "tie")
    with nullcontext() if success else pytest.raises(RuntimeError):
        matrix.run(args, spec)
    live = matrix.load(root / "matrix.json")
    count = {"lost_clip": 2, "lost_reference": 3}.get(case, 4)
    assert attempts == [a["id"] for a in spec["arms"][:count]]
    assert live["all_complete"] is success
    if case == "tie":
        first = live["arms"][0]
        assert first["status"] == "no_improvement" and first["final"]["score"] == 1.0
        assert first["accepted_steps"] == 1 and set(live["pairs"]) == {"weak"}
    elif success:
        assert set(live["pairs"]) == {"strong", "weak"}
    else:
        assert not live["pairs"] and live["arms"][0]["final"] is None
    assert matrix.reread(root) is success
    offline = matrix.load(root / "matrix.json")
    assert offline["pairs"] == live["pairs"] and offline["arms"][:count] == live["arms"][:count]


def test_settled_failures_are_not_gains_or_retries(tmp_path):
    spec = frozen(tmp_path)
    outcomes = ["final_rejected", "baseline_retained"]
    for arm, outcome in zip(spec["arms"], outcomes, strict=True):
        arm_session(tmp_path, spec, arm, outcome)
    assert matrix.reread(tmp_path)
    result = matrix.load(tmp_path / "matrix.json")
    assert not result["pairs"] and [r["status"] for r in result["arms"]] == outcomes
    with pytest.raises(FileExistsError):
        matrix.run(arguments(output=tmp_path), spec)


def test_short_session_shows_actual_rounds_and_stop(tmp_path):
    spec = frozen(tmp_path, rounds=2)
    arm_session(tmp_path, spec, spec["arms"][0])
    assert not matrix.reread(tmp_path)
    text = (tmp_path / "matrix.md").read_text()
    assert "1/2" in text and "no_engine_changes" in text
    assert not matrix.load(tmp_path / "matrix.json")["pairs"]


@pytest.mark.skipif(sys.platform != "linux", reason="Requires a Linux child subreaper")
def test_matrix_reaps_detached_service_after_timeout(tmp_path):
    # Run in a private subprocess so the test runner never becomes a child subreaper.
    code = """
import os, subprocess, sys
from pathlib import Path
from h3_matrix import run_trial
root = Path(sys.argv[1])
command = (sys.executable, '-c', sys.argv[2], str(root / 'child'))
try:
    run_trial(command, root / 'trial', 2, dict(os.environ))
except RuntimeError:
    assert not (root / 'trial/settled.json').exists()
else:
    raise AssertionError('timeout was promoted')
try:
    os.kill(int((root / 'child').read_text()), 0)
except ProcessLookupError:
    pass
else:
    raise AssertionError('detached service survived')
"""
    worker = """
import subprocess, sys
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'],
                         start_new_session=True)
Path(sys.argv[1]).write_text(str(child.pid))
child.wait()
"""
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), worker], cwd=matrix.HERE, check=True, timeout=25
    )


def _delivery(root, name, *, search_ref):
    import hashlib

    from inferrsi.harness.records.knowledge_capture import prepare_capture, store_capture
    from inferrsi.knowledge.atomic.delivery import assemble_context_text

    context = {"ref": f"package:{name}", "revision": "v1"}
    resources = [{"path": "SKILL.md", "content": name,
                  "sha256": hashlib.sha256(name.encode()).hexdigest()}]
    assembled = [{**context, "omissions": [], "resources": resources}]
    document = prepare_capture(
        campaign_id=root.name, context_id=name, request={"search_ref": search_ref},
        selection={}, retrieval={"entrypoint": "read", "schema_version": 1},
        items=[{**context, "title": name, "body": name}], omissions=[],
        contexts=assembled, context_omissions=[], context_budget=None,
        context_bytes_used=len(name), assembled_text=assemble_context_text(assembled),
    )
    path, digest = store_capture(root, document)
    return {"path": path.relative_to(root).as_posix(), "sha256": digest,
            "kind": "delivered_context", "search_ref": search_ref}


def test_knowledge_verifies_a_prior_round_citation_and_counts_new_reads(tmp_path):
    root = tmp_path / "session"
    root.mkdir()
    first = {**_delivery(root, "one", search_ref="knowledge/find-one.json"), "round": 1}
    second = {**_delivery(root, "two", search_ref="knowledge/find-two.json"), "round": 2}
    snapshot = SimpleNamespace(root=root, path=lambda name: root / name)
    record = {"contexts": [first, second], "knowledge_selection": "selected",
              "knowledge_refs": [first["path"] + "#package:one"]}
    reads, cited = matrix.knowledge(snapshot, record, 2)
    assert reads == {"local": 1, "external": 0}
    assert cited == {"selected": 1, "references": 1, "state": "selected"}

    # A pre-fix record keeps its references for provenance without a selected count.
    record.pop("knowledge_selection")
    assert matrix.knowledge(snapshot, record, 2)[1] == {
        "selected": None, "references": 1, "state": "unknown"}
    record["knowledge_selection"], record["knowledge_refs"] = "abstained", []
    assert matrix.knowledge(snapshot, record, 2)[1] == {
        "selected": 0, "references": 0, "state": "abstained"}


def test_knowledge_bounds_citations_to_the_submitted_round(tmp_path):
    root = tmp_path / "session"
    root.mkdir()
    first = {**_delivery(root, "one", search_ref="knowledge/find-one.json"), "round": 1}
    second = {**_delivery(root, "two", search_ref="knowledge/find-two.json"), "round": 2}
    legacy = {**_delivery(root, "old", search_ref="knowledge/find-old.json")}
    snapshot = SimpleNamespace(root=root, path=lambda name: root / name)
    record = {"contexts": [first, second, legacy], "knowledge_selection": "selected",
              "knowledge_refs": [second["path"] + "#package:two"]}
    with pytest.raises(ValueError):
        matrix.knowledge(snapshot, record, 1)
    record["knowledge_refs"] = [legacy["path"] + "#package:old"]
    with pytest.raises(ValueError):
        matrix.knowledge(snapshot, record, 2)
    record["knowledge_refs"] = [first["path"] + "#package:one"]
    assert matrix.knowledge(snapshot, record, 2)[1] == {
        "selected": 1, "references": 1, "state": "selected"}


def test_knowledge_rejects_an_unverified_external_citation(tmp_path):
    root = tmp_path / "session"
    root.mkdir()
    missing = "knowledge/external_read-" + "0" * 32 + ".json"
    external = {"path": missing, "sha256": "0" * 64, "kind": "external_read", "round": 1}
    snapshot = SimpleNamespace(root=root, path=lambda name: root / name)
    record = {"contexts": [external], "knowledge_selection": "selected",
              "knowledge_refs": [missing]}
    with pytest.raises(ValueError, match="Unverified external citation"):
        matrix.knowledge(snapshot, record, 1)


def test_knowledge_counts_only_verified_external_reads(tmp_path, task, capsys, monkeypatch):
    from tests.apps.test_session_external_continuation import _start

    work = tmp_path / "workspace"
    work.mkdir()
    root, _, _, _ = _start("benchmark", (work, None, None, None), task,
                           tmp_path, capsys, monkeypatch)
    assert main(["find", "device memory", "--session", str(root)]) == 0
    hit, = json.loads(capsys.readouterr().out)["external"]["items"]
    assert main(hit["read_args"]) == 0
    capsys.readouterr()
    contexts = json.loads((root / "state.json").read_bytes())["contexts"]
    assert {"external_search", "external_read"} <= {ref["kind"] for ref in contexts}
    rounds = {ref["round"] for ref in contexts}
    assert len(rounds) == 1
    number = rounds.pop()
    snapshot = SimpleNamespace(root=root, path=lambda name: root / name)
    record = {"contexts": contexts, "knowledge_refs": [], "knowledge_selection": "abstained"}
    assert matrix.knowledge(snapshot, record, number)[0] == {"local": 0, "external": 1}
    record["contexts"] = [ref for ref in contexts if ref["kind"] != "external_search"]
    assert matrix.knowledge(snapshot, record, number)[0] == {"local": 0, "external": 0}
