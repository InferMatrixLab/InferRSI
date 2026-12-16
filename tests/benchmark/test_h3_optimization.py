"""Exercise H3 round/final binding on CPU without importing torch or model code."""

import hashlib
import inspect
import json
import shlex
import shutil
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.benchmark import registry
from tests.benchmark.engineering_task_support import load_task_module
from tests.fixtures.diagnosis import diagnosis_args

TASK = "minimax-h3-dit-cuda"
protocol = load_task_module(TASK, "optimization")


def _fixture_runner(argv=None):
    """A CPU stand-in for the GPU worker, copied into a disposable package for this test."""
    import hashlib
    import json
    import sys
    from pathlib import Path

    argv = argv or sys.argv[1:]

    def value(key):
        return argv[argv.index(key) + 1]

    final = "--final" in argv
    seed = int(value("--seed")) if final else 1101
    mode = value("--mode")
    candidate = Path(value("--candidate")).read_bytes()
    out = Path(value("--out"))
    out.mkdir()
    (out / "candidate.py").write_bytes(candidate)
    digest = hashlib.sha256(candidate).hexdigest()
    request = {"candidate_sha256": digest, "mode": mode, "seed": seed, "final": final}
    rejected = b"# reject" in candidate
    reason = "static_rejection" if rejected else None
    events = [{"event": "snapshot", "at": 1.0, **request}]
    if not rejected:
        events.extend([{"event": "static_pass", "at": 1.1},
                       {"event": "cold_start" if mode == "cold" else "queued", "at": 1.2}])
    if mode == "resident" and not rejected:
        events[-1].update(sha256=digest, job="1-" + "a" * 32, epoch="b" * 32, binding="c" * 64)
        if "--fresh" in argv:
            events[-1]["fresh"] = True
        witnesses = [dict(rank=i, hit=True, scope="dispatch", sha256=digest,
                          generation=1, calls=1) for i in (0, 1)]
        fp32 = dict(finite=True, rel_l2=0.1, cosine=0.99, abs_p50=0.1,
                    abs_p95=0.2, abs_p99=0.3, abs_max=0.4)
        events.append(dict(event="block_gate", at=1.3, witnesses=witnesses,
                           fp32=[fp32, fp32], rel_l2=0.0, cosine=1.0))
        events.extend(dict(event="sweep_size", at=1.4, size=n, pairs=2)
                      for n in (1024, 4096, 8192, 16384))
        events.append(dict(event="rollback", at=1.5, ranks=[True, True]))
        events.append(dict(event="resident_job", at=1.6, elapsed_s=0.4))
    events.append({"event": "rejected" if rejected else "completed", "at": 2.0,
                   "reason": reason, "elapsed_s": 1.0, **request})
    (out / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if rejected:
        failure = {"candidate_sha256": digest, "reason": reason}
        (out / "rejection.json").write_text(json.dumps(failure))
        return 2
    samples = [
        {"n": n, "trial": i, "seed": seed + n + i, "order": "BA" if i % 2 else "AB",
         "baseline_ms": 10.0, "candidate_ms": 5.0, "rel_l2": 0.0, "cosine": 1.0}
        for n in (1024, 4096, 8192, 16384) for i in range(6 if final else 2)
    ]
    report = {"task": "minimax-h3-dit-v1", "upstream": "24741961ebdbdd0e87daf54737ceedb3d74dc1d1",
              "tp": 2, "layers": 50, "gpu": "NVIDIA B300", "backend": "CuDNNAttentionImpl",
              "torch": "2.11.0+cu130", "cuda": "13.0", "candidate_sha256": digest,
              "rows": samples, "score": 2.0, "baseline_ms": [10.0] * 4, "latency_ms": [5.0] * 4}
    (out / "report.json").write_text(json.dumps(report))
    return 0


def _settings(root):
    return ["--model", str(root / "weight path"), "--omni", str(root / "checkout"),
            "--gpus", "0,1"]


def test_h3_session_retains_best_and_forces_cold_final(tmp_path, monkeypatch, capsys):
    library = tmp_path / "library"
    task = library / TASK
    shutil.copytree(registry.task_resources(TASK), task)
    worker = inspect.getsource(_fixture_runner) + "\nmain = _fixture_runner\n"
    (task / "runner.py").write_text(worker)
    monkeypatch.setattr(registry, "task_resources", lambda _: task)
    session = tmp_path / "session"
    seed = tmp_path / "seed"
    settings = [*_settings(tmp_path), "--mode", "resident", "--queue", str(tmp_path / "queue"),
                "--final-seed-file", str(seed)]
    assert main(["session", "start", "benchmark", TASK, "--session", str(session),
                 "--rounds", "2", "--max-minutes", "5", "--evaluation-timeout-seconds", "30",
                 "--condition", "cpu-fixture", "--evaluation-args", shlex.join(settings)]) == 0
    capsys.readouterr()
    assert main(diagnosis_args(session, "session")) == 0
    capsys.readouterr()
    candidate = session / "work/candidate.py"
    baseline = (task / "baseline.py").read_bytes()
    assert candidate.read_bytes() == baseline
    for change, status in [(b"# selected", "completed"), (b"# reject", "candidate_failure")]:
        candidate.write_bytes(baseline + change)
        assert main(["session", "round", "--session", str(session), "--candidate", str(candidate),
                     "--hypothesis", "Exercise frozen task evidence"]) == 0
        result = json.loads(capsys.readouterr().out)
        observation = result["latest_observation"]
        assert observation["assessment"]["status"] == status
        assert "--queue" in observation["execution"]["argv"]
    seed.write_text("234567\n")
    assert main(["session", "final", "--session", str(session)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "completed"
    directory, = (session / "final").glob("attempt-*")
    assert (directory / "candidate.py").read_bytes() == baseline + b"# selected"
    command = json.loads((directory / "execution/execution.json").read_bytes())["argv"]
    assert "--queue" not in command
    assert command[-5:] == ["--mode", "cold", "--final", "--seed", "234567"]
    summary = json.loads((session / "summary.json").read_bytes())
    assert summary["optimization_speedup"] == 2.0
    assert summary["final_assessment"]["evidence_files"]["measurement/report.json"]


@pytest.fixture
def trial(tmp_path):
    directory = tmp_path / "rounds/round-01/attempt"
    directory.mkdir(parents=True)
    candidate = directory / "candidate.py"
    candidate.write_text("# accepted\n")
    settings = protocol.validate_arguments(_settings(tmp_path))
    argv = protocol.arguments(candidate, directory / "measurement", settings)
    assert _fixture_runner(argv) == 0
    return directory, settings, {"status": "completed", "returncode": 0, "argv": argv}


@pytest.mark.parametrize("change", [
    lambda doc: doc.update(score=1.0),
    lambda doc: doc.update(layers=2),
    lambda doc: doc.update(candidate_sha256="invalid"),
    lambda doc: doc["rows"].pop(),
    lambda doc: doc["rows"][0].update(order="BA"),
    lambda doc: doc["rows"][1].update(trial=0),
    lambda doc: doc["rows"][0].update(seed=123456),
    lambda doc: doc["rows"][0].update(candidate_ms=float("nan")),
    lambda doc: doc["rows"][0].update(rel_l2=0.03),
    lambda doc: doc["rows"][0].update(cosine=True),
    lambda doc: doc["baseline_ms"].__setitem__(0, 11),
])
def test_corrupt_reports_never_score(trial, change):
    path = trial[0] / "measurement/report.json"
    data = json.loads(path.read_bytes())
    change(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        protocol.assess(*trial)


def test_tampered_snapshot_trace_and_launch(trial):
    directory, settings, execution = trial
    original = protocol.assess(*trial)
    assert original["score"] == 2.0
    assert original["evidence_files"]["measurement/candidate.py"] == hashlib.sha256(
        (directory / "candidate.py").read_bytes()).hexdigest()
    timed_out = dict(execution, status="timeout", returncode=None)
    assert protocol.assess(directory, settings, timed_out)["verdict"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="Launch"):
        protocol.assess(directory, settings, dict(execution, argv=["--final"]))
    for name in ("candidate.py", "trace.jsonl"):
        path = directory / "measurement" / name
        data = path.read_bytes()
        path.write_bytes(b"")
        with pytest.raises(ValueError):
            protocol.assess(*trial)
        path.write_bytes(data)


def test_session_seed_visibility_and_queue_policy(tmp_path):
    seed = tmp_path / "seed"
    cli = [*_settings(tmp_path), "--final-seed-file", str(seed)]
    settings = protocol.validate_arguments(cli)
    candidate = tmp_path / "session/rounds/round-01/attempt/candidate.py"
    seed.write_text("140000")
    with pytest.raises(ValueError, match="already available"):
        protocol.validate_arguments(cli)
    with pytest.raises(ValueError, match="exposed"):
        protocol.arguments(candidate, candidate.parent / "measurement", settings)
    for extra in (["--mode", "resident"], ["--queue", str(tmp_path)], ["--gpus", "1,1"]):
        with pytest.raises(ValueError):
            protocol.validate_arguments([*_settings(tmp_path), *extra])


def test_protocol_bundle_and_original_starter_digest():
    source = registry.task_resources(TASK)
    assert all(source.joinpath(name).is_file() for name in protocol.TASK_FILES)
    runner = load_task_module(TASK, "runner")
    assert hashlib.sha256(source.joinpath("baseline.py").read_bytes()).hexdigest() == (
        runner.FROZEN["starter/runtime/blocks.py"]
    )


def test_final_never_reuses_public_seed_queue_or_reporting_scope(tmp_path):
    argv = _settings(tmp_path)
    settings = protocol.validate_arguments([*argv, "--mode", "resident", "--fresh",
                                            "--queue", str(tmp_path / "queue")])
    directory = tmp_path / "session/final/attempt"
    directory.mkdir(parents=True)
    candidate = directory / "candidate.py"
    candidate.write_text("# accepted\n")
    output = directory / "measurement"
    command = protocol.arguments(candidate, output, settings)
    assert command[-5:-1] == ["--mode", "cold", "--final", "--seed"]
    assert "--queue" not in command and "--fresh" not in command and int(command[-1]) >= 100000
    execution = {"status": "completed", "returncode": 0, "argv": command}
    assert _fixture_runner(command) == 0
    assert protocol.assess(directory, settings, execution)["score"] == 2.0
    with pytest.raises(ValueError, match="final seed"):
        protocol.assess(directory, settings, dict(execution, argv=[*command[:-1], "1101"]))
    with pytest.raises(ValueError, match="Trace"):
        protocol.assess(directory, settings, dict(execution, argv=[*command[:-1], "1234567890"]))
    with pytest.raises(ValueError, match="outside"):
        invalid = dict(settings, final_seed_file=str(directory / "seed"))
        protocol.arguments(candidate, output, invalid)


def test_duplicate_fields_cannot_override_rejection(trial):
    report = trial[0] / "measurement/report.json"
    original = report.read_bytes()
    report.write_bytes(b'{"score": null,' + original[1:])
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        protocol.assess(*trial)


def test_session_stage_checks_accept_all_recorded_trials():
    results = Path(__file__).resolve().parents[2] / "evidence/h3-dit-iteration-b300/results"
    rows = (results / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 40
    for row in map(json.loads, rows):
        mode = "cold" if row["label"] == "final" else row["mode"]
        protocol._check_stages(row["events"], mode, row["candidate_sha256"], row["reason"])


@pytest.fixture
def resident_trial(tmp_path):
    path = tmp_path / "rounds/round-01/attempt"
    path.mkdir(parents=True)
    src = path / "candidate.py"
    src.write_bytes(b"# original\n")
    settings = protocol.validate_arguments([
        *_settings(tmp_path), "--mode", "resident", "--queue", str(tmp_path / "queue")
    ])
    output = path / "measurement"
    argv = protocol.arguments(src, output, settings)
    assert _fixture_runner(argv) == 0
    execution = {"status": "completed", "returncode": 0, "argv": argv}
    return path, settings, execution


def test_completed_resident_session_requires_dispatch_or_reuse(resident_trial):
    path, settings, execution = resident_trial
    output = path / "measurement"
    trace = output / "trace.jsonl"
    events = list(map(json.loads, trace.read_bytes().splitlines()))

    def check(items):
        trace.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
        return protocol.assess(path, settings, execution)["score"]

    assert check(events) == 2.0
    reused = dict(event="result_reused", at=1.3, origin="0-" + "c" * 32)
    with pytest.raises(ValueError, match="Missing or linked evidence"):
        check(events[:3] + [reused] + events[-2:])
    for broken in (
        events[:3] + events[-1:],
        events[:3] + events[-2:],
        events[:3] + [dict(reused, origin=events[2]["job"])] + events[-2:],
        events[:3] + [reused] + events[3:],
        events[:3] + [dict(events[3], witnesses=[])] + events[4:],
        events[:3] + [dict(events[3], cosine=0.2)] + events[4:],
        events[:4] + events[5:],
        events[:-3] + events[-2:],
        events[:-3] + [dict(events[-3], ranks=[True, False])] + events[-2:],
    ):
        with pytest.raises(ValueError):
            check(broken)
    events[3]["witnesses"][1]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="dispatch witness"):
        check(events)


@pytest.fixture
def reused_trial(resident_trial):
    output = resident_trial[0] / "measurement"
    trace = output / "trace.jsonl"
    events = list(map(json.loads, trace.read_bytes().splitlines()))
    origin = "0-" + "c" * 32
    request = {key: events[2][key] for key in ("sha256", "epoch", "binding")}
    measured = events[3:-2]
    for event in measured:
        event.pop("at")
    proof = dict(request=dict(request, job=origin), events=measured,
                 report=json.loads((output / "report.json").read_bytes()))
    (output / "reuse-origin.json").write_text(json.dumps(proof))
    receipt = dict(event="result_reused", at=1.3, origin=origin)
    trace.write_text("".join(json.dumps(e) + "\n" for e in [*events[:3], receipt, *events[-2:]]))
    return resident_trial


def test_origin_proof_is_retained_and_graded(reused_trial):
    result = protocol.assess(*reused_trial)
    origin = reused_trial[0] / "measurement/reuse-origin.json"
    assert result["score"] == 2.0
    assert result["evidence_files"]["measurement/reuse-origin.json"] == hashlib.sha256(
        origin.read_bytes()).hexdigest()
    proof = json.loads(origin.read_bytes())
    proof["report"]["score"] = 10.0
    (origin.parent / "report.json").write_text(json.dumps(proof["report"]))
    origin.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="Score mismatch"):
        protocol.assess(*reused_trial)


@pytest.mark.parametrize("change", [
    lambda p: p["request"].update(job="0-" + "f" * 32),
    lambda p: p["request"].update(sha256="a" * 64),
    lambda p: p["request"].update(epoch="a" * 32),
    lambda p: p["request"].update(binding="a" * 64),
    lambda p: p["request"].update(fresh=True),
    lambda p: p.update(events=[dict(event="result_reused", origin="0-" + "d" * 32)]),
    lambda p: p["events"][0]["witnesses"][0].update(hit=False),
    lambda p: p["events"][0]["fp32"].pop(),
    lambda p: p["events"][0]["fp32"][0].update(abs_p99=42),
    lambda p: p["events"][1].update(pairs=1),
    lambda p: p["events"][-1].update(ranks=[True, False]),
    lambda p: p["events"].pop(),
    lambda p: p["report"]["rows"][0].update(candidate_ms=5),  # 5.0 and 5 compare equal.
    lambda p: p["report"]["rows"][0].update(cosine=True),
    lambda p: p["report"].update(score=3.0),
])
def test_invalid_reuse_proof_never_scores(reused_trial, change):
    origin = reused_trial[0] / "measurement/reuse-origin.json"
    proof = json.loads(origin.read_bytes())
    change(proof)
    origin.write_text(json.dumps(proof))
    with pytest.raises(ValueError):
        protocol.assess(*reused_trial)


def test_unexpected_origin_on_freshly_measured_job(resident_trial):
    (resident_trial[0] / "measurement/reuse-origin.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected reuse origin"):
        protocol.assess(*resident_trial)


def test_fresh_requires_residency_and_bypasses_hits(tmp_path, reused_trial):
    with pytest.raises(ValueError, match="only in resident"):
        protocol.validate_arguments([*_settings(tmp_path), "--fresh"])
    path, settings, execution = reused_trial
    fresh = protocol.validate_arguments([
        *_settings(tmp_path), "--mode", "resident", "--queue", settings["queue"], "--fresh",
    ])
    output = path / "measurement"
    command = protocol.arguments(path / "candidate.py", output, fresh)
    assert "--fresh" in command
    with pytest.raises(ValueError, match="Fresh assessment"):
        protocol.assess(path, fresh, dict(execution, argv=command))
    trace = output / "trace.jsonl"
    events = list(map(json.loads, trace.read_bytes().splitlines()))
    events[2]["fresh"] = True
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="Invalid reuse receipt"):
        protocol.assess(*reused_trial)

    # A real dispatch with the same candidate is still eligible when forced.
    repeated = tmp_path / "rounds/round-02/attempt"
    repeated.mkdir(parents=True)
    candidate = repeated / "candidate.py"
    candidate.write_bytes((path / "candidate.py").read_bytes())
    command = protocol.arguments(candidate, repeated / "measurement", fresh)
    assert _fixture_runner(command) == 0
    result = protocol.assess(repeated, fresh, dict(execution, argv=command))
    assert result["score"] == 2.0
    assert "measurement/reuse-origin.json" not in result["evidence_files"]
