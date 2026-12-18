"""Direction policy through the session CLI: synthetic work in real child processes.

Policy parameters here configure the synthetic runs; they are not acceptance gates.
"""

import json
import math
import uuid

import pytest

from inferrsi.apps.cli import main
from inferrsi.benchmark import registry
from inferrsi.harness import evaluator, executor
from tests.fixtures.diagnosis import diagnosis_args

MECHANISMS = [{"id": "reuse", "skills": []}, {"id": "fusion", "skills": []},
              {"id": "rope", "skills": []}]
IDS = ["reuse", "fusion", "rope"]
FINAL = "independently_retest_selected_candidate_with_final"
NO_EXPOSURE = {"initialization": 0, "score_based": 0, "singleton": 0}


@pytest.fixture
def task(tmp_path, monkeypatch):
    library = tmp_path / "library"
    task = library / "test-work"
    task.mkdir(parents=True)
    (library / "index.json").write_text(
        json.dumps({"schema_version": 1, "packages": [task.name]}), encoding="utf-8")
    (task / "TASK.md").write_text("Synthetic protocol control\n", encoding="utf-8")
    (task / "baseline.py").write_text("FACTOR = 1\n", encoding="utf-8")
    (task / "optimization.py").write_text(
        "import json\n"
        "def validate_arguments(args):\n    assert not args\n    return {}\n"
        "def arguments(candidate, output, settings):\n"
        "    return [str(candidate), str(output)]\n"
        "def assess(directory, settings, execution):\n"
        "    return json.loads((directory / 'measurement/result.json').read_text())\n",
        encoding="utf-8",
    )
    # The score is the speedup over the baseline, so FACTOR 1.5 measures a 1.5x candidate.
    (task / "benchmark.py").write_text(
        "import json, runpy, sys\nfrom pathlib import Path\n"
        "value = runpy.run_path(sys.argv[1])['FACTOR']\n"
        "output = Path(sys.argv[2])\noutput.mkdir()\n"
        "with Path('calls.log').open('a') as stream:\n    stream.write(str(value) + '\\n')\n"
        "status = 'completed' if value > 0 else 'candidate_failure'\n"
        "result = {'status': status, 'verdict': 'PASS' if value > 0 else 'FAIL',\n"
        "          'score': value if value > 0 else None}\n"
        "(output / 'result.json').write_text(json.dumps(result))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(registry, "_library_root", lambda: library)
    return task


def _policy(directory, **changes):
    document = {"schema_version": 1, "id": "ucb", "mechanisms": MECHANISMS, "alpha": 0.3,
                "plateau": {"window": 2, "epsilon": 0.01}, "attempt_cap": 3}
    document.update(changes)
    path = directory / f"policy-{uuid.uuid4().hex[:8]}.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _start(task, root, policy=None, *, rounds=8):
    args = ["benchmarks", "session", "start", task.name, "--session", str(root),
            "--rounds", str(rounds), "--max-minutes", "10", "--evaluation-timeout-seconds", "15",
            "--condition", "synthetic-direction-policy", "--evaluation-args", ""]
    if policy is not None:
        args += ["--round-mode", "up_to", "--direction-policy", str(policy)]
    return args


def _round(root, factor, *, receipt=None, mechanism=None):
    (root / "work/candidate.py").write_text(f"FACTOR = {factor}\n", encoding="utf-8")
    args = ["benchmarks", "session", "round", "--session", str(root),
            "--candidate", str(root / "work/candidate.py"), "--hypothesis", f"Factor {factor}"]
    if receipt is not None:
        args += ["--direction-receipt", receipt, "--mechanism-id", mechanism]
    return args


def _exclude(root, mechanism, reason, receipt=None):
    args = ["benchmarks", "session", "exclude-mechanism", "--session", str(root),
            "--mechanism-id", mechanism, "--reason", reason]
    if receipt is not None:
        args += ["--direction-receipt", receipt]
    return args


def _run(args, capsys):
    assert main(args) == 0, args
    return json.loads(capsys.readouterr().out)


def _refused(args, capsys):
    # The CLI reports a refusal as a usage error: argparse exits with status 2.
    with pytest.raises(SystemExit) as stopped:
        main(args)
    assert stopped.value.code == 2
    output = capsys.readouterr()
    return output.out + output.err


def _status(root, capsys):
    return _run(["benchmarks", "session", "status", "--session", str(root)], capsys)


def _diagnose(root, capsys, bottleneck=None):
    args = diagnosis_args(root, "benchmarks", "session")
    if bottleneck is not None:
        args[args.index("--bottleneck") + 1] = bottleneck
    _run(args, capsys)


def _directed(root, factor, capsys, mechanism=None):
    """Submit one round against the outstanding decision and return the new status."""
    receipt = _status(root, capsys)["direction_policy"]["receipt"]
    return _run(_round(root, factor, receipt=receipt["id"],
                       mechanism=mechanism or receipt["mechanism_id"]), capsys)


def _armed(task, tmp_path, capsys, **changes):
    """Start a policy session and run three Agent-chosen rounds; the third one is the plateau."""
    root = tmp_path / "policy"
    _run(_start(task, root, _policy(tmp_path, **changes)), capsys)
    _diagnose(root, capsys)
    for factor in (1.5, 1.5, 1.5):
        _run(_round(root, factor), capsys)
    return root


def _records(root):
    return json.loads((root / "state.json").read_text(encoding="utf-8"))


def _arm(identifier, pulls=0, reward=None):
    return {"id": identifier, "skills": [], "pulls": pulls,
            "mean_reward": pytest.approx(reward / pulls) if pulls else None}


def test_start_validates_the_policy_against_the_budget_before_writing(task, tmp_path, capsys):
    policy = _policy(tmp_path)
    root = tmp_path / "session"
    assert "requires --round-mode up_to" in _refused(
        [*_start(task, root), "--direction-policy", str(policy)], capsys)
    assert "Declare at least 5 rounds" in _refused(_start(task, root, policy, rounds=4), capsys)
    assert "attempt_cap of at most 5" in _refused(
        _start(task, root, _policy(tmp_path, attempt_cap=6), rounds=5), capsys)
    broken = tmp_path / "broken.json"
    broken.write_text("[]", encoding="utf-8")
    assert "declares schema_version" in _refused(_start(task, root, broken), capsys)
    assert not root.exists()
    view = _run(_start(task, root, policy), capsys)
    frozen = json.loads((root / "plan.json").read_text(encoding="utf-8"))["direction_policy"]
    assert frozen["id"] == "ucb" and len(frozen["config_sha256"]) == 64
    assert "--direction-receipt" in view["instructions"] and view["round_mode"] == "up_to"
    assert view["direction_policy"] == {
        "policy": "ucb", "version": 1, "config_sha256": frozen["config_sha256"],
        "phase": "armed", "attempts": 0, "attempt_cap": 3, "epoch": 0, "epoch_resets": 0,
        "exposures": NO_EXPOSURE, "effective_exposures": 0,
        "arms": [_arm(item) for item in IDS], "plateau": None,
        "window": {"conclusive_rounds": 0, "window": 2, "incumbent_before_window": None,
                   "improvement": None, "epsilon": 0.01},
        "excluded": [], "stop": None, "receipt": None,
    }


def test_freezing_the_policy_changes_no_other_frozen_plan_field(task, tmp_path, capsys):
    """Generation and execution settings freeze identically with and without a policy."""
    plain, directed = tmp_path / "plain" / "run", tmp_path / "directed" / "run"
    _run([*_start(task, plain), "--round-mode", "up_to"], capsys)
    _run(_start(task, directed, _policy(tmp_path)), capsys)
    frozen = json.loads((directed / "plan.json").read_text(encoding="utf-8"))
    direction = frozen.pop("direction_policy")
    # The policy is the only addition: no generation, execution or selection setting moves,
    # so enabling it cannot shift a generation seed or request identity.
    assert frozen == json.loads((plain / "plan.json").read_text(encoding="utf-8"))
    assert direction["id"] == "ucb" and set(direction) == {
        "schema_version", "id", "mechanisms", "alpha", "plateau", "attempt_cap",
        "version", "config_sha256"}


def test_a_settled_selection_is_reproduced_from_the_retained_records(task, tmp_path, capsys):
    """UCB draws nothing: every reload rebuilds the decisions from the frozen policy and rounds."""
    root = _armed(task, tmp_path, capsys, attempt_cap=4)
    first = _status(root, capsys)["direction_policy"]["receipt"]
    assert _status(root, capsys)["direction_policy"]["receipt"] == first
    view = _directed(root, 1.6, capsys)
    # The binding of the settled selection is retained with its round and read back unchanged.
    retained = json.loads(
        (root / view["latest_observation"]["path"] / "observation.json").read_text(
            encoding="utf-8"))["direction_policy"]
    assert retained == view["latest_observation"]["direction_policy"] == {
        "receipt": first["id"], "epoch": 0, "kind": "initialization", "mechanism_id": "reuse",
        "available": IDS, "excluded": [], "conclusive": True,
        "reward": pytest.approx(1 - 1.5 / 1.6)}
    following = _status(root, capsys)["direction_policy"]
    assert following["receipt"]["id"] != first["id"]
    assert (following["receipt"]["kind"], following["receipt"]["mechanism_id"]) == (
        "initialization", "fusion")
    assert _status(root, capsys)["direction_policy"]["receipt"] == following["receipt"]
    assert following["exposures"] == {**NO_EXPOSURE, "initialization": 1}
    assert following["effective_exposures"] == 0


def test_rounds_cite_the_outstanding_decision_once_the_policy_is_active(task, tmp_path, capsys):
    other = _armed(task, tmp_path, capsys)
    foreign = _status(other, capsys)["direction_policy"]["receipt"]
    root = tmp_path / "session"
    # The primary session entry and the benchmarks entry share the same admission rules.
    start = _start(task, root, _policy(tmp_path))
    _run(["session", "start", "benchmark", *start[3:]], capsys)
    _diagnose(root, capsys)
    for factor in (1.5, 1.5):
        assert _run(_round(root, factor), capsys)["direction_policy"]["phase"] == "armed"
    # While the policy is armed, a declaration names a decision that does not exist.
    assert "not active for this round" in _refused(
        _round(root, 1.5, receipt=foreign["id"], mechanism="reuse"), capsys)
    start = _status(root, capsys)["best"]["sha256"]
    view = _run(_round(root, 1.51), capsys)
    policy = view["direction_policy"]
    assert policy["phase"] == "active" and policy["attempts"] == 0
    # A small improvement still triggers the plateau. Retain both candidate identities.
    assert start != view["best"]["sha256"]
    assert policy["plateau"] == {
        "round": 3, "window": 2, "improvement": pytest.approx(1 - 1.5 / 1.51), "epsilon": 0.01,
        "incumbent_before_window": 1.5, "best": 1.51, "denominator": 1.51,
        "incumbent_before_window_sha256": start, "best_sha256": view["best"]["sha256"]}
    assert policy["window"] == {
        "conclusive_rounds": 3, "window": 2, "incumbent_before_window": 1.5,
        "improvement": pytest.approx(1 - 1.5 / 1.51), "epsilon": 0.01}
    first = policy["receipt"]
    assert first["kind"] == "initialization"
    assert first["mechanism_id"] == foreign["mechanism_id"] == "reuse"
    assert first["round"] == foreign["round"] == view["completed_rounds"] + 1
    assert first["id"] != foreign["id"]
    assert "Declare the selected mechanism" in _refused(_round(root, 1.5), capsys)
    assert "Stale direction receipt" in _refused(
        _round(root, 1.5, receipt=foreign["id"], mechanism="reuse"), capsys)
    assert "Stale direction receipt" in _refused(
        _exclude(root, "reuse", "not applicable", foreign["id"]), capsys)
    assert "is not the direction of receipt" in _refused(
        _round(root, 1.5, receipt=first["id"], mechanism="fusion"), capsys)
    # Refusals consume nothing.
    policy = _status(root, capsys)["direction_policy"]
    assert policy["attempts"] == 0 and policy["receipt"] == first
    args = _round(root, 1.5, receipt=first["id"], mechanism="reuse")
    view = _run(args[1:], capsys)
    assert view["latest_observation"]["direction_policy"] == {
        "receipt": first["id"], "epoch": 0, "kind": "initialization", "mechanism_id": "reuse",
        "available": IDS, "excluded": [], "conclusive": True, "reward": 0.0}
    # A replayed receipt is stale: one decision admits one attempt.
    assert "Stale direction receipt" in _refused(
        _round(root, 1.5, receipt=first["id"], mechanism="reuse"), capsys)
    policy = _status(root, capsys)["direction_policy"]
    assert policy["attempts"] == 1 and policy["receipt"]["id"] != first["id"]


def test_attempt_cap_ends_the_search_before_the_round_budget(task, tmp_path, capsys):
    root = _armed(task, tmp_path, capsys)
    sequence = []
    for factor in (1.5, 1.5, 1.5):
        view = _directed(root, factor, capsys)
        sequence.append(view["latest_observation"]["direction_policy"]["mechanism_id"])
    assert sequence == IDS
    policy = view["direction_policy"]
    assert policy["phase"] == "exhausted" and policy["receipt"] is None
    assert (view["completed_rounds"], view["round_limit"], view["next_action"]) == (6, 8, FINAL)
    assert "Direction policy stopped: attempt_cap" in _refused(
        _round(root, 1.5, receipt=view["latest_observation"]["direction_policy"]["receipt"],
               mechanism="rope"), capsys)
    # An up_to final needs its explicit stop reason, exactly as any other early final does.
    assert "Record why search stopped" in _refused(
        ["benchmarks", "session", "final", "--session", str(root)], capsys)
    final = _run(["benchmarks", "session", "final", "--session", str(root), "--reason",
                  "direction policy attempt cap reached"], capsys)
    assert final["state"] == "completed" and final["delivery"]["status"] == "published"
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))["direction_policy"]
    assert report["phase"] == "exhausted" and report["attempt_cap"] == 3
    assert report["exposures"] == {**NO_EXPOSURE, "initialization": 3}
    assert [(row["round"], row["mechanism_id"], row["status"], row["reward"])
            for row in report["sequence"]] == [(4, "reuse", "completed", 0.0),
                                               (5, "fusion", "completed", 0.0),
                                               (6, "rope", "completed", 0.0)]
    assert report["round_robin_replay"] == [
        {"round": number, "available": IDS, "mechanism_id": mechanism}
        for number, mechanism in zip((4, 5, 6), IDS)]
    assert report["exclusions"] == [] and report["stop"] == {
        "reason": "attempt_cap", "round": 7}
    # The final retests the incumbent, not the last submitted edit.
    assert (root / "calls.log").read_text().splitlines()[-1] == "1.5"


def test_ucb_initializes_every_mechanism_then_follows_the_index(task, tmp_path, capsys):
    root = _armed(task, tmp_path, capsys, attempt_cap=4)
    views = [_directed(root, factor, capsys) for factor in (1.6, 1.5, 1.5)]
    assert [view["latest_observation"]["direction_policy"]["kind"] for view in views] == [
        "initialization"] * 3
    # Only the adopted candidate earns a reward: the gain over the incumbent it replaced.
    assert views[-1]["direction_policy"]["arms"] == [
        _arm("reuse", 1, 1 - 1.5 / 1.6), _arm("fusion", 1, 0.0), _arm("rope", 1, 0.0)]
    bonus = 0.3 * math.sqrt(2 * math.log(4))
    scores = views[-1]["direction_policy"]["receipt"]
    assert (scores["kind"], scores["mechanism_id"]) == ("score_based", "reuse")
    assert scores["scores"] == pytest.approx(
        {"reuse": 1 - 1.5 / 1.6 + bonus, "fusion": bonus, "rope": bonus})
    view = _directed(root, 1.7, capsys)
    assert view["best"]["score"] == 1.7 and view["next_action"] == FINAL
    policy = view["direction_policy"]
    assert policy["phase"] == "exhausted" and policy["attempts"] == 4
    rewards = [1 - 1.5 / 1.6, 0.0, 0.0, 1 - 1.6 / 1.7]
    assert policy["arms"][0]["pulls"] == 2 and policy["arms"][0]["mean_reward"] == pytest.approx(
        (rewards[0] + rewards[3]) / 2)
    assert policy["exposures"] == {**NO_EXPOSURE, "initialization": 3, "score_based": 1}
    # One attempt was a score-based choice between tried mechanisms: one effective exposure.
    assert policy["effective_exposures"] == 1


def test_failed_candidates_earn_zero_and_infrastructure_failures_nothing(
    task, tmp_path, capsys, monkeypatch,
):
    root = _armed(task, tmp_path, capsys)
    view = _directed(root, 0, capsys)
    tied = view["latest_observation"]
    assert tied["assessment"]["status"] == "candidate_failure"
    assert tied["direction_policy"]["reward"] == 0.0 and tied["direction_policy"]["conclusive"]
    assert view["direction_policy"]["arms"][0] == _arm("reuse", 1, 0.0)

    def unavailable(*args, **kwargs):
        raise TypeError("device report unavailable")

    monkeypatch.setattr(evaluator, "assess_ordinary", unavailable)
    receipt = _status(root, capsys)["direction_policy"]["receipt"]
    assert main(_round(root, 1.5, receipt=receipt["id"], mechanism=receipt["mechanism_id"])) == 2
    view = json.loads(capsys.readouterr().out)
    tied = view["latest_observation"]
    assert view["state"] == "blocked"
    assert tied["assessment"]["status"] == "infrastructure_failure"
    # An inconclusive attempt spends budget but is neither a pull nor a reward.
    assert tied["direction_policy"]["reward"] is None
    assert tied["direction_policy"]["conclusive"] is False
    policy = view["direction_policy"]
    assert policy["attempts"] == 2 and policy["phase"] == "active"
    assert [arm["pulls"] for arm in policy["arms"]] == [1, 0, 0]
    # The blocked session cannot resume, so its outstanding decision is never cited.
    assert "Session is complete, blocked" in _refused(
        _round(root, 1.5, receipt=policy["receipt"]["id"],
               mechanism=policy["receipt"]["mechanism_id"]), capsys)
    assert (root / "calls.log").read_text().splitlines()[-2:] == ["0", "1.5"]


def test_completed_assessments_respect_verdict_and_quality(task, tmp_path, capsys, monkeypatch):
    root = _armed(task, tmp_path, capsys)
    assessment = {"status": "completed", "score": 2.0, "verdict": "INCONCLUSIVE"}
    monkeypatch.setattr(evaluator, "assess_ordinary", lambda *a, **kw: dict(assessment))
    view = _directed(root, 2, capsys)
    assert view["best"]["score"] == 1.5
    assert view["latest_observation"]["direction_policy"]["reward"] is None
    assert view["direction_policy"]["window"]["conclusive_rounds"] == 3
    assert view["direction_policy"]["arms"][0] == _arm("reuse")

    assessment.update(verdict="FAIL", quality_passed=False)
    view = _directed(root, 2, capsys)
    assert view["best"]["score"] == 1.5
    assert view["direction_policy"]["arms"][0] == _arm("reuse", 1, 0.0)

    # Missing a target can still leave a quality-eligible improvement.
    assessment.update(quality_passed=True, eligible=True)
    _directed(root, 2, capsys)
    view = _status(root, capsys)
    assert view["best"]["score"] == 2.0
    assert view["direction_policy"]["arms"][1] == _arm("fusion", 1, 0.25)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    replay = summary["direction_policy"]["round_robin_replay"]
    assert [item["mechanism_id"] for item in replay] == ["reuse", "reuse", "fusion"]


def test_interrupted_round_consumes_budget_without_a_reward(task, tmp_path, capsys, monkeypatch):
    root = _armed(task, tmp_path, capsys)
    receipt = _status(root, capsys)["direction_policy"]["receipt"]

    def lost(*args):
        raise KeyboardInterrupt("coordinator stopped before launch")

    monkeypatch.setattr(executor, "execute_ordinary", lost)
    with pytest.raises(KeyboardInterrupt):
        main(_round(root, 9, receipt=receipt["id"], mechanism=receipt["mechanism_id"]))
    capsys.readouterr()
    monkeypatch.undo()
    # An attempt without an execution receipt needs the operator's cleanup attestation.
    assert main(["benchmarks", "session", "recover", "--session", str(root)]) == 2
    assert "cleanup_unconfirmed" in json.loads(capsys.readouterr().out)
    view = _run(["benchmarks", "session", "recover", "--session", str(root),
                 "--confirm-domain-empty"], capsys)
    tied = view["latest_observation"]
    assert view["state"] == "active" and view["completed_rounds"] == 4
    assert tied["assessment"]["status"] == "interrupted"
    assert tied["direction_policy"] == {
        "receipt": receipt["id"], "epoch": 0, "kind": "initialization", "mechanism_id": "reuse",
        "available": IDS, "excluded": [], "conclusive": False, "reward": None}
    policy = view["direction_policy"]
    assert policy["attempts"] == 1 and policy["arms"] == [_arm(item) for item in IDS]
    assert policy["receipt"]["id"] != receipt["id"]
    assert "9" not in (root / "calls.log").read_text().splitlines()
    assert _directed(root, 1.5, capsys)["direction_policy"]["attempts"] == 2


def test_new_diagnosis_resets_the_statistics_and_the_receipt(task, tmp_path, capsys):
    root = _armed(task, tmp_path, capsys, attempt_cap=4)
    view = _directed(root, 1.6, capsys)
    assert view["best"]["score"] == 1.6
    assert view["direction_policy"]["arms"][0] == _arm("reuse", 1, 1 - 1.5 / 1.6)
    previous = view["direction_policy"]["receipt"]
    _diagnose(root, capsys, "Host scheduling")
    status = _status(root, capsys)
    policy = status["direction_policy"]
    assert (policy["epoch"], policy["epoch_resets"], policy["attempts"]) == (1, 1, 1)
    assert [arm["pulls"] for arm in policy["arms"]] == [0, 0, 0]
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))["direction_policy"]
    assert report["arms"] == policy["arms"]
    assert report["epoch_resets"] == _records(root)["direction_policy"]["resets"]
    # The decision issued for the old diagnosis was invalidated with its statistics.
    assert policy["receipt"]["id"] != previous["id"] and policy["receipt"]["epoch"] == 1
    assert "Stale direction receipt" in _refused(
        _round(root, 1.6, receipt=previous["id"], mechanism=previous["mechanism_id"]), capsys)
    _directed(root, 1.5, capsys)
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))["direction_policy"]
    # The reset record keeps its evidence: the diagnosis that started the new epoch.
    assert report["epoch_resets"] == [{
        "epoch": 1, "round": 5, "attempts": 1, "reason": "diagnosis",
        "diagnosis_id": status["diagnosis"]["id"], "reference_epoch": None}]
    assert [(row["round"], row["epoch"], row["mechanism_id"], row["reward"])
            for row in report["sequence"]] == [(4, 0, "reuse", pytest.approx(1 - 1.5 / 1.6)),
                                               (5, 1, "reuse", 0.0)]
    assert report["round_robin_replay"] == [
        {"round": 4, "available": IDS, "mechanism_id": "reuse"},
        {"round": 5, "available": IDS, "mechanism_id": "reuse"}]


def test_declarations_need_a_policy_and_tampered_statistics_are_refused(task, tmp_path, capsys):
    root = tmp_path / "session"
    _run(_start(task, root), capsys)
    _diagnose(root, capsys)
    assert "Direction declarations require a session with a direction policy" in _refused(
        _round(root, 2, receipt="unknown", mechanism="reuse"), capsys)
    assert "Mechanism exclusions require a session with a direction policy" in _refused(
        _exclude(root, "reuse", "not applicable", "unknown"), capsys)
    assert _status(root, capsys)["completed_rounds"] == 0
    assert _run(_round(root, 2), capsys)["best"]["score"] == 2


def test_pre_plateau_snapshot_cannot_bypass_admission(task, tmp_path, capsys):
    root = tmp_path / "policy"
    _run(_start(task, root, _policy(tmp_path, plateau={"window": 1, "epsilon": 0.01})), capsys)
    _diagnose(root, capsys)
    _run(_round(root, 2.0), capsys)
    armed = _records(root)["direction_policy"]
    _run(_round(root, 2.0), capsys)
    state = _records(root)
    assert state["direction_policy"]["phase"] == "active"
    state["direction_policy"] = armed
    (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert "Direction plateau differs" in _refused(_round(root, 3.0), capsys)
    assert len((root / "calls.log").read_text().splitlines()) == 2


def test_incumbent_must_match_the_baseline_or_last_retained_round(task, tmp_path, capsys):
    root = tmp_path / "policy"
    _run(_start(task, root, _policy(tmp_path, plateau={"window": 1, "epsilon": 0})), capsys)
    _diagnose(root, capsys)
    path = root / "state.json"
    state = _records(root)
    state["best"]["score"] = 100
    path.write_text(json.dumps(state), encoding="utf-8")
    assert "Direction incumbent" in _refused(_round(root, 2.0), capsys)
    state["best"]["score"] = 1.0
    path.write_text(json.dumps(state), encoding="utf-8")
    _run(_round(root, 2.0), capsys)
    receipt = _run(_round(root, 2.0), capsys)["direction_policy"]["receipt"]
    state = _records(root)
    state["best"]["score"] = 0.5
    path.write_text(json.dumps(state), encoding="utf-8")
    assert "Direction incumbent" in _refused(
        _round(root, 1.0, receipt=receipt["id"], mechanism=receipt["mechanism_id"]), capsys)
    assert len((root / "calls.log").read_text().splitlines()) == 2


def test_tampered_statistics_are_refused_on_load(task, tmp_path, capsys):
    root = _armed(task, tmp_path, capsys)
    _directed(root, 1.5, capsys)
    state = _records(root)
    hit = state["direction_policy"]["plateau"]
    hit["denominator"] = 9
    (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert "Direction plateau differs" in _refused(
        ["session", "status", "--session", str(root)], capsys)
    hit["denominator"] = 1.5
    state["direction_policy"]["arms"]["reuse"]["pulls"] = 0
    (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert "Direction statistics differ from the retained rounds" in _refused(
        ["benchmarks", "session", "status", "--session", str(root)], capsys)


def test_an_infeasible_direction_is_recorded_and_reselected_without_an_attempt(
    task, tmp_path, capsys,
):
    root = _armed(task, tmp_path, capsys, attempt_cap=4)
    first = _status(root, capsys)["direction_policy"]["receipt"]
    assert first["mechanism_id"] == "reuse"
    # Only the selected direction can leave the available set, and only with evidence.
    assert "--direction-receipt" in _refused(_exclude(root, "reuse", "missing receipt"), capsys)
    assert "is not the direction of receipt" in _refused(
        _exclude(root, "fusion", "not selected", first["id"]), capsys)
    assert "Record the evidence" in _refused(_exclude(root, "reuse", "  ", first["id"]), capsys)
    assert _status(root, capsys)["direction_policy"]["receipt"] == first
    args = _exclude(root, "reuse", "operator missing from this graph", first["id"])
    view = _run(args[1:], capsys)
    policy = view["direction_policy"]
    assert (policy["attempts"], policy["phase"]) == (0, "active")
    assert policy["receipt"]["id"] != first["id"] and policy["receipt"]["mechanism_id"] == "fusion"
    assert policy["receipt"]["available"] == ["fusion", "rope"]
    assert policy["receipt"]["excluded"] == ["reuse"]
    assert policy["receipt"]["availability"] == "declared_minus_exclusions"
    assert policy["excluded"] == [{"mechanism_id": "reuse",
                                   "reason": "operator missing from this graph"}]
    # The excluded mechanism keeps its statistics, and the spent decision is stale.
    assert "Stale direction receipt" in _refused(
        _round(root, 1.5, receipt=first["id"], mechanism="reuse"), capsys)
    view = _directed(root, 1.6, capsys)
    tied = view["latest_observation"]["direction_policy"]
    assert (tied["mechanism_id"], tied["available"], tied["excluded"]) == (
        "fusion", ["fusion", "rope"], ["reuse"])
    assert view["best"]["score"] == 1.6
    assert view["direction_policy"]["arms"][0]["pulls"] == 0
    # Reconfirming the same bottleneck renews the receipt and keeps the epoch's history.
    previous = view["direction_policy"]
    _diagnose(root, capsys)
    refreshed = _status(root, capsys)["direction_policy"]
    for key in ("epoch", "epoch_resets", "arms", "excluded", "attempts"):
        assert refreshed[key] == previous[key]
    old = previous["receipt"]
    assert refreshed["receipt"]["mechanism_id"] == old["mechanism_id"] == "rope"
    assert refreshed["receipt"]["id"] != old["id"]
    assert "Stale direction receipt" in _refused(
        _round(root, 1.5, receipt=old["id"], mechanism="rope"), capsys)
    assert "Stale direction receipt" in _refused(
        _exclude(root, "rope", "unsupported", old["id"]), capsys)
    _diagnose(root, capsys, "Host scheduling")
    policy = _status(root, capsys)["direction_policy"]
    assert (policy["epoch"], policy["excluded"], policy["attempts"]) == (1, [], 1)
    assert policy["receipt"]["available"] == IDS and policy["receipt"]["excluded"] == []
    assert policy["receipt"]["availability"] == "all_declared"


def test_excluding_every_mechanism_stops_the_search_and_keeps_the_incumbent(
    task, tmp_path, capsys,
):
    root = _armed(task, tmp_path, capsys)
    reasons = {mechanism: f"{mechanism} infeasible on this device" for mechanism in IDS}
    receipts = {}
    view = _status(root, capsys)
    for mechanism in IDS:
        receipts[mechanism] = view["direction_policy"]["receipt"]["id"]
        view = _run(_exclude(root, mechanism, reasons[mechanism], receipts[mechanism]), capsys)
    policy = view["direction_policy"]
    # An empty available set stops the search instead of inventing an arm.
    assert policy["phase"] == "exhausted" and policy["receipt"] is None
    assert policy["stop"] == {"reason": "no_available_mechanism", "round": 4}
    assert (policy["attempts"], view["next_action"]) == (0, FINAL)
    assert view["best"]["score"] == 1.5
    assert policy["excluded"] == [{"mechanism_id": mechanism, "reason": reasons[mechanism]}
                                  for mechanism in IDS]
    assert "Direction policy stopped: no_available_mechanism" in _refused(
        _round(root, 1.5, receipt=receipts["rope"], mechanism="rope"), capsys)
    assert "No outstanding direction decision" in _refused(
        _exclude(root, "rope", "again", receipts["rope"]), capsys)
    final = _run(["benchmarks", "session", "final", "--session", str(root), "--reason",
                  "no declared mechanism remains feasible"], capsys)
    assert final["state"] == "completed" and final["delivery"]["status"] == "published"
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))["direction_policy"]
    assert report["sequence"] == [] and report["stop"] == policy["stop"]
    assert [{key: row[key] for key in ("mechanism_id", "receipt", "epoch", "reason")}
            for row in report["exclusions"]] == [
        {"mechanism_id": mechanism, "receipt": receipts[mechanism], "epoch": 0,
         "reason": reasons[mechanism]} for mechanism in IDS]
    # No attempt was admitted, so the three decisions spent on exclusions are no exposure.
    assert report["exposures"] == NO_EXPOSURE and report["effective_exposures"] == 0
    # The final retested the verified incumbent.
    assert (root / "calls.log").read_text().splitlines()[-1] == "1.5"


def test_final_can_end_the_policy_search_and_keeps_the_incumbent(task, tmp_path, capsys):
    root = _armed(task, tmp_path, capsys, attempt_cap=4)
    adopted = _directed(root, 1.6, capsys)
    assert adopted["best"]["score"] == 1.6
    outstanding = _directed(root, 1.5, capsys)["direction_policy"]["receipt"]["id"]
    # Cancelling the probe never cancels the verified incumbent: final retests it as retained.
    final = _run(["benchmarks", "session", "final", "--session", str(root), "--reason",
                  "direction probe cancelled"], capsys)
    assert final["state"] == "completed" and final["delivery"]["status"] == "published"
    assert final["best"] == adopted["best"] and final["direction_policy"]["receipt"] is None
    state = _records(root)
    assert state["final"]["candidate_sha256"] == state["best"]["sha256"]
    assert (root / "calls.log").read_text().splitlines()[-1] == "1.6"
    assert "Session is complete" in _refused(
        _round(root, 1.7, receipt=outstanding, mechanism="fusion"), capsys)


def test_a_single_declared_mechanism_runs_to_a_valid_final_without_effective_exposure(
    task, tmp_path, capsys,
):
    root = tmp_path / "policy" / "single"
    policy = _policy(tmp_path, mechanisms=[{"id": "reuse", "skills": []}], attempt_cap=2)
    _run(_start(task, root, policy, rounds=5), capsys)
    _diagnose(root, capsys)
    for factor in (1.5, 1.5, 1.5):
        _run(_round(root, factor), capsys)
    assert _status(root, capsys)["direction_policy"]["receipt"]["kind"] == "singleton"
    view = _directed(root, 1.6, capsys)
    assert view["best"]["score"] == 1.6
    final = _run(["benchmarks", "session", "final", "--session", str(root), "--reason",
                  "single declared mechanism exercised"], capsys)
    assert final["state"] == "completed" and final["delivery"]["status"] == "published"
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))["direction_policy"]
    # A singleton choice is not an effective UCB exposure: nothing is ranked. The one
    # admitted attempt is the exposure; the decision left outstanding by `final` is not.
    assert report["exposures"] == {**NO_EXPOSURE, "singleton": 1}
    assert report["effective_exposures"] == 0
    assert report["arms"] == [_arm("reuse", 1, 1 - 1.5 / 1.6)]
    assert report["round_robin_replay"] == [
        {"round": 4, "available": ["reuse"], "mechanism_id": "reuse"}]


def test_recovery_settles_a_directed_round_exactly_once(task, tmp_path, capsys, monkeypatch):
    root = _armed(task, tmp_path, capsys, attempt_cap=4)
    old = _status(root, capsys)["direction_policy"]["receipt"]
    _diagnose(root, capsys)
    receipt = _status(root, capsys)["direction_policy"]["receipt"]
    assert receipt["id"] != old["id"] and receipt["mechanism_id"] == old["mechanism_id"]
    original = executor.execute_ordinary

    def crash_after_execution(*args):
        original(*args)
        raise KeyboardInterrupt("coordinator interrupted after child completion")

    monkeypatch.setattr(executor, "execute_ordinary", crash_after_execution)
    (root / "work/candidate.py").write_text("FACTOR = 1.6\n", encoding="utf-8")
    with pytest.raises(KeyboardInterrupt):
        main(_round(root, 1.6, receipt=receipt["id"], mechanism=receipt["mechanism_id"]))
    capsys.readouterr()
    monkeypatch.undo()
    # Nothing else is admitted while the attempt is unresolved.
    with pytest.raises(SystemExit):
        main(_round(root, 1.5))
    capsys.readouterr()
    # A superseded decision for this same round must fail before recovery writes anything.
    path = root / "state.json"
    original_state = path.read_bytes()
    stale = json.loads(original_state)
    stale["pending"]["direction_policy"]["receipt"] = old["id"]
    path.write_text(json.dumps(stale), encoding="utf-8")
    assert "Direction pending" in _refused(["session", "recover", "--session", str(root)], capsys)
    assert _records(root) == stale
    assert not (root / stale["pending"]["path"] / "observation.json").exists()
    path.write_bytes(original_state)
    view = _run(["benchmarks", "session", "recover", "--session", str(root)], capsys)
    tied = view["latest_observation"]["direction_policy"]
    assert view["completed_rounds"] == 4 and view["best"]["score"] == 1.6
    # The failed retry changed work/candidate.py. Recovery must use the admitted input.
    recovered = _records(root)["rounds"][-1]
    assert recovered["candidate_sha256"] == stale["pending"]["candidate_sha256"]
    assert recovered["candidate_sha256"] == view["best"]["sha256"]
    assert recovered["hypothesis"] == "Factor 1.6"
    assert tied["conclusive"] is True and tied["reward"] == pytest.approx(1 - 1.5 / 1.6)
    policy = view["direction_policy"]
    assert policy["attempts"] == 1 and policy["arms"][0] == _arm("reuse", 1, 1 - 1.5 / 1.6)
    # The candidate ran once, and a second recovery settles nothing again.
    assert (root / "calls.log").read_text().splitlines()[-1] == "1.6"
    _run(["benchmarks", "session", "recover", "--session", str(root)], capsys)
    assert _status(root, capsys)["direction_policy"]["arms"][0] == _arm("reuse", 1, 1 - 1.5 / 1.6)
