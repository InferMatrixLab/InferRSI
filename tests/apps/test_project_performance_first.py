"""Real CPU attempts distinguish parent retention from the final campaign goal."""

import json

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.evaluator.project import assess_project_sequential
from inferrsi.harness.manager import read_session_records
from tests.apps.test_project_optimization import project, start_arguments, submit  # noqa: F401
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args


def start(project, capsys, direction, *, warmups=0):  # noqa: F811
    repo, protocol, _, root = project
    events = repo.parent / "quality-events.jsonl"
    quality = protocol / "quality.py"
    quality.write_text(
        "import json\nfrom pathlib import Path\n"
        f"with Path({str(events)!r}).open('a') as stream:\n"
        "    import sys\n"
        "    value = json.loads((Path(sys.argv[1])/'config.json').read_text())['metric']\n"
        "    stream.write(json.dumps(value) + '\\n')\n"
        + quality.read_text(encoding="utf-8"), encoding="utf-8",
    )
    guard = repo.parent / "guard.json"
    guard.write_text(json.dumps({"max_age_seconds": 3600}))
    args = start_arguments(project, direction=direction, comparison="reference_then_candidate",
                           extra=("--reference-guard", str(guard), "--quality-order",
                                  "after_performance_pass", "--min-improvement-pct", "0",
                                  "--warmups", str(warmups), "--rounds", "5"))
    assert main(approved_start(args, overrides={
        "protocol.target_kind": "relative_improvement_pct", "protocol.target_value": 40,
    })) == 0
    capsys.readouterr()
    assert main(["session", "baseline", "--session", str(root)]) == 0
    capsys.readouterr()
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    return events


@pytest.mark.parametrize(("direction", "values"), [
    ("minimize", [9, 9.5, 8.5, 8.7, 6]),
    ("maximize", [11, 10.5, 11.5, 11.3, 14]),
])
def test_small_gains_accumulate_and_failed_attempts_keep_parent(
    project, capsys, direction, values,  # noqa: F811
):
    events = start(project, capsys, direction, warmups=1)
    repo, _, _, root = project
    _, first = submit(project, capsys, values[0])
    accepted = first["latest_observation"]
    assert accepted["assessment"]["verdict"] == "PASS"
    assert accepted["assessment"]["performance"]["initial_change"] == pytest.approx(10)
    assert accepted["assessment"]["quality_passed"] is True

    _, regressed = submit(project, capsys, values[1])
    rejected = regressed["latest_observation"]
    # This version still beats initial A, but loses to the accepted parent.
    assert rejected["assessment"]["performance"]["initial_change"] > 0
    assert rejected["assessment"]["verdict"] == "FAIL"
    assert rejected["assessment"]["reason"] == "performance_gate_not_met"
    assert rejected["assessment"]["quality_passed"] is None
    assert rejected["assessment"]["quality_status"] == "not_performed"
    assert rejected["execution"]["quality_skipped"] == "performance_not_passed"
    assert [step["id"].split("-")[0] for step in rejected["execution"]["steps"]] == [
        "warmup", "measurement", "measurement",
    ]
    assert regressed["best"] == first["best"]

    original = (repo / "engine.py").read_text(encoding="utf-8")
    (repo / "engine.py").write_text(original.replace("x * 2", "x * 3"), encoding="utf-8")
    _, invalid = submit(project, capsys, values[2])
    assert invalid["latest_observation"]["assessment"]["quality_passed"] is False
    assert invalid["best"] == first["best"]
    (repo / "engine.py").write_text(original, encoding="utf-8")

    _, resumed = submit(project, capsys, values[3])
    assert resumed["latest_observation"]["parent"]["score"] == values[0]
    assert resumed["latest_observation"]["assessment"]["verdict"] == "PASS"
    _, winner = submit(project, capsys, values[4])
    assert winner["latest_observation"]["parent"]["score"] == values[3]
    assert winner["latest_observation"]["assessment"]["performance"]["initial_change"] == (
        pytest.approx(40)
    )
    assert main(["session", "final", "--session", str(root),
                 "--reason", "Independent cumulative-goal confirmation"]) == 0
    capsys.readouterr()
    plan, state, _ = read_session_records(root)
    assert plan["evaluation_settings"]["min_improvement_pct"] == 0
    assert plan["performance_target"]["target_value"] == 40
    assert state["final"]["assessment"]["verdict"] == "PASS"
    assert state["final"]["parent"] == winner["latest_observation"]["parent"]
    assert [json.loads(line) for line in events.read_text().splitlines()] == [
        10, values[0], values[2], values[3], values[4], values[4],
    ]


@pytest.mark.parametrize(("direction", "value"), [("minimize", 9), ("maximize", 11)])
def test_only_final_checks_total_goal(project, capsys, direction, value):  # noqa: F811
    events = start(project, capsys, direction)
    _, view = submit(project, capsys, value)
    before = events.read_bytes()
    assert view["latest_observation"]["assessment"]["verdict"] == "PASS"
    root = project[3]
    assert main(["session", "final", "--session", str(root),
                 "--reason", "Search ended below the total goal"]) == 0
    capsys.readouterr()
    _, state, _ = read_session_records(root)
    final = state["final"]["assessment"]
    assert final["verdict"] == "FAIL"
    assert final["reason"] == "final_performance_target_not_met"
    assert final["quality_passed"] is None
    assert events.read_bytes() == before
    assert state["final"]["execution"]["quality_skipped"] == "performance_not_passed"


def test_skip_marker_cannot_accept_missing_quality(project, capsys):  # noqa: F811
    start(project, capsys, "minimize")
    submit(project, capsys, 9)
    _, view = submit(project, capsys, 9.5)
    rejected = view["latest_observation"]
    root = project[3]
    plan, _, _ = read_session_records(root)
    directory = root / rejected["path"]
    # A false skip marker must not turn newly passing performance into acceptance.
    for step in rejected["execution"]["steps"]:
        path = directory / "execution" / step["id"] / "result.json"
        path.write_text(json.dumps({"metric": 8}))
    options = dict(parent_value=9, initial_value=10, cumulative_regression_limit=0)
    assessment = assess_project_sequential(
        directory, plan["evaluation_settings"], rejected["execution"], **options,
    )
    assert assessment["verdict"] == "INCONCLUSIVE"
    assert assessment["reason"] == "quality_skipped_without_failed_performance"
    assert not assessment["eligible"] and assessment["quality_passed"] is None
    execution = {k: v for k, v in rejected["execution"].items() if k != "quality_skipped"}
    prefilter = assess_project_sequential(
        directory, plan["evaluation_settings"], execution, **options,
        performance_only=True,
        final_target={"target_kind": "relative_improvement_pct", "target_value": 40},
    )
    assert prefilter["verdict"] == "FAIL"
    assert prefilter["reason"] == "final_performance_target_not_met"
    assert not prefilter["eligible"] and prefilter["quality_passed"] is None
