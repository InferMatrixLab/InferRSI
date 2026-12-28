"""Exercise automatic trace refresh through the session CLI using synthetic CPU work."""

import json
import re

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.views.dashboard import dashboard_snapshot
from tests.apps.test_campaign_task_selection import BASELINE_CUE
from tests.apps.test_optimization_session import round_arguments, start_args
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start_arguments
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args


@pytest.fixture(autouse=True)
def default_trace(monkeypatch):
    monkeypatch.delenv("INFERRSI_AUTO_TRACE", raising=False)


def _cli(capsys, argv):
    code = main(argv)
    streams = capsys.readouterr()
    assert code == 0, streams
    return json.loads(streams.out), streams.err


def _review(root):
    directory = root / "trace"
    review = json.loads((directory / "trace.json").read_bytes())
    html = (directory / "dashboard.html").read_text(encoding="utf-8")
    embedded = re.search(r'<script[^>]*id="trace-data"[^>]*>(.*?)</script>', html, re.S)
    assert embedded and json.loads(embedded[1]) == review
    assert review["kind"] == "trace_review" and review["allowed_use"] == "review_only"
    assert review["schema_version"] == 2
    case, = review["cases"]
    assert case["kind"] == "case_trace" and case["schema_version"] == 1
    assert case["allowed_use"] == "review_only" and case["eligible_for_evolver"] is False
    assert case["profile"]["source"] == "measured"
    native = dashboard_snapshot(root)["case_review"]
    assert native["cases"] == review["cases"] and "history" not in native
    path = case["search_path"]
    assert path["campaign_id"] == json.loads((root / "campaign.json").read_bytes())["campaign_id"]
    assert path["eligible_for_evolver"] is False
    return path


def _snapshot(directory):
    return {file.name: (file.stat().st_mtime_ns, file.read_bytes())
            for file in directory.iterdir() if file.is_file()}


def test_benchmark_commands_refresh_search_path_and_dashboard(task, tmp_path, capsys):
    root = tmp_path / "session"
    start, err = _cli(capsys, start_args(task, root))
    assert start["next_action"] == "record_bottleneck_diagnosis"
    assert "dashboard.html" in err
    initial = _review(root)
    assert initial["iterations"] == initial["retrievals"] == initial["diagnoses"] == []
    assert initial["final"] is None

    diagnosis, _ = _cli(capsys, diagnosis_args(root, "session"))
    assert _review(root)["diagnoses"][0]["diagnosis_id"] == diagnosis["diagnosis"]["id"]
    found, _ = _cli(capsys, [
        "find", BASELINE_CUE, "--session", str(root), "--backend", "cuda", "--limit", "2",
        "--no-external",
    ])
    find, = _review(root)["retrievals"]
    assert find["entrypoint"] == "find" and not any(hit["delivered"] for hit in find["items"])
    hit = found["items"][0]
    opened, _ = _cli(capsys, hit["read_args"])
    _, read = _review(root)["retrievals"]
    assert read["entrypoint"] == "read" and read["search_context_id"] == find["context_id"]
    assert read["items"][0]["delivered"] and not read["items"][0]["declared_used"]

    citation = opened["reference"]["path"] + "#" + hit["material_ref"]
    for number, factor in enumerate((2, 1, 3), 1):
        args = round_arguments(root, factor)
        if number == 1:
            args.extend(["--knowledge-ref", citation, "--strategy", "Reuse",
                         "--alternative", "Rebuild", "--selection-reason", "Limit allocation"])
        else:
            args = args[1:]  # Exercise the shorter session round entry too.
        result, _ = _cli(capsys, args)
        current = _review(root)
        assert len(current["iterations"]) == result["completed_rounds"] == number
        assert current["iterations"][-1]["hypothesis"] == f"Test factor {factor}"
        assert current["final"] is None
    assert current["retrievals"][1]["items"][0]["declared_used"]
    assert current["iterations"][0]["knowledge_refs"] == [hit["material_ref"]]
    assert current["search_space"]["dimensions"][0]["options"][1]["description"] == "Rebuild"

    result, err = _cli(capsys, ["session", "final", "--session", str(root)])
    assert result["state"] == "completed" and "dashboard.html" in err
    final = _review(root)
    trace = json.loads((root / "trace/trace.json").read_bytes())
    case, = trace["cases"]
    assert [row["metrics"][0]["value"] for row in case["attempts"]] == [2, 1, 3]
    assert all(row["metrics"][0]["ref"] == row["attempt_id"] for row in case["attempts"])
    assert case["coverage"]["measured_attempts"] == 3
    assert [s["component"] for s in case["profile"]["spans"]] == [
        "start", "diagnose", "find", "read", "round", "round", "round", "final",
    ]
    feedback = json.loads((root / "trace/feedback.json").read_bytes())
    assert feedback == case["feedback"] and "score" not in json.dumps(feedback)
    assert feedback["attempts"] == 3 and feedback["attempts_with_citations"] == 1
    assert feedback["hits"] == len(found["items"])
    assert feedback["delivered_hits"] == feedback["cited_hits"] == feedback["adopted_hits"] == 1
    assert feedback["final_recorded"] and "campaign_id" not in feedback
    assert BASELINE_CUE not in json.dumps(feedback)
    assert len(final["iterations"]) == 3 and final["final"]["verdict"] == "PASS"
    assert (root / "calls.log").read_text().splitlines() == ["2", "1", "3", "3"]
    before = _snapshot(root / "trace")
    _cli(capsys, ["session", "status", "--session", str(root)])
    assert _snapshot(root / "trace") == before


def test_native_review_never_republishes_saved_case_text(task, tmp_path, capsys):
    root = tmp_path / "session"
    _cli(capsys, start_args(task, root))
    path = root / "trace/trace.json"
    trace = json.loads(path.read_bytes())
    case, = trace["cases"]
    expected = dashboard_snapshot(root)["case_review"]
    case["search_path"]["goal"] = "private-sentinel"
    case["profile"]["label"] = "private-sentinel"
    case["verdict"] = "PASS"
    path.write_text(json.dumps(trace), encoding="utf-8")
    before = _snapshot(path.parent)
    rebuilt = dashboard_snapshot(root)["case_review"]
    assert rebuilt == expected and "private-sentinel" not in json.dumps(rebuilt)
    assert _snapshot(path.parent) == before


def test_project_preparation_waits_for_actual_launch(project, capsys):
    root = project[-1]
    args = approved_start(start_arguments(project))
    assert not root.exists()
    assert "dashboard.html" not in capsys.readouterr().err
    result, err = _cli(capsys, args)
    assert result["working_candidate"] == str(project[0]) and "dashboard.html" in err
    assert _review(root)["iterations"] == []


def test_session_benchmark_start_and_missing_diagnosis_evidence(task, tmp_path, capsys):
    root = tmp_path / "session"
    _, err = _cli(capsys, ["session", "start", "benchmark", *start_args(task, root)[3:]])
    assert "dashboard.html" in err
    assert _review(root)["diagnoses"] == []
    before = _snapshot(root / "trace")
    with pytest.raises(SystemExit) as failure:
        main(["session", "diagnose", "--session", str(root), "--bottleneck", "Synthetic",
              "--evidence", str(tmp_path / "missing.txt")])
    assert failure.value.code == 2 and "Diagnosis evidence" in capsys.readouterr().err
    assert _snapshot(root / "trace") == before


def test_opt_out_and_read_only_status_do_not_create_trace(task, tmp_path, capsys, monkeypatch):
    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AUTO_TRACE", "0")
    args = start_args(task, root)
    args[args.index("--rounds") + 1] = "1"
    _, err = _cli(capsys, args)
    assert "dashboard.html" not in err
    _cli(capsys, diagnosis_args(root, "benchmarks", "session"))
    _cli(capsys, round_arguments(root, 2))
    result, err = _cli(capsys, ["benchmarks", "session", "final", "--session", str(root)])
    assert result["state"] == "completed" and "dashboard.html" not in err
    assert not (root / "trace").exists()
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    _cli(capsys, ["benchmarks", "session", "status", "--session", str(root)])
    assert not (root / "trace").exists()


@pytest.mark.parametrize("linked", [False, True])
def test_diagnosis_preserves_foreign_trace_directory(task, tmp_path, capsys, monkeypatch, linked):
    root = tmp_path / "session"
    with monkeypatch.context() as env:
        env.setenv("INFERRSI_AUTO_TRACE", "0")
        _cli(capsys, start_args(task, root))
    trace = root / "trace"
    owned = tmp_path / "elsewhere" if linked else trace
    owned.mkdir()
    (owned / "trace.json").write_text('{"user":true}', encoding="utf-8")
    (owned / "dashboard.html").write_text("User dashboard", encoding="utf-8")
    if linked:
        try:
            trace.symlink_to(owned, target_is_directory=True)
        except OSError:
            pytest.skip("Directory symlinks unavailable")
    before = _snapshot(owned)
    result, _ = _cli(capsys, diagnosis_args(root, "session"))
    assert result["diagnosis"]["bottleneck"] == "Reference operation"
    assert trace.is_symlink() is linked and _snapshot(owned) == before


def test_failed_refresh_does_not_change_session_or_replace_user_file(
    task, tmp_path, capsys, monkeypatch,
):
    from inferrsi.apps.views import trace_review

    root = tmp_path / "session"
    _cli(capsys, start_args(task, root))
    directory = root / "trace"
    before = _snapshot(directory)

    def broken(_):
        raise OSError("private-sentinel")

    with monkeypatch.context() as env:
        env.setattr(trace_review, "render_trace", broken)
        diagnosis, err = _cli(capsys, diagnosis_args(root, "session"))
    assert diagnosis["diagnosis"] and "trace update skipped" in err
    assert "private-sentinel" not in err and before == _snapshot(directory)

    (directory / "dashboard.html").write_text("private file", encoding="utf-8")
    foreign = _snapshot(directory)
    _, err = _cli(capsys, round_arguments(root, 2))
    assert "trace update skipped" in err and _snapshot(directory) == foreign


def test_trace_lock_does_not_block_optimization_and_next_update_catches_up(task, tmp_path, capsys):
    from inferrsi.apps.storage.artifacts import file_lock

    root = tmp_path / "session"
    _cli(capsys, start_args(task, root))
    with file_lock(root / "trace/.owner"):
        result, _ = _cli(capsys, diagnosis_args(root, "session"))
        assert result["diagnosis"]
    _cli(capsys, round_arguments(root, 2))
    updated = _review(root)
    assert len(updated["diagnoses"]) == len(updated["iterations"]) == 1


def test_previous_export_refreshes_history_but_never_reuses_a_saved_path(task, tmp_path, capsys):
    root = tmp_path / "session"
    _cli(capsys, start_args(task, root))
    out = root / "trace/trace.json"
    current = json.loads(out.read_bytes())
    previous = {k: current[k] for k in ("generator", "campaign_id", "history")}
    previous.update(schema_version=1, search_paths=[{"goal": "private-sentinel"}])
    out.write_text(json.dumps(previous), encoding="utf-8")
    _cli(capsys, diagnosis_args(root, "session"))
    updated = json.loads(out.read_bytes())
    assert updated["schema_version"] == 2 and "private-sentinel" not in json.dumps(updated)
    assert "search_paths" not in updated
    assert [s["component"] for s in updated["cases"][0]["profile"]["spans"]] == [
        "start", "diagnose",
    ]
