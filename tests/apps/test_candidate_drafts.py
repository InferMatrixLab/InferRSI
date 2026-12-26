"""Owner-side candidate handoff against real frozen benchmark sessions."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.cli.plugin import capabilities
from inferrsi.apps.views.agent_trace import agent_trace_report
from inferrsi.harness import manager
from tests.apps.test_optimization_session import diagnose, round_arguments
from tests.apps.test_optimization_session import task as task
from tests.fixtures.diagnosis import diagnosis_args

_FLAGS = ("INFERRSI_AGENT_GUIDANCE", "INFERRSI_AGENT_TRACE", "INFERRSI_AGENT_TASK_DELEGATION",
          "INFERRSI_AGENT_ISOLATED", "INFERRSI_AGENT_DRAFT_ISOLATED")


@pytest.fixture
def start(task, tmp_path, monkeypatch, capsys):
    for key in _FLAGS:
        monkeypatch.setenv(key, "1")

    def launch(*options):
        root = tmp_path / "session"
        assert main(["session", "start", "benchmark", task.name, "--session", str(root),
                     "--rounds", "2", "--max-minutes", "5", "--evaluation-timeout-seconds", "45",
                     "--condition", "synthetic", "--evaluation-args", "", *options]) == 0
        capsys.readouterr()
        diagnose(root, capsys)
        return root

    return launch


@pytest.mark.parametrize("flag", _FLAGS)
def test_drafts_require_live_host_and_frozen_permission(start, monkeypatch, flag, tmp_path):
    monkeypatch.delenv(flag)
    with pytest.raises(SystemExit):
        start("--candidate-subagents")
    assert not (tmp_path / "session/plan.json").exists()
    monkeypatch.setenv(flag, "1")
    root = start("--candidate-subagents", "--research-subagents")
    monkeypatch.delenv(flag)
    with pytest.raises(ValueError, match="isolated candidate writes"):
        manager.candidate_draft(root, "prepare", "test", reason="check")
    assert not (root / "candidate-drafts").exists()


@pytest.mark.parametrize("options", [[], ["--research-subagents"]])
def test_candidate_permission_cannot_be_added_later(start, options):
    root = start(*options)
    assert "candidate_subagents" not in json.loads((root / "plan.json").read_bytes())
    with pytest.raises(ValueError, match="does not permit"):
        manager.candidate_draft(root, "prepare", "test", reason="check")


def _prepare(root, name):
    result = manager.candidate_draft(root, "prepare", name, reason="independent")
    return Path(result["workspace"]) / "candidate.py"


@pytest.mark.parametrize(("research", "draft"), [(False, False), (True, False), (True, True)])
def test_autonomous_entry_freezes_available_scopes(start, monkeypatch, research, draft):
    monkeypatch.setenv("INFERRSI_AUTONOMOUS", "1")
    monkeypatch.delenv("INFERRSI_AGENT_TRACE")
    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE")
    monkeypatch.setenv("INFERRSI_AGENT_TASK_DELEGATION", str(int(research)))
    monkeypatch.setenv("INFERRSI_AGENT_DRAFT_ISOLATED", str(int(draft)))
    root = start()
    plan = json.loads((root / "plan.json").read_bytes())
    assert plan.get("research_subagents", False) is research
    assert plan.get("candidate_subagents", False) is draft
    assert (root / "agent_trace.jsonl").is_file()
    monkeypatch.setenv("INFERRSI_AGENT_TASK_DELEGATION", "1")
    monkeypatch.setenv("INFERRSI_AGENT_DRAFT_ISOLATED", "1")
    if draft:
        assert _prepare(root, "one").is_file()
    else:
        with pytest.raises(ValueError, match="does not permit"):
            _prepare(root, "one")


def test_no_mode_does_not_expand_host_authority(start, monkeypatch):
    for key in ("INFERRSI_AUTONOMOUS", "INFERRSI_AGENT_TRACE", "INFERRSI_AGENT_GUIDANCE"):
        monkeypatch.delenv(key, raising=False)
    root = start()
    plan = json.loads((root / "plan.json").read_bytes())
    assert "research_subagents" not in plan and "candidate_subagents" not in plan
    assert not (root / "agent_trace.jsonl").exists()


def _accept(root, name, review):
    return manager.candidate_draft(root, "accept", name, reason="reviewed",
                                   review_sha256=review["review_sha256"])


def test_read_only_authority_survives_withdrawn_draft_permission(start, monkeypatch, capsys):
    root = start("--candidate-subagents", "--research-subagents")
    working = root / "work/candidate.py"
    before = working.read_bytes()
    draft = _prepare(root, "proposed")
    draft.write_bytes(b"FACTOR = 8\n")
    preview = manager.candidate_draft(root, "review", "proposed")
    monkeypatch.delenv("INFERRSI_AGENT_DRAFT_ISOLATED")
    assert main(["session", "status", "--session", str(root)]) == 0
    options = json.loads(capsys.readouterr().out)["agent_guidance"]["before_wait"]
    assert options["delegation"]["scope"] == "read_only_research"
    assert "candidate_draft" not in options
    assert not any(a["component"] == "Candidate" for a in capabilities()["cli_actions"])
    with pytest.raises(ValueError, match="isolated candidate writes"):
        _accept(root, "proposed", preview)
    assert working.read_bytes() == before


def test_frozen_assignment_refuses_stale_diagnosis_and_base(start, capsys):
    root = start("--candidate-subagents")
    draft = _prepare(root, "stale")
    draft.write_bytes(b"FACTOR = 4\n")
    review = manager.candidate_draft(root, "review", "stale")
    (draft.parents[1] / "base.py").write_bytes(b"FACTOR = 0\n")
    with pytest.raises(ValueError, match="base changed"):
        _accept(root, "stale", review)
    args = diagnosis_args(root, "session")
    args[args.index("--bottleneck") + 1] = "Different mechanism"
    assert main(args) == 0
    capsys.readouterr()
    with pytest.raises(ValueError, match="Diagnosis changed"):
        _accept(root, "stale", review)
    assert (root / "work/candidate.py").read_text() == "FACTOR = 1\n"


def test_owner_selects_and_merges_only_reviewed_bytes(start, capsys):
    root = start("--candidate-subagents")
    assert main(["session", "status", "--session", str(root)]) == 0
    view = json.loads(capsys.readouterr().out)["agent_guidance"]["before_wait"]
    assert view["candidate_draft"]["scope"] == "isolated_candidate"
    assert "delegation" not in view and view["delegation_allowed"]
    assert {row["id"] for row in capabilities()["cli_actions"]
            if row["component"] == "Candidate"} == {
        "draft.prepare", "draft.review", "draft.accept", "draft.discard",
    }
    state = (root / "state.json").read_bytes()
    target = root / "work/candidate.py"
    original = b"FACTOR = 1\n# context\n# independent\nTAIL = 1\n"
    target.write_bytes(original)
    left = _prepare(root, "left")
    right = _prepare(root, "right")
    conflict = _prepare(root, "conflict")
    left.write_bytes(original.replace(b"FACTOR = 1", b"FACTOR = 2"))
    right.write_bytes(original.replace(b"TAIL = 1", b"TAIL = 3"))
    conflict.write_bytes(original.replace(b"FACTOR = 1", b"FACTOR = 9"))
    assert target.read_bytes() == original
    review = manager.candidate_draft(root, "review", "left")
    stale = manager.candidate_draft(root, "review", "right")
    assert "+FACTOR = 2" in review["diff"]
    _accept(root, "left", review)
    with pytest.raises(ValueError, match="closed"):
        _accept(root, "left", review)
    with pytest.raises(ValueError, match="Review again"):
        _accept(root, "right", stale)
    with pytest.raises(ValueError, match="conflicts"):
        manager.candidate_draft(root, "review", "conflict")
    manager.candidate_draft(root, "discard", "conflict", reason="stale")
    with pytest.raises(ValueError, match="closed"):
        manager.candidate_draft(root, "review", "conflict")
    second = manager.candidate_draft(root, "review", "right")
    right.write_bytes(right.read_bytes() + b"# changed\n")
    with pytest.raises(ValueError, match="Review again"):
        _accept(root, "right", second)
    assert target.read_bytes() == left.read_bytes()
    _accept(root, "right", manager.candidate_draft(root, "review", "right"))
    expected = left.read_bytes().replace(b"TAIL = 1", b"TAIL = 3") + b"# changed\n"
    assert target.read_bytes() == expected
    assert (root / "state.json").read_bytes() == state
    assert b"FACTOR" not in (root / "agent_trace.jsonl").read_bytes()
    assert not (root / "calls.log").exists()


def test_reject_path_escape_links_and_forged_approval(start, tmp_path):
    root = start("--candidate-subagents")
    with pytest.raises(ValueError):
        _prepare(root, "../outside")
    draft = _prepare(root, "isolated")
    with pytest.raises((OSError, ValueError)):
        _prepare(root, "isolated")
    with pytest.raises(ValueError, match="no changes"):
        manager.candidate_draft(root, "review", "isolated")
    original = (root / "work/candidate.py").read_bytes()
    draft.write_bytes(b"FACTOR = 2\n")
    with pytest.raises(ValueError):
        _accept(root, "isolated", {"review_sha256": "a" * 64})
    outside = tmp_path / "outside"
    outside.write_bytes(b"FACTOR = 7\n")
    draft.unlink()
    draft.hardlink_to(outside)
    with pytest.raises(ValueError, match="unlinked"):
        manager.candidate_draft(root, "review", "isolated")
    assert (root / "work/candidate.py").read_bytes() == original


@pytest.mark.parametrize(("change", "rejection"), [
    ("unchanged", None), ("owner", "Review again"), ("conflict", "conflicts"),
    ("base", "base changed"),
])
def test_real_pending_round_allows_review_but_blocks_apply(
    task, start, capsys, tmp_path, change, rejection,
):
    """A separate evaluation process must see the original candidate throughout."""
    ready = tmp_path / "started"
    release = tmp_path / "release"
    script = task / "benchmark.py"
    script.write_text(
        "import time\nfrom pathlib import Path\n"
        f"Path({str(ready)!r}).touch()\n"
        "deadline = time.monotonic() + 30\n"
        f"while not Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
        "    time.sleep(.02)\n" + script.read_text(encoding="utf-8"), encoding="utf-8",
    )
    root = start("--candidate-subagents", "--research-subagents")

    def call(operation, *extra):
        assert main(["session", "draft", operation, "--session", str(root), "--work-id", "next",
                     *extra]) == 0
        return json.loads(capsys.readouterr().out)

    command = round_arguments(root, 2)
    owner = root / "work/candidate.py"
    submitted = b"FACTOR = 2\nMIDDLE = 0\nTAIL = 0\n"
    owner.write_bytes(submitted)
    env = {**os.environ, "PYTHONPATH": str(Path(manager.__file__).resolve().parents[3])}
    proc = subprocess.Popen([sys.executable, "-m", "inferrsi", *command], cwd=tmp_path,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        end = time.monotonic() + 30
        while not ready.exists() and proc.poll() is None and time.monotonic() < end:
            time.sleep(.02)
        assert ready.exists()
        pending = json.loads((root / "state.json").read_bytes())["pending"]
        attempt = root / pending["path"]
        retained = attempt / json.loads((root / "plan.json").read_bytes())["candidate_name"]
        assert retained.read_bytes() == submitted
        draft = Path(call("prepare", "--reason", "independent")["workspace"]) / "candidate.py"
        draft.write_bytes(submitted.replace(b"FACTOR = 2", b"FACTOR = 3"))
        review = call("review")
        assert review["pending"] is True
        if change == "owner":
            owner.write_bytes(submitted.replace(b"TAIL = 0", b"TAIL = 1"))
        elif change == "conflict":
            owner.write_bytes(submitted.replace(b"FACTOR = 2", b"FACTOR = 4"))
        elif change == "base":
            (draft.parents[1] / "base.py").write_bytes(b"FACTOR = 4\n")
        current = owner.read_bytes()
        with pytest.raises(ValueError, match="settle"):
            _accept(root, "next", review)
        assert owner.read_bytes() == current
        assert retained.read_bytes() == submitted
    finally:
        release.touch()
        _, errors = proc.communicate(timeout=60)
    assert proc.returncode == 0, errors
    if rejection:
        state = (root / "state.json").read_bytes()
        record, = json.loads(state)["rounds"]
        assert record["candidate_sha256"] == pending["candidate_sha256"]
        assert record["assessment"]["score"] == 2
        with pytest.raises(ValueError, match=rejection):
            _accept(root, "next", review)
        assert not (draft.parents[1] / "outcome.json").exists()
        assert owner.read_bytes() == current
        assert retained.read_bytes() == submitted
        assert (root / "state.json").read_bytes() == state
        assert json.loads((attempt / "measurement/result.json").read_bytes())["score"] == 2
        assert (root / "calls.log").read_text().splitlines() == ["2"]
        return
    receipt = call("accept", "--review-sha256", review["review_sha256"], "--reason", "validated")
    assert receipt["outcome"] == "accepted"
    assert (root / "calls.log").read_text().splitlines() == ["2"]
    assert main(command) == 0
    capsys.readouterr()
    assert (root / "calls.log").read_text().splitlines() == ["2", "3"]
    report = agent_trace_report(root)
    assert report["issues"] == {}
    row, = report["delegations"]
    assert row["accepted"] == 1 and row["observed_spans"] == 0
    assert row["reviewed_during_evaluation"] is True
    with pytest.raises(ValueError, match="No further round"):
        _prepare(root, "extra")
