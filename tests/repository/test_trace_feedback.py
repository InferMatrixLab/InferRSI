"""Only voluntarily selected, anonymous session counters can enter diagnostics."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.apps.views.trace_review import counters
from tools.evidence.trace_feedback import main, summarize


def _counts(outcomes=(), *, citations=0, final=False):
    return counters({
        "campaign_id": "private-identifier",
        "retrievals": [
            {"entrypoint": "find", "state": "verified", "query": "private-question"},
            {"entrypoint": "read", "state": "verified"},
            {"entrypoint": "unknown", "state": "unavailable"},
        ] if citations else [],
        "iterations": [{"decision": {"outcome": outcome},
                        "knowledge_refs": ["private-ref"] if i < citations else [],
                        "unresolved_citations": 2 if i == 0 else 0}
                       for i, outcome in enumerate(outcomes)],
        "final": {"verdict": "FAIL"} if final else None,
    })


def _write(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_cli_pools_attempts_and_includes_incomplete_sessions(tmp_path):
    files = [
        _write(tmp_path / "private-a.json", _counts(["adopted"], citations=1, final=True)),
        _write(tmp_path / "private-b.json", _counts(["accepted", "rejected", "pending"])),
        _write(tmp_path / "private-c.json", _counts()),
    ]
    (tmp_path / "trace.json").write_text("unselected-private-text", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    run = subprocess.run([sys.executable, "-B", "-m", "tools.evidence.trace_feedback", *files],
                         cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
    assert run.returncode == 0 and not run.stderr
    assert "private" not in run.stdout and str(tmp_path) not in run.stdout
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    report = json.loads(run.stdout)
    assert report["scope"] == "diagnostic_only" and not report["eligible_for_evolver"]
    assert report["sessions"] == 3 and report["attempts"] == 4
    assert report["citation_rate"] == 0.25 and report["attempts_with_citations"] == 1
    assert report["finds"] == report["reads"] == report["unavailable_captures"] == 1
    assert report["unresolved_citations"] == 4
    assert report["final_recorded"] == 1 and report["final_recorded_rate"] == 1 / 3
    assert report["outcomes"] == {"adopted": 1, "accepted": 1, "rejected": 1, "pending": 1,
                                  "interrupted": 0, "inconclusive": 0, "not_recorded": 0}


def test_distinct_sessions_can_have_identical_counts(tmp_path):
    report = summarize([_write(tmp_path / name, _counts()) for name in ("a", "b")])
    assert report["sessions"] == 2 and report["citation_rate"] is None
    assert report["final_recorded_rate"] == 0


@pytest.mark.parametrize("changes", [
    {"kind": "trace_review"}, {"path": "private"}, {"comment": "private"},
    {"eligible_for_evolver": 0}, {"schema_version": True}, {"generator": "private"},
    {"allowed_use": "train"}, {"reads": True}, {"reads": -1}, {"finds": float("nan")},
    {"reads": float("inf")}, {"reads": 1.0}, {"attempts": 1}, {"attempts_with_citations": 1},
    {"final_recorded": 1}, {"final_recorded": True}, {"unresolved_citations": 1},
    {"outcomes": []}, {"outcomes": {"unexpected": 1}, "attempts": 1},
    {"outcomes": {"pending": 0}}, {"outcomes": {"rejected": True}, "attempts": 1},
    {"outcomes": {"accepted": 1}, "attempts": 1, "attempts_with_citations": 1},
])
def test_reject_invalid_counts_without_echoing_paths_or_content(tmp_path, capsys, changes):
    good = _write(tmp_path / "private-good", _counts())
    bad = _write(tmp_path / "private-bad", {**_counts(), **changes})
    assert main([good, bad]) == 2
    out, err = capsys.readouterr()
    assert not out and err and "private" not in err and str(tmp_path) not in err


def test_reject_missing_duplicate_or_aliased_files_and_duplicate_keys(tmp_path, capsys):
    path = _write(tmp_path / "private", _counts())
    folder = tmp_path / "folder"
    folder.mkdir()
    for args in ([], [folder], [folder / "missing"], [path, folder / ".." / path.name]):
        assert main(args) == 2
    raw = path.read_text()
    for text in (raw[:-1] + ', "finds": 0}', raw + " private", "[]", "{}"):
        path.write_text(text, encoding="utf-8")
        assert main([path]) == 2
    out, err = capsys.readouterr()
    assert not out and "private" not in err


def test_reject_links_to_feedback(tmp_path):
    original = _write(tmp_path / "data", _counts())
    link = tmp_path / "alias"
    try:
        link.symlink_to(original)
    except OSError:
        pytest.skip("File symlinks unavailable")
    with pytest.raises(ValueError):
        summarize([link])


def test_repeated_reads_and_reused_skills_count_once_per_verified_find_hit(tmp_path):
    item = {"ref": "skill", "revision": "one", "delivered": True}
    find = {"entrypoint": "find", "state": "verified", "items": [item], "context_id": "q1"}
    read = {"entrypoint": "read", "state": "verified", "items": [item],
            "search_context_id": "q1", "context_id": "read-1"}
    step = {"decision": {"outcome": "adopted"}, "knowledge_refs": ["skill"],
            "context_ids": ["read-1", "read-2"]}
    doc = counters({
        "retrievals": [find, {**find, "context_id": "q2"}, read,
                       {**read, "context_id": "read-2"},
                       {**read, "search_context_id": "q2", "context_id": "read-3",
                        "items": [{**item, "revision": "other"}]}],
        "iterations": [step, step],
    })
    result = summarize([_write(tmp_path / "counts.json", doc)])
    assert result["attempts"] == result["hits"] == 2
    assert result["hit_delivery_rate"] == 0.5
    assert result["delivered_hit_citation_rate"] == 1.0
    assert result["adopted_hits"] == 1
    with pytest.raises(ValueError):
        summarize([_write(tmp_path / "wrong.json", {**doc, "adopted_hits": 2})])
