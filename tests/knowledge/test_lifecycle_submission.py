"""The same proposal has the same review requirements whatever client submitted it."""

import json
from pathlib import Path

import pytest

from tests.knowledge.test_lifecycle_inputs import commit, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tests.repository.test_optimization_records import (
    FACTS,
    export_for_record,
    make_campaign_trace,
)
from tools.evidence import optimization_records
from tools.knowledge.lifecycle_inputs import DATA, INVENTORIES, Tree
from tools.knowledge.lifecycle_submission import proposal

OBJECT = "trace/evidence/history"
TRIALS = OBJECT + "/results/trials.jsonl"
LINK = "https://github.com/InferMatrixLab/InferRSI/issues/1237#issuecomment-7538208273"


def decision(before, after, **changes):
    entry = {"purpose": "archive", "object": OBJECT, "decision": LINK,
             "files": [TRIALS], "trials": ["a", "b"]}
    return {"fork": before.revision, "head": after.revision, "scopes": [{**entry, **changes}]}


def change():
    put("README.md", b"old")
    before = Tree.load(commit())
    put(TRIALS, b'{"observation_id":"a"}\n{"observation_id":"b"}\n')
    return before, Tree.load(commit(before.revision))


def test_archive_scope_is_exact_per_trial_path_and_immutable_head(repo):
    before, after = change()
    report = proposal(before, after)
    assert report["evidence_paths"] == [TRIALS] and not report["ordinary"]
    assert report["review"] == {TRIALS: ["separate_authorization"]}
    scopes = decision(before, after)
    reviewed = proposal(before, after, scopes)
    assert reviewed == proposal(before, after, scopes)
    assert not reviewed["ordinary"] and not reviewed["review"]
    assert reviewed["scope_matches"][0]["decision"] == LINK
    assert "approved" not in reviewed
    put(OBJECT + "/results/raw.tar.gz", b"also added")
    mixed = Tree.load(commit(before.revision))
    with pytest.raises(ValueError, match="revision"):
        proposal(before, mixed, scopes)
    report = proposal(before, mixed, decision(before, mixed))
    assert list(report["review"]) == [OBJECT + "/results/raw.tar.gz"]


@pytest.mark.parametrize("changes", [
    {"trials": ["a"]}, {"trials": ["a", "a", "b"]}, {"files": [OBJECT + "/*"]},
    {"decision": ""}, {"object": "trace/evidence/hist"}, {"purpose": "feedback"},
    {"purpose": "attribution"}, {"purpose": "ordinary"}, {"files": [TRIALS, TRIALS]},
])
def test_mismatched_decisions_do_not_exempt_files(repo, changes):
    before, after = change()
    with pytest.raises(ValueError):
        proposal(before, after, decision(before, after, **changes))


def test_relocation_preserves_review_and_copy_detection_across_git_trees(repo):
    old = "evidence/history/results/trials.jsonl"
    payload = b'{"id":"a"}\n{"id":"b"}\n'
    put(old, payload)
    before = Tree.load(commit())
    Path("trace").mkdir()
    Path("evidence").rename("trace/evidence")
    moved = Tree.load(commit(before.revision))
    report = proposal(before, moved)
    assert report["evidence_paths"] == [old, TRIALS]
    assert report["review"] == {path: ["separate_authorization"] for path in (old, TRIALS)}
    assert not report["ordinary"]
    put(TRIALS, payload.replace(b'"b"', b'"x"'))
    put("trace/other/copy.dat", payload)
    changed = Tree.load(commit(before.revision))
    assert proposal(before, changed)["review"]["trace/other/copy.dat"] == ["evidence_copy"]
    with pytest.raises(ValueError, match="trials"):
        proposal(before, changed, decision(before, changed))
    put(old, payload)
    mixed = Tree.load(commit(changed.revision))
    with pytest.raises(ValueError, match="ambiguous evidence roots"):
        proposal(before, mixed)
    with pytest.raises(ValueError, match="ambiguous evidence roots"):
        proposal(mixed, changed)


def test_removing_or_copying_inputs_outside_evidence_is_visible(repo):
    put(TRIALS, b"original bytes")
    before = Tree.load(commit())
    Path(TRIALS).unlink()
    put("tests/testcase.dat", b"original bytes")
    put(DATA + "sidecar.bin", b"PK\x03\x04contents")
    put("elsewhere/run.jsonl", b"trace")
    put(INVENTORIES[0], {})
    after = Tree.load(commit(before.revision))
    report = proposal(before, after)
    assert not report["ordinary"]
    assert report["review"][TRIALS] == ["separate_authorization"]
    assert "evidence_copy" in report["review"]["tests/testcase.dat"]
    assert "raw_material" in report["review"][DATA + "sidecar.bin"]
    assert "raw_material" in report["review"]["elsewhere/run.jsonl"]
    assert "managed_inventory" in report["review"][INVENTORIES[0]]
    assert TRIALS not in proposal(after, after)["review"]


def test_ordinary_change_and_optional_round_attribution_are_separate(repo):
    put("README.md", b"old")
    before = Tree.load(commit())
    put(DATA + "method.md", b"reference only")
    plain = Tree.load(commit(before.revision))
    assert proposal(before, plain)["ordinary"]
    name = OBJECT + "/search/round-3.json"
    export = {"schema_version": 2, "campaign_id": "history", "round": 3,
              "trace": {"lines": [1, 2], "archive": True}}
    put(name, export)
    head = Tree.load(commit(before.revision))
    scope = decision(before, head, purpose="attribution", trials=["3"], files=[name])
    result = proposal(before, head, scope)
    assert not result["ordinary"] and not result["review"]
    scope["scopes"][0]["trials"] = ["4"]
    with pytest.raises(ValueError):
        proposal(before, head, scope)
    assert json.loads(Path(name).read_bytes()) == export
    for mismatch in ({"round": 2}, {"campaign_id": "elsewhere"}, {"schema_version": 1},
                     {"trace": {"path": "raw.jsonl"}}):
        put(name, {**export, **mismatch})
        bad = Tree.load(commit(before.revision))
        with pytest.raises(ValueError, match="round export"):
            proposal(before, bad, decision(before, bad, purpose="attribution",
                                           trials=["3"], files=[name]))


@pytest.mark.parametrize(("rows", "trials"), [
    ([{"id": "a"}, {"id": "b"}], ["a", "b"]),
    ([{"trial_id": "x"}], ["x"]),
    ([{"source_result": "s", "attempt": "initialization"},
      {"source_result": "s", "attempt": "repeat"}],
     ["results/trials.jsonl#L1", "results/trials.jsonl#L2"]),
])
def test_historical_trial_indexes_are_bound_to_all_rows(repo, rows, trials):
    put("README.md", b"old")
    before = Tree.load(commit())
    put(TRIALS, b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    after = Tree.load(commit(before.revision))
    assert not proposal(before, after, decision(before, after, trials=trials))["review"]
    with pytest.raises(ValueError, match="trials"):
        proposal(before, after, decision(before, after, trials=["different"]))


def test_renamed_payloads_are_reported_outside_the_evidence_directory(repo):
    put("README.md", b"old")
    before = Tree.load(commit())
    put(DATA + "hidden.md", b"PK\x03\x04archive")
    put("elsewhere/data", b'{"trial_id":"a"}\n{"trial_id":"b"}\n')
    put("tests/helper.txt", {"type": "session_meta", "payload": {"id": "example"}})
    put("tests/test_x.py", b'row = {"trial_id": "synthetic"}')
    after = Tree.load(commit(before.revision))
    report = proposal(before, after)
    assert not report["ordinary"]
    assert report["review"] == {
        DATA + "hidden.md": ["raw_material"],
        "elsewhere/data": ["raw_material"],
        "tests/helper.txt": ["raw_material"],
    }


def test_feedback_must_still_pass_the_existing_redacted_record_validator(repo, tmp_path):
    # The raw delivery remains outside the proposal.
    Path(".gitignore").write_text("private/\n", encoding="utf-8")
    before = Tree.load(commit())
    private = tmp_path / "private"
    private.mkdir()
    root = Path("trace/evidence/records")
    root.mkdir(parents=True)
    prepared = optimization_records.prepare_record(export_for_record(private), root, facts=FACTS)
    after = Tree.load(commit(before.revision))
    files = sorted(p for p in after.files if p.startswith("trace/evidence/"))
    scope = dict(purpose="feedback", object=(root / prepared.name).as_posix(),
                 trials=[prepared.name], files=files)
    checked = proposal(before, after, decision(before, after, **scope))
    assert not checked["review"] and not checked["ordinary"]
    put(scope["object"] + "/trace/01-execution.json", {})
    damaged = Tree.load(commit(before.revision))
    with pytest.raises(ValueError):
        proposal(before, damaged, decision(before, damaged, **scope))


@pytest.mark.parametrize("prefix", ["evidence", "trace/evidence"])
def test_feedback_record_scope_accepts_campaign_trace_record(repo, prefix):
    put("README.md", b"old")
    before = Tree.load(commit())
    root = Path(prefix) / "records"
    root.mkdir(parents=True)
    prepared = make_campaign_trace(root)
    after = Tree.load(commit(before.revision))
    files = sorted(p for p in after.files if p.startswith(prefix + "/"))
    scope = dict(purpose="feedback", object=(root / prepared.name).as_posix(),
                 trials=[prepared.name], files=files)
    checked = proposal(before, after, decision(before, after, **scope))
    assert not checked["review"] and not checked["ordinary"]
