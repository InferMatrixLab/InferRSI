"""The same machine-readable maintenance entry point serves local and hosted checks."""

import json
from pathlib import Path

import pytest

from tests.knowledge.test_eligibility import NOW
from tests.knowledge.test_lifecycle_inputs import commit, git, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tests.knowledge.test_record_contract import DEADLINE, action, edge, key, record
from tools.knowledge import check_knowledge_lifecycle as command
from tools.knowledge.check_knowledge_lifecycle import main
from tools.knowledge.lifecycle_capacity import LIMITS
from tools.knowledge.lifecycle_inputs import (
    DATA,
    INVENTORIES,
    RECORDS,
    Incomplete,
    ParentMismatch,
)
from tools.knowledge.lifecycle_records import Records
from tools.knowledge.lifecycle_release import Release


def author(row):
    put(RECORDS + row["id"] + ".json", row)


@pytest.fixture
def source(repo, monkeypatch):
    def rebuild(tree):
        records = Records.load(tree)
        pins = {ref: {"revision": "a", "path": "composition.json"} for ref in records.rows}
        return Release(tree.revision, pins, records, {"bytes": 100}, {})

    monkeypatch.setattr(Release, "load", rebuild)
    put(INVENTORIES[0], {"version": 1, "bundles": {}})
    row = record()
    row["claims"][0]["review"].update(evidence="source", recheck_by=DEADLINE)
    row["recommendations"] = [action(edge(row))]
    author(row)
    return row


def check(capsys, head, *args, expected=0):
    code = main(["--head", head, "--as-of", DEADLINE, *args])
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert code == expected, report.get("error")
    assert report["status"] in err
    if "revisions" in report:
        assert len(err.splitlines()) == 1
    return report


@pytest.mark.parametrize("event,actual", [
    ("XH", "BH"), ("BX", "BH"), ("HB", "BH"), ("XB", "BH"),
    ("BH", "B"), ("BH", ""), ("BH", "BHX"),
])
def test_parent_mismatch_explains_only_the_missing_comparison(repo, capsys, event, actual):
    base = commit()
    ids = {"B": base, "H": commit(base, message="head"), "X": commit(base, message="other")}
    parents = [ids[key] for key in actual]
    candidate = commit(*parents, message="candidate")
    git("update-ref", "HEAD", candidate)
    base, head = (ids[key] for key in event)

    assert main(["--head", head, "--base", base, "--as-of", DEADLINE]) == 3
    out, err = capsys.readouterr()
    expected = {"schema_version": 1, "as_of": DEADLINE, "status": "incomplete",
                "error": "candidate must have the ordered event parents"}
    assert out == json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n"
    shown = ",".join(parents[:2]) + (",..." if len(parents) > 2 else "")
    assert err.splitlines() == [
        f"Knowledge lifecycle comparison not run. candidate={candidate} "
        f"expected_parents=[{base},{head}] actual_count={len(parents)} actual_parents=[{shown}]",
        "Knowledge lifecycle incomplete {}",
    ]


def test_invalid_event_gets_no_parent_diagnostic(repo, capsys):
    head = commit()
    assert main(["--head", head, "--base", "not-an-object", "--as-of", DEADLINE]) == 3
    assert capsys.readouterr().err == "Knowledge lifecycle incomplete {}\n"


def test_parent_diagnostic_requires_full_oids_and_caps_the_parent_list():
    base, head, candidate = ("a" * 64, "b" * 64, "c" * 64)
    parents = ["d" * 64, "e" * 64, "f" * 64]
    detail = ParentMismatch(base, head, candidate, parents).diagnostic
    assert detail.endswith(f"actual_count=3 actual_parents=[{parents[0]},{parents[1]},...]")
    assert ParentMismatch(base, head, candidate[:12], parents).diagnostic is None
    assert ParentMismatch(base, head, candidate, [*parents, "not-an-oid"]).diagnostic is None


def test_scheduled_reports_are_repeatable_bound_to_one_snapshot_and_read_only(source, capsys):
    head = commit()
    put("events.json", {"revision": head, "urls": [source["sources"][0]["url"]]})
    put("retire.json", {"revision": head, "targets": [edge(source)]})
    args = ("--events", "events.json", "--retire", "retire.json")
    original = git("status", "--porcelain")
    report = check(capsys, head, *args, expected=3)
    assert report == check(capsys, head, *args, expected=3)
    assert git("status", "--porcelain") == original
    assert report["status"] == "incomplete"  # fixed fixture anchor absent in this tiny repo
    assert report["capacity"]["unknown"] == ["fixtures"]
    assert report["revisions"] == {"head": head} and report["proposal"] is None
    assert report["removals"] is None
    assert report["impact"] is None
    assert report["trials"]["authored"] == {"groups": [], "unconfirmed": []}
    assert report["preview"]["blocked_by"][0]["from"] == edge(source, "audit")
    assert report["summary"]["authored_review"] == report["summary"]["pinned_review"] == 2
    assert report["summary"]["granted"] == 1
    ref = key(source)[0]
    assert report["authored"][ref]["items"][0]["reasons"] == ["expired", "upstream_change"]
    assert report["pinned"] == report["authored"]
    assert report["reconciliation"][ref]["author"] == "matches_pin"
    assert "The cache is sharded." not in json.dumps(report)
    put("events.json", {"revision": "0" * 40, "urls": []})
    assert check(capsys, head, *args, expected=2)["status"] == "invalid"
    assert check(capsys, head, "--decisions", "retire.json", expected=2)["status"] == "invalid"


def test_pr_separates_proposal_from_deployment_and_preserves_unrelated_findings(source, capsys):
    fork = commit()
    put("tests/feedback.log", b"raw")
    head = commit(fork)
    Path("tests/feedback.log").unlink()
    put("trace/evidence/base/index.md", b"base only")
    put(INVENTORIES[0], {"version": 1, "bundles": {"base": {"manifests": []}}})
    base = commit(fork)
    put("tests/feedback.log", b"raw")
    put("src/inferrsi/knowledge/data/policy.md", b"merge only")
    merge = commit(base, head)
    git("update-ref", "HEAD", merge)
    report = check(capsys, head, "--base", base, expected=3)
    assert report["proposal"]["review"] == {"tests/feedback.log": ["raw_material"]}
    assert report["capacity"]["buckets"]["evidence"]["delta"] == 0
    assert report["capacity"]["buckets"]["source"]["delta"] == 10
    assert report["revisions"]["fork"] == fork and report["generation"] == merge
    assert report["previous_generation"] == base and report["removals"]["installed_delta"] == 0
    assert report["impact"] == {"pinned": [], "authored": []}
    source["claims"][0]["review"].update(evidence="measurement")
    author(source)
    git("update-ref", "HEAD", commit(base, head))
    changed = check(capsys, head, "--base", base, expected=3)
    for scope in ("authored", "pinned"):
        assert changed["summary"][scope + "_impact_review"] == 1
        assert changed["summary"][scope + "_trial_review"] == 1
    assert changed["impact"]["pinned"][0]["consumers"] == [edge(source, "audit")]
    assert changed["trials"]["authored"]["unconfirmed"][0]["id"] == "kv"
    assert check(capsys, base, "--base", head, expected=3)["status"] == "incomplete"
    # Dropping an edge while its action stays active fails even if each snapshot builds.
    source["recommendations"][0].update(requires=[], evidence_refs=["source"])
    author(source)
    git("update-ref", "HEAD", commit(base, head))
    failed = check(capsys, head, "--base", base, expected=2)
    assert "unreviewed dependency" in failed["error"]


def test_moved_main_compares_the_checked_out_parent(source, capsys):
    event = commit()
    put("tests/feedback.log", b"raw")
    head = commit(event)
    Path("tests/feedback.log").unlink()
    put(DATA + "main-only.json", b"12345")
    advanced = commit(event)
    put("tests/feedback.log", b"raw")
    put("src/inferrsi/knowledge/data/policy.md", b"merge only")
    merge = commit(advanced, head)
    git("update-ref", "HEAD", merge)
    report = check(capsys, head, "--base", event, expected=3)
    assert report["revisions"] == {
        "base": advanced, "event_base": event, "head": head, "fork": event, "candidate": merge,
    }
    assert report["previous_generation"] == advanced and report["generation"] == merge
    assert report["proposal"]["review"] == {"tests/feedback.log": ["raw_material"]}
    assert report["capacity"]["buckets"]["source"]["delta"] == 10
    assert report["capacity"]["buckets"]["evidence"]["delta"] == 0
    stale = commit(event, head)
    git("update-ref", "HEAD", stale)
    assert main(["--head", head, "--base", advanced, "--as-of", DEADLINE]) == 3
    out, err = capsys.readouterr()
    body = json.loads(out)
    assert body["status"] == "incomplete" and "revisions" not in body
    assert err.splitlines()[0] == (
        f"Knowledge lifecycle comparison not run. candidate={stale} "
        f"expected_parents=[{advanced},{head}] actual_count=2 "
        f"actual_parents=[{event},{head}]"
    )


def test_missing_release_does_not_give_a_clean_bill_of_health(source, capsys, monkeypatch):
    def unavailable(tree):
        raise Incomplete("missing source")

    monkeypatch.setattr(Release, "load", unavailable)
    report = check(capsys, commit(), expected=3)
    assert report["status"] == "incomplete" and "missing source" in report["error"]
    assert report["authored"][key(source)[0]]["items"][0]["reasons"] == ["expired"]
    assert "capacity" not in report and "generation" not in report


def test_bad_time_or_fake_head_never_downgrades_to_working_tree(source, capsys):
    assert check(capsys, "HEAD", expected=3)["status"] == "incomplete"
    assert check(capsys, commit(), "--as-of", "2026-01-01", expected=2)["status"] == "invalid"


@pytest.fixture
def anchored_head(source, monkeypatch):
    head = commit()
    anchor = command.Tree.load(head)
    original = command.Tree.load
    monkeypatch.setattr(command.Tree, "load", staticmethod(
        lambda rev: command.Tree(rev, anchor.files) if rev == command.BASELINE else original(rev)
    ))
    return head


def test_budget_overage_alone_requires_review(anchored_head, capsys, monkeypatch):
    args = ("--as-of", "2025-02-14T00:00:00Z")
    monkeypatch.setitem(LIMITS, "installed", 100)
    clean = check(capsys, anchored_head, *args)
    assert clean["status"] == "checked" and clean["summary"]["authored_review"] == 0
    monkeypatch.setitem(LIMITS, "installed", 99)
    over = check(capsys, anchored_head, *args)
    assert over["summary"] == dict(clean["summary"], budget_over=["installed"])
    assert over["status"] == "review"


def test_unmatched_event_cannot_silently_renew_a_source(source, anchored_head, capsys):
    head = anchored_head
    exact = source["sources"][0]["url"]
    url = exact + "/private-example#L1-L3"
    put("events.json", {"revision": head, "urls": [url, url]})
    # No other finding requires review before the deadline.
    code = main(["--head", head, "--as-of", "2025-02-14T00:00:00Z", "--events", "events.json"])
    out, err = capsys.readouterr()
    assert code == 0 and "private-example" not in out + err
    report = json.loads(out)
    assert report["status"] == "review"
    assert report["summary"]["unmatched_events"] == report["unmatched_events"] == 1
    assert report["authored"][key(source)[0]]["items"][0]["reasons"] == []


@pytest.mark.parametrize("bad", [
    None, {}, 42, "", "http://example.org/hidden", "https://hidden@example.org/a",
    "https://example.org/a?token=hidden", "https://example.org/hidden\n",
    r"https://example.org\hidden", "https://example.org/#key=hidden",
    "https://example.org:8443/hidden", "https:///hidden",
])
def test_invalid_event_is_rejected_without_echoing_dispatch_input(bad, anchored_head, capsys):
    put("events.json", {"revision": anchored_head, "urls": ["https://example.org/hidden", bad]})
    code = main(["--head", anchored_head, "--as-of", DEADLINE, "--events", "events.json"])
    out, err = capsys.readouterr()
    assert code == 2 and json.loads(out)["status"] == "invalid"
    assert "hidden" not in out + err


@pytest.mark.parametrize("existing", [True, False])
def test_submission_requires_applicability_but_unchanged_legacy_only_warns(source, existing):
    from tools.knowledge.lifecycle_inputs import Tree
    from tools.knowledge.lifecycle_submission import proposal

    if not existing:
        Path(RECORDS + source["id"] + ".json").unlink()
    fork = commit()
    before = Tree.load(fork)
    if existing:
        report = Records.load(before).inventory(NOW)
        assert report[key(source)[0]]["scope_warnings"] == ["legacy_applicability"]
        proposal(before, before)
    source["summary"] = "Changed summary"
    author(source)
    with pytest.raises(ValueError, match="new or modified Record requires scope_review"):
        proposal(before, Tree.load(commit(fork)))
