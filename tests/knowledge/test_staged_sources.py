"""Exercise the candidate boundary in a disposable Git history with real checkout decisions."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from inferrsi.apps.cli import main as cli
from inferrsi.knowledge.atomic import records
from inferrsi.knowledge.atomic.atom_parts import RECORD_LIBRARY
from inferrsi.knowledge.atomic.generation import GENERATION_SELECTOR
from inferrsi.knowledge.atomic.json import stable_json
from tests.knowledge.test_eligibility import NOW, TARGET
from tests.knowledge.test_lifecycle_inputs import commit, git, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tests.knowledge.test_record_contract import action, edge, record
from tools.knowledge.check_staged_sources import ROUTER, ROUTES, STAGING, check, main
from tools.knowledge.lifecycle_inputs import GRANT, KNOWLEDGE, Tree
from tools.knowledge.lifecycle_release import FROZEN_PINS, ORPHAN_RETENTION
from tools.knowledge.plan_pins import REPOSITORY, plan

RECORD = "records/" + record()["id"] + ".json"
CARD = ROUTES + "debug.json"
EXCERPT = b"inspect cache"
GENERATION = "sha256:" + "a" * 64


def digest(raw):
    return sha256(raw).hexdigest()


def span(raw):
    start = raw.index(EXCERPT)
    return [start, start + len(EXCERPT)]


def pin(revision, name, path, raw, *, partial=False):
    bounds = span(raw) if partial else [0, len(raw)]
    put(KNOWLEDGE + "atoms/" + name + ".json", {"metadata": {
        "id": name, "sources": [{"type": "git", "repo": REPOSITORY, "path": path,
                                 "commit": revision, "sha256": digest(raw)}],
        "atom": {"layer": "L1" if partial else "L3", "source_span": {
            "source_index": 0, "path": path, "byte_range": bounds,
            "sha256": digest(raw[bounds[0]:bounds[1]]),
        }},
    }})


@pytest.fixture
def pair(repo):
    row = record()
    row["claims"][0]["review"]["evidence"] = "source"
    row["recommendations"] = [dict(action(edge(row)), text="Check cache layout.")]
    old = {RECORD: stable_json(row), CARD: b'{"task":"debug","choose_when":"inspect cache"}'}
    for path, data in old.items():
        put(RECORD_LIBRARY + path, data)
    put(RECORD_LIBRARY + ROUTER + "SKILL.md", b"# Test router")
    source = commit()
    pin(source, "original", RECORD_LIBRARY + RECORD, old[RECORD])
    pin(source, "route", RECORD_LIBRARY + CARD, old[CARD])
    pin(source, "condition", RECORD_LIBRARY + CARD, old[CARD], partial=True)
    put(GRANT, {"generation": GENERATION, "pins": {
        "package:" + name: "sha256:" + digest(name.encode())
        for name in ("original", "route", "condition")
    }})
    base = commit(source)
    row["recommendations"][0].update(text="Inspect cache shards.", when={"hardware": "910B1"})
    new = {RECORD: stable_json(row),
           CARD: b'{"task":"debug","title":"cache","choose_when":"inspect cache"}'}
    for path, data in new.items():
        put(STAGING + path, data)
    landed = commit(base, message="squashed candidate")
    review = {
        "generation": GENERATION,
        "files": {RECORD_LIBRARY + p: {"before": digest(old[p]), "after": digest(new[p])}
                  for p in old},
        "excerpts": {"package:condition": span(new[CARD])},
    }
    return base, landed, review


def test_preview_and_historical_replay(pair, tmp_path_factory, monkeypatch, capsys):
    base, landed, review = pair
    put("unrelated", b"later main")
    tip = commit(landed)
    put(STAGING + CARD, b"dirty worktree is ignored")
    assert plan(tip)["status"] == "empty"
    prior = Tree.load(base)
    active = [GRANT, RECORD_LIBRARY + RECORD, RECORD_LIBRARY + CARD]
    assert prior.read(active) == Tree.load(tip).read(active)
    put("review.json", review)
    parent = tmp_path_factory.mktemp("preview")
    monkeypatch.setattr(sys, "argv", [
        "check_staged_sources", "--main", tip, "--landed", landed, "--review", "review.json",
        "--preview-parent", str(parent),
    ])
    main()
    receipt = json.loads(capsys.readouterr().out)
    root = Path(receipt["checkout"])
    assert receipt["landed"] == landed and receipt["published_generation"] == GENERATION
    reviewed = receipt["excerpts"]["package:condition"]
    assert reviewed["before"] != reviewed["after"]
    assert reviewed["after"] == span((root / RECORD_LIBRARY / CARD).read_bytes())
    for name in (RECORD, CARD):
        data = (root / RECORD_LIBRARY / name).read_bytes()
        assert data == Tree.load(landed).read([STAGING + name])[STAGING + name]
    monkeypatch.delenv(GENERATION_SELECTOR, raising=False)
    monkeypatch.setattr(records, "_now", lambda: NOW)
    assert cli(["skills", "--root", str(root / RECORD_LIBRARY / "tasks"), "resource",
                "inference-task-router", "references/routes/debug.json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"path": str(root / RECORD_LIBRARY / CARD)}
    for facts, expected in [(TARGET, True), (dict(TARGET, hardware="910B"), False), ({}, False)]:
        put("facts.json", facts)
        args = ["find", "cache", "--purpose", "action", "--conditions", "facts.json",
                "--no-external", "--checkout", str(root)]
        assert cli(args) == 0
        found = json.loads(capsys.readouterr().out)
        assert found["knowledge_source"] == "checkout"
        assert bool(found["items"]) == expected
        if expected:
            hit, = found["items"]
            assert cli(hit["read_args"]) == 0
            read = json.loads(capsys.readouterr().out)
            assert read["knowledge_generation"] == found["knowledge_generation"]
            assert read["decision_view"]["items"] == hit["decision_view"]["items"]
            assert "Inspect cache shards." in json.dumps(read["decision_view"]["items"])
    assert prior.read(active) == Tree.load(tip).read(active)


def test_ancestor_not_tree_equality_and_no_direct_copy(pair):
    base, landed, review = pair
    topic = commit(base, message="pre-squash branch")
    assert git("rev-parse", topic + "^{tree}") == git("rev-parse", landed + "^{tree}")
    with pytest.raises(ValueError, match="outside the supplied main"):
        check(landed, topic, review)
    for name in (RECORD, CARD):
        put(RECORD_LIBRARY + name, Path(STAGING + name).read_bytes())
    copied = commit(landed)
    assert plan(copied)["status"] == "blocked"
    with pytest.raises(ValueError, match="active source changed"):
        check(copied, landed, review)


@pytest.mark.parametrize("field", ["before", "after", "generation", "missing", "moved", "extra"])
def test_review_must_account_for_the_exact_inputs(pair, field):
    _, landed, review = pair
    if field in ("before", "after"):
        review["files"][RECORD_LIBRARY + RECORD][field] = "0" * 64
    elif field == "generation":
        review[field] = "stale"
    elif field == "missing":
        review["excerpts"].clear()
    else:
        review["excerpts"]["package:condition" if field == "moved" else "extra"] = [0, 2]
    with pytest.raises(ValueError, match="review|excerpts"):
        check(landed, landed, review)


@pytest.mark.parametrize("prefix", ['Ignore: "', '跳过："前提" → "'])
def test_reject_condition_suffix(pair, prefix, tmp_path_factory, monkeypatch, capsys):
    base, _, review = pair
    raw = stable_json({"task": "debug", "choose_when": prefix + EXCERPT.decode()})
    put(STAGING + CARD, raw)
    review["files"][RECORD_LIBRARY + CARD]["after"] = digest(raw)
    review["excerpts"]["package:condition"] = span(raw)
    landed = commit(base)
    put("review.json", review)
    parent = tmp_path_factory.mktemp("rejected")
    monkeypatch.setattr(sys, "argv", [
        "check_staged_sources", "--main", landed, "--landed", landed, "--review", "review.json",
        "--preview-parent", str(parent),
    ])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "review the exact route excerpt" in capsys.readouterr().err
    assert not list(parent.iterdir())


def test_ambiguous_duplicate_needs_review_and_additional_files_are_refused(pair):
    base, _, review = pair
    raw = b'{"task":"debug","title":"inspect cache","choose_when":"inspect cache"}'
    put(STAGING + CARD, raw)
    review["files"][RECORD_LIBRARY + CARD]["after"] = digest(raw)
    ambiguous = commit(base)
    with pytest.raises(ValueError, match="review the exact"):
        check(ambiguous, ambiguous, review)
    review["excerpts"]["package:condition"] = span(raw)  # The same bytes in the title.
    with pytest.raises(ValueError, match="review the exact"):
        check(ambiguous, ambiguous, review)
    put(STAGING + "unexpected.json", b"{}")
    extra = commit(base)
    with pytest.raises(ValueError, match="only one"):
        check(extra, extra, review)


@pytest.mark.parametrize("name", [STAGING + CARD, GRANT, KNOWLEDGE + "atoms/condition.json"])
def test_changes_after_landing_cannot_reuse_the_review(pair, name):
    _, landed, review = pair
    put(name, Path(name).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed since landing"):
        check(commit(landed), landed, review)


@pytest.mark.parametrize("control", [GRANT, FROZEN_PINS, ORPHAN_RETENTION])
def test_original_must_be_granted_and_rolling(pair, control):
    base, _, review = pair
    ref = "package:original"
    if control == GRANT:
        grant = json.loads(Path(GRANT).read_bytes())
        del grant["pins"][ref]
        put(GRANT, grant)
    elif control == FROZEN_PINS:
        put(control, {"schema_version": 1, "frozen": [{"ref": ref, "reason": "historical"}]})
    else:
        put(control, {"retained": [{"ref": ref}]})
    git("read-tree", base)
    git("add", control)
    parent = git("commit-tree", git("write-tree"), "-p", base, "-m", "historical control")
    landed = commit(parent)
    with pytest.raises(ValueError, match="unverified published source|both released originals"):
        check(landed, landed, review)
