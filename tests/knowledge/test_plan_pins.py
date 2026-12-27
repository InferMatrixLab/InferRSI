"""Mechanical pin planning re-pins provable origins and stops on manual spans."""

import hashlib
import json
from pathlib import Path

from inferrsi.knowledge.atomic.json import member_spans
from tests.knowledge.test_lifecycle_inputs import commit, git, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tools.knowledge.plan_pins import REPOSITORY, plan

ATOMS = "src/inferrsi/knowledge/atoms/"
COMPOSITIONS = "src/inferrsi/knowledge/compositions/"
SOURCE = "src/inferrsi/knowledge/data/skill_library/sample/data.json"
OLD = b'{"a": 1, "b": 2}\n'
NEW = b'{"a": 1, "extra": 0, "b": 3}\n'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def atom_descriptor(commit_sha, raw, *, start=0, end=None):
    end = len(raw) if end is None else end
    span_digest = digest(raw[start:end])
    metadata = {
        "id": "sample", "kind": "knowledge", "entrypoint": "body.md",
        "state": "candidate", "applicability": {}, "limitations": [],
        "sources": [{
            "type": "git", "repo": REPOSITORY, "commit": commit_sha,
            "path": SOURCE, "sha256": digest(raw),
        }],
        "attribution": "Synthetic planner fixture",
        "atom": {
            "layer": "L3", "when": {}, "license": "Apache-2.0",
            "permissions": {"read": True, "retain": True, "redistribute": True},
            "source_span": {
                "source_index": 0, "path": SOURCE, "byte_range": [start, end],
                "sha256": span_digest,
            },
        },
    }
    document = {"metadata": metadata, "content": {"body.md": {"source_span": True}}}
    if (start, end) == (0, len(raw)):
        span = member_spans(raw)["/b"]
        document["parts"] = {
            "second": {
                "pointers": ["/b"], "layer": "L1",
                "byte_range": [span.start, span.end],
                "sha256": digest(raw[span.start:span.end]),
            },
        }
    return document


def composition_descriptor(commit_sha, raw):
    return {
        "metadata": {
            "id": "sample-use", "kind": "knowledge", "state": "candidate",
            "applicability": {}, "limitations": [], "attribution": "fixture",
            "sources": [{
                "type": "git", "repo": REPOSITORY, "commit": commit_sha,
                "path": SOURCE, "sha256": digest(raw),
            }],
            "composition": {
                "when": {}, "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "nodes": {
                    "original": {"ref": "package:sample", "revision": "sha256:" + "0" * 64},
                    "second": {"ref": "package:sample.second", "revision": "sha256:" + "0" * 64},
                },
                "routes": {"second": {"layer": "L1", "required": ["second"]}},
            },
        },
    }


def setup_repo():
    put(SOURCE, OLD)
    origin = commit()
    put(ATOMS + "sample.json", atom_descriptor(origin, OLD))
    put(COMPOSITIONS + "sample-use.json", composition_descriptor(origin, OLD))
    base = commit(origin)
    put(SOURCE, NEW)
    head = commit(base)
    return origin, base, head


def test_plan_repins_full_origin_parts_and_composition_pins(repo):
    origin, base, head = setup_repo()
    report = plan(head)
    assert report["status"] == "planned" and report["blocked"] == []
    assert report["grant_modified"] is False
    change, = report["atom_changes"]
    assert change["path"] == ATOMS + "sample.json"
    assert change["source"]["commit"] == {"before": origin, "after": head}
    assert change["source"]["sha256"] == {"before": digest(OLD), "after": digest(NEW)}
    assert change["span"]["byte_range"] == {"before": [0, len(OLD)], "after": [0, len(NEW)]}
    assert change["parts"]["second"]["byte_range"]["after"] == [
        member_spans(NEW)["/b"].start, member_spans(NEW)["/b"].end,
    ]
    comp, = report["composition_changes"]
    assert comp["path"] == COMPOSITIONS + "sample-use.json"
    assert comp["sources"]["0"]["commit"] == {"before": origin, "after": head}
    assert set(comp["nodes"]) == {"original", "second"}
    assert comp["revision"].startswith("sha256:")


def test_apply_writes_descriptors_and_rerun_is_empty(repo):
    origin, base, head = setup_repo()
    git("update-ref", "HEAD", head)
    reported = plan(head, apply=True)
    assert reported["applied"] is True
    descriptor = json.loads(Path(ATOMS + "sample.json").read_text(encoding="utf-8"))
    span = descriptor["metadata"]["atom"]["source_span"]
    assert descriptor["metadata"]["sources"][0]["commit"] == head
    assert span["byte_range"] == [0, len(NEW)] and span["sha256"] == digest(NEW)
    assert json.loads(Path(COMPOSITIONS + "sample-use.json").read_text())[
        "metadata"
    ]["composition"]["nodes"]["original"]["revision"] == reported["atom_changes"][0]["revision"]
    applied = commit(head)
    assert plan(applied)["status"] == "empty"


def test_excerpt_atom_is_blocked_with_candidate_ranges(repo):
    put(SOURCE, b"prefix old fragment suffix\n")
    origin = commit()
    put(ATOMS + "fragment.json", atom_descriptor(origin, b"prefix old fragment suffix\n",
                                                 start=7, end=19))
    head_base = commit(origin)
    put(SOURCE, b"prefix old fragment suffix extended\n")
    head = commit(head_base)
    report = plan(head)
    assert report["status"] == "blocked" and report["blocked"][0]["reason"] == (
        "excerpt_requires_manual_relocation"
    )
    assert report["blocked"][0]["candidates"] == [[7, 19]]


def test_missing_part_pointer_blocks_apply(repo):
    put(SOURCE, OLD)
    origin = commit()
    descriptor = atom_descriptor(origin, OLD)
    put(ATOMS + "sample.json", descriptor)
    base = commit(origin)
    put(SOURCE, b'{"a": 1}\n')
    head = commit(base)
    report = plan(head)
    assert report["status"] == "blocked"
    assert report["blocked"][0]["reason"] == "part_relocation_failed"
    original = Path(ATOMS + "sample.json").read_bytes()
    assert plan(head, apply=True)["status"] == "blocked"
    assert Path(ATOMS + "sample.json").read_bytes() == original
