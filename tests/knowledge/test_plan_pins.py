"""Mechanical pin planning re-pins provable origins and stops on manual spans."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from inferrsi.knowledge.atomic.atom_parts import atom_material
from inferrsi.knowledge.atomic.build import _authored_inputs
from inferrsi.knowledge.atomic.json import member_spans
from inferrsi.knowledge.atomic.skill_directory import skill_spans
from tests.knowledge.test_lifecycle_inputs import commit, git, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tools.knowledge.lifecycle_release import FROZEN_PINS, ORPHAN_RETENTION
from tools.knowledge.plan_pins import REPOSITORY, plan

ATOMS = "src/inferrsi/knowledge/atoms/"
COMPOSITIONS = "src/inferrsi/knowledge/compositions/"
SOURCE = "src/inferrsi/knowledge/data/skill_library/sample/data.json"
SKILL_SOURCE = "src/inferrsi/knowledge/data/skill_library/sample-skill/SKILL.md"
EXTRA_SOURCE = (
    "src/inferrsi/knowledge/data/skill_library/sample-skill/references/extra.md"
)
SECOND_SOURCE = "src/inferrsi/knowledge/data/skill_library/second-skill/SKILL.md"
OLD = b'{"a": 1, "b": 2}\n'
NEW = b'{"a": 1, "extra": 0, "b": 3}\n'
SKILL_OLD = (
    b"---\nname: sample-skill\ndescription: Sample directory skill.\nmetadata:\n"
    b"  inferrsi: |\n    {\"status\": \"candidate\"}\n---\n# Sample skill\n\n"
    b"Read the extra file.\n"
)
SKILL_NEW = SKILL_OLD.replace(b"Read the extra file.", b"Read the updated extra file.")
EXTRA_OLD = b"old reference\n"
EXTRA_NEW = b"new reference\n"
SECOND_OLD = SKILL_OLD.replace(b"name: sample-skill", b"name: second-skill").replace(
    b'{"status": "candidate"}',
    b'{"status": "candidate", "references": ["../sample-skill/SKILL.md"]}',
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def atom_descriptor(commit_sha, raw, *, start=0, end=None, atom_id="sample", layer="L3"):
    end = len(raw) if end is None else end
    span_digest = digest(raw[start:end])
    metadata = {
        "id": atom_id, "kind": "knowledge", "entrypoint": "body.md",
        "state": "candidate", "applicability": {}, "limitations": [],
        "sources": [{
            "type": "git", "repo": REPOSITORY, "commit": commit_sha,
            "path": SOURCE, "sha256": digest(raw),
        }],
        "attribution": "Synthetic planner fixture",
        "atom": {
            "layer": layer, "when": {}, "license": "Apache-2.0",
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


def legacy_composition_descriptor(commit_sha, raw, alias_revision):
    return {
        "metadata": {
            "id": "sample-legacy-use", "kind": "knowledge", "state": "candidate",
            "applicability": {}, "limitations": [], "attribution": "fixture",
            "sources": [{
                "type": "git", "repo": REPOSITORY, "commit": commit_sha,
                "path": SOURCE, "sha256": digest(raw),
            }],
            "composition": {
                "when": {}, "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "nodes": {
                    "alias": {"ref": "package:sample-legacy", "revision": alias_revision},
                },
                "routes": {"alias": {"layer": "L3", "required": ["alias"]}},
            },
        },
        "legacy_package_resources": {
            "revision": "sha256:" + "1" * 64,
            "aliases": {"data/skill_library/sample/data.json": "alias"},
        },
    }


def revision_of(descriptor, origin):
    with TemporaryDirectory() as temporary:
        base = Path(temporary)
        atoms = base / "atoms"
        atoms.mkdir()
        (atoms / "atom.json").write_bytes(json.dumps(descriptor).encode())
        root = base / "root"
        path = root / SOURCE
        path.parent.mkdir(parents=True)
        path.write_bytes(OLD)
        for _stem, pin, _bundle, _register, _recipe in _authored_inputs(
            atoms, "atom", {}, {origin: root}
        ):
            return pin.revision
    raise AssertionError("atom revision missing")


def setup_repo():
    put(SOURCE, OLD)
    origin = commit()
    put(ATOMS + "sample.json", atom_descriptor(origin, OLD))
    put(COMPOSITIONS + "sample-use.json", composition_descriptor(origin, OLD))
    base = commit(origin)
    put(SOURCE, NEW)
    head = commit(base)
    return origin, base, head


def file_atom_descriptor(atom_id, source_path, raw, commit_sha, *, parts=None):
    return {
        "authority": "checkout",
        "metadata": {
            "id": atom_id, "kind": "knowledge", "entrypoint": "body.md",
            "state": "candidate", "applicability": {}, "limitations": [],
            "sources": [{
                "type": "git", "repo": REPOSITORY, "commit": commit_sha,
                "path": source_path, "sha256": digest(raw),
            }],
            "attribution": "Synthetic planner fixture",
            "atom": {
                "layer": "L3", "when": {}, "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "source_span": {
                    "source_index": 0, "path": source_path,
                    "byte_range": [0, len(raw)], "sha256": digest(raw),
                },
            },
        },
        "content": {"body.md": {"source_span": True}},
        **({"parts": parts} if parts else {}),
    }


def atom_revisions(descriptors, files, commit_sha):
    with TemporaryDirectory() as temporary:
        base = Path(temporary)
        atoms = base / "atoms"
        atoms.mkdir()
        root = base / "root"
        for descriptor in descriptors:
            name = descriptor["metadata"]["id"] + ".json"
            (atoms / name).write_bytes(json.dumps(descriptor).encode())
        for path, raw in files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        revisions = {}
        material = {}
        for _stem, pin, bundle, _register, _recipe in _authored_inputs(
            atoms, "atom", material, {commit_sha: root}
        ):
            revisions[pin.ref] = pin.revision
            material[pin] = atom_material(bundle, bundle.view())
        return revisions


def directory_composition_descriptor(commit_sha, raw, revisions):
    nodes = {
        "navigation": {
            "ref": "checkout:sample-skill.original.navigation",
            "revision": revisions["checkout:sample-skill.original.navigation"],
        },
        "decision": {
            "ref": "checkout:sample-skill.original.decision",
            "revision": revisions["checkout:sample-skill.original.decision"],
        },
        "procedure": {
            "ref": "checkout:sample-skill.original.procedure",
            "revision": revisions["checkout:sample-skill.original.procedure"],
            "requires": ["decision"],
        },
        "original": {
            "ref": "checkout:sample-skill.original",
            "revision": revisions["checkout:sample-skill.original"],
        },
        "references-extra": {
            "ref": "checkout:sample-skill.extra",
            "revision": revisions["checkout:sample-skill.extra"],
        },
    }
    return {
        "authority": "checkout",
        "metadata": {
            "id": "sample-skill", "kind": "skill",
            "entrypoint": "sample-skill/SKILL.md", "state": "candidate",
            "applicability": {}, "limitations": [], "attribution": "fixture",
            "sources": [{
                "type": "git", "repo": REPOSITORY, "commit": commit_sha,
                "path": SKILL_SOURCE, "sha256": digest(raw),
            }],
            "required_resources": sorted([
                "sample-skill/SKILL.md",
                "sample-skill/references/extra.md",
            ]),
            "composition": {
                "when": {}, "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "nodes": nodes,
                "routes": {
                    "navigation": {"layer": "L0", "required": ["navigation"]},
                    "decision": {"layer": "L1", "required": ["decision"]},
                    "procedure": {"layer": "L2", "required": ["decision", "procedure"]},
                    "originals": {
                        "layer": "L3", "required": ["original", "references-extra"],
                    },
                },
            },
        },
        "directory_resources": {
            "sample-skill/SKILL.md": "original",
            "sample-skill/references/extra.md": "references-extra",
        },
    }


def setup_directory_repo():
    put(SKILL_SOURCE, SKILL_OLD)
    put(EXTRA_SOURCE, EXTRA_OLD)
    origin = commit()
    original = file_atom_descriptor(
        "sample-skill.original", SKILL_SOURCE, SKILL_OLD, origin,
        parts=skill_parts(SKILL_OLD),
    )
    extra = file_atom_descriptor(
        "sample-skill.extra", EXTRA_SOURCE, EXTRA_OLD, origin
    )
    revisions = atom_revisions(
        [original, extra], {SKILL_SOURCE: SKILL_OLD, EXTRA_SOURCE: EXTRA_OLD}, origin
    )
    put(ATOMS + "sample-skill.original.json", original)
    put(ATOMS + "sample-skill.extra.json", extra)
    put(COMPOSITIONS + "sample-skill.json",
        directory_composition_descriptor(origin, SKILL_OLD, revisions))
    base = commit(origin)
    return origin, base


def skill_parts(raw):
    return {
        name: {
            "skill_section": name, "layer": layer,
            "byte_range": [start, end],
            "sha256": digest(raw[start:end]),
        }
        for name, (layer, start, end) in skill_spans(raw).items()
    }


def second_directory_composition_descriptor(commit_sha, raw, revisions):
    prefix = "checkout:second-skill.original"
    nodes = {
        "navigation": {
            "ref": f"{prefix}.navigation",
            "revision": revisions[f"{prefix}.navigation"],
        },
        "decision": {
            "ref": f"{prefix}.decision",
            "revision": revisions[f"{prefix}.decision"],
        },
        "procedure": {
            "ref": f"{prefix}.procedure",
            "revision": revisions[f"{prefix}.procedure"],
            "requires": ["decision"],
        },
        "original": {
            "ref": prefix, "revision": revisions[prefix],
        },
        "shared-guide": {
            "ref": "checkout:sample-skill.original",
            "revision": revisions["checkout:sample-skill.original"],
        },
    }
    return {
        "authority": "checkout",
        "metadata": {
            "id": "second-skill", "kind": "skill",
            "entrypoint": "second-skill/SKILL.md", "state": "candidate",
            "applicability": {}, "limitations": [], "attribution": "fixture",
            "sources": [{
                "type": "git", "repo": REPOSITORY, "commit": commit_sha,
                "path": SECOND_SOURCE, "sha256": digest(raw),
            }],
            "required_resources": sorted([
                "sample-skill/SKILL.md", "second-skill/SKILL.md",
            ]),
            "composition": {
                "when": {}, "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "nodes": nodes,
                "routes": {
                    "navigation": {"layer": "L0", "required": ["navigation"]},
                    "decision": {"layer": "L1", "required": ["decision"]},
                    "procedure": {
                        "layer": "L2",
                        "required": ["decision", "procedure", "shared-guide"],
                    },
                    "originals": {
                        "layer": "L3", "required": ["original", "shared-guide"],
                    },
                },
            },
        },
        "directory_resources": {
            "second-skill/SKILL.md": "original",
            "sample-skill/SKILL.md": "shared-guide",
        },
    }


def setup_shared_directory_repo():
    put(SKILL_SOURCE, SKILL_OLD)
    put(EXTRA_SOURCE, EXTRA_OLD)
    put(SECOND_SOURCE, SECOND_OLD)
    origin = commit()
    original = file_atom_descriptor(
        "sample-skill.original", SKILL_SOURCE, SKILL_OLD, origin,
        parts=skill_parts(SKILL_OLD),
    )
    extra = file_atom_descriptor(
        "sample-skill.extra", EXTRA_SOURCE, EXTRA_OLD, origin
    )
    second = file_atom_descriptor(
        "second-skill.original", SECOND_SOURCE, SECOND_OLD, origin,
        parts=skill_parts(SECOND_OLD),
    )
    revisions = atom_revisions(
        [original, extra, second],
        {
            SKILL_SOURCE: SKILL_OLD,
            EXTRA_SOURCE: EXTRA_OLD,
            SECOND_SOURCE: SECOND_OLD,
        },
        origin,
    )
    put(ATOMS + "sample-skill.original.json", original)
    put(ATOMS + "sample-skill.extra.json", extra)
    put(ATOMS + "second-skill.original.json", second)
    put(COMPOSITIONS + "sample-skill.json",
        directory_composition_descriptor(origin, SKILL_OLD, revisions))
    put(COMPOSITIONS + "second-skill.json",
        second_directory_composition_descriptor(origin, SECOND_OLD, revisions))
    base = commit(origin)
    return origin, base


@pytest.mark.parametrize("history", ["single", "split", "guide-only"])
def test_directory_skill_uses_one_common_source_snapshot(repo, history):
    origin, base = setup_directory_repo()
    if history == "single":
        put(SKILL_SOURCE, SKILL_NEW)
        put(EXTRA_SOURCE, EXTRA_NEW)
        head = commit(base)
    elif history == "split":
        put(SKILL_SOURCE, SKILL_NEW)
        first = commit(base)
        put(EXTRA_SOURCE, EXTRA_NEW)
        head = commit(first)
    else:
        put(SKILL_SOURCE, SKILL_NEW)
        head = commit(base)
    report = plan(head)
    assert report["status"] == "planned" and report["blocked"] == []
    changes = {row["ref"]: row for row in report["atom_changes"]}
    assert set(changes) == {
        "checkout:sample-skill.original", "checkout:sample-skill.extra",
    }
    for change in changes.values():
        assert change["source"]["commit"]["after"] == head
    comp, = report["composition_changes"]
    assert comp["ref"] == "checkout:sample-skill"
    assert comp["sources"]["0"]["commit"]["after"] == head
    assert {"original", "references-extra", "navigation", "decision", "procedure"} <= set(
        comp["nodes"]
    )
    git("update-ref", "HEAD", head)
    assert plan(head, apply=True)["applied"] is True
    applied = commit(head)
    assert plan(applied)["status"] == "empty"


def test_directory_shared_member_forces_second_group_to_head(repo):
    origin, base = setup_shared_directory_repo()
    put(EXTRA_SOURCE, EXTRA_NEW)
    head = commit(base)
    report = plan(head)
    assert report["status"] == "planned" and report["blocked"] == []
    changes = {row["ref"]: row for row in report["atom_changes"]}
    assert set(changes) == {
        "checkout:sample-skill.original",
        "checkout:sample-skill.extra",
        "checkout:second-skill.original",
    }
    for change in changes.values():
        assert change["source"]["commit"]["after"] == head
    comps = {row["ref"]: row for row in report["composition_changes"]}
    assert set(comps) == {"checkout:sample-skill", "checkout:second-skill"}
    for comp in comps.values():
        assert comp["sources"]["0"]["commit"]["after"] == head
    git("update-ref", "HEAD", head)
    assert plan(head, apply=True)["applied"] is True
    applied = commit(head)
    assert plan(applied)["status"] == "empty"


@pytest.mark.parametrize("atom_id", ["aaa-independent", "zzz-independent"])
def test_directory_entry_source_wins_over_shared_path_atom(repo, atom_id):
    origin, base = setup_directory_repo()
    independent = file_atom_descriptor(atom_id, SKILL_SOURCE, SKILL_OLD, origin)
    put(ATOMS + atom_id + ".json", independent)
    base = commit(base)
    put(SKILL_SOURCE, SKILL_NEW)
    guide = commit(base)
    put("README.md", b"unrelated\n")
    head = commit(guide)
    report = plan(head)
    assert report["status"] == "planned" and report["blocked"] == []
    changes = {row["ref"]: row for row in report["atom_changes"]}
    assert set(changes) == {
        f"checkout:{atom_id}",
        "checkout:sample-skill.original",
        "checkout:sample-skill.extra",
    }
    assert changes[f"checkout:{atom_id}"]["source"]["commit"]["after"] == guide
    assert changes["checkout:sample-skill.original"]["source"]["commit"]["after"] == head
    assert changes["checkout:sample-skill.extra"]["source"]["commit"]["after"] == head
    comp, = report["composition_changes"]
    assert comp["sources"]["0"]["commit"]["after"] == head
    git("update-ref", "HEAD", head)
    assert plan(head, apply=True)["applied"] is True
    applied = commit(head)
    assert plan(applied)["status"] == "empty"


def test_forced_directory_atom_does_not_rewrite_shared_path_composition(repo):
    origin, base = setup_directory_repo()
    reader = file_atom_descriptor("sample-reader", SKILL_SOURCE, SKILL_OLD, origin)
    revisions = atom_revisions([reader], {SKILL_SOURCE: SKILL_OLD}, origin)
    put(ATOMS + "sample-reader.json", reader)
    put(COMPOSITIONS + "sample-reader-use.json", {
        "metadata": {
            "id": "sample-reader-use", "kind": "knowledge", "state": "candidate",
            "applicability": {}, "limitations": [], "attribution": "fixture",
            "sources": [{
                "type": "git", "repo": REPOSITORY, "commit": origin,
                "path": SKILL_SOURCE, "sha256": digest(SKILL_OLD),
            }],
            "composition": {
                "when": {}, "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "nodes": {
                    "reader": {
                        "ref": "checkout:sample-reader",
                        "revision": revisions["checkout:sample-reader"],
                    },
                },
                "routes": {"reader": {"layer": "L3", "required": ["reader"]}},
            },
        },
    })
    base = commit(base)
    put(EXTRA_SOURCE, EXTRA_NEW)
    head = commit(base)
    report = plan(head)
    assert report["status"] == "planned" and report["blocked"] == []
    assert [row["ref"] for row in report["composition_changes"]] == [
        "checkout:sample-skill",
    ]
    git("update-ref", "HEAD", head)
    assert plan(head, apply=True)["applied"] is True
    applied = commit(head)
    assert plan(applied)["status"] == "empty"


def test_propagated_directory_group_with_frozen_member_is_blocked(repo):
    origin, base = setup_shared_directory_repo()
    put(FROZEN_PINS, {
        "schema_version": 1,
        "frozen": [{
            "ref": "checkout:second-skill.original",
            "reason": "frozen shared directory member",
        }],
    })
    frozen_commit = commit(base)
    put(EXTRA_SOURCE, EXTRA_NEW)
    head = commit(frozen_commit)
    report = plan(head)
    assert report["status"] == "blocked"
    assert {
        (row["path"], row["reason"]) for row in report["blocked"]
    } >= {(
        COMPOSITIONS + "second-skill.json", "directory_group_mixed_frozen",
    )}


def test_directory_group_with_frozen_member_is_blocked(repo):
    origin, base = setup_directory_repo()
    put(FROZEN_PINS, {
        "schema_version": 1,
        "frozen": [{
            "ref": "checkout:sample-skill.extra", "reason": "frozen directory member",
        }],
    })
    frozen_commit = commit(base)
    put(SKILL_SOURCE, SKILL_NEW)
    head = commit(frozen_commit)
    report = plan(head)
    assert report["status"] == "blocked"
    reasons = {row["reason"] for row in report["blocked"]}
    assert "directory_group_mixed_frozen" in reasons


def test_frozen_atom_with_retired_source_path_does_not_block_rolling_plan(repo):
    retired = "src/inferrsi/knowledge/data/skill_library/retired/old.md"
    put(retired, EXTRA_OLD)
    put(SOURCE, OLD)
    origin = commit()
    frozen_atom = file_atom_descriptor(
        "sample-frozen", retired, EXTRA_OLD, origin
    )
    put(ATOMS + "sample-frozen.json", frozen_atom)
    put(ATOMS + "sample.json", atom_descriptor(origin, OLD))
    put(COMPOSITIONS + "sample-use.json", composition_descriptor(origin, OLD))
    put(FROZEN_PINS, {
        "schema_version": 1,
        "frozen": [{"ref": "checkout:sample-frozen", "reason": "retired historical pin"}],
    })
    base = commit(origin)
    Path(retired).unlink()
    put(SOURCE, NEW)
    head = commit(base)
    report = plan(head)
    assert report["status"] == "planned" and report["blocked"] == []
    assert [row["ref"] for row in report["atom_changes"]] == ["package:sample"]
    frozen_bytes = Path(ATOMS + "sample-frozen.json").read_bytes()
    git("update-ref", "HEAD", head)
    assert plan(head, apply=True)["applied"] is True
    assert Path(ATOMS + "sample-frozen.json").read_bytes() == frozen_bytes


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


@pytest.mark.parametrize("layer", ["L0", "L1", "L2", "L3"])
def test_excerpt_atom_is_blocked_with_candidate_ranges(repo, layer):
    put(SOURCE, b"prefix old fragment suffix\n")
    origin = commit()
    put(ATOMS + "fragment.json", atom_descriptor(origin, b"prefix old fragment suffix\n",
                                                 start=7, end=19, layer=layer))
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
    assert report["blocked"][0]["part"] == "second"
    assert report["blocked"][0]["candidates"] == []
    original = Path(ATOMS + "sample.json").read_bytes()
    assert plan(head, apply=True)["status"] == "blocked"
    assert Path(ATOMS + "sample.json").read_bytes() == original


def test_moved_part_pointer_reports_candidate_ranges(repo):
    put(SOURCE, OLD)
    origin = commit()
    put(ATOMS + "sample.json", atom_descriptor(origin, OLD))
    base = commit(origin)
    moved = b'{"a": 1, "nested": {"b": 2}}\n'
    put(SOURCE, moved)
    head = commit(base)
    report = plan(head)
    blocked, = report["blocked"]
    assert report["status"] == "blocked"
    assert blocked["part"] == "second" and blocked["candidates_truncated"] is False
    span = member_spans(OLD)["/b"]
    fragment = OLD[span.start:span.end]
    position = moved.find(fragment)
    assert position >= 0
    assert blocked["candidates"] == [[position, position + len(fragment)]]
    original = Path(ATOMS + "sample.json").read_bytes()
    assert plan(head, apply=True)["status"] == "blocked"
    assert Path(ATOMS + "sample.json").read_bytes() == original


@pytest.mark.parametrize("layer", ["L0", "L1", "L2"])
def test_non_l3_full_source_is_blocked_without_writes(repo, layer):
    put(SOURCE, OLD)
    origin = commit()
    put(ATOMS + "sample.json", atom_descriptor(origin, OLD, layer=layer))
    base = commit(origin)
    put(SOURCE, NEW)
    head = commit(base)
    report = plan(head)
    assert report["status"] == "blocked"
    assert report["blocked"][0]["reason"] == "non_l3_original"
    original = Path(ATOMS + "sample.json").read_bytes()
    assert plan(head, apply=True)["status"] == "blocked"
    assert Path(ATOMS + "sample.json").read_bytes() == original


def test_historical_and_manifest_frozen_pins_do_not_roll_forward(repo):
    put(SOURCE, OLD)
    origin = commit()
    put(ATOMS + "sample.json", atom_descriptor(origin, OLD))
    put(ATOMS + "sample-history.json",
        atom_descriptor(origin, OLD, atom_id="sample-history"))
    put(ATOMS + "sample-legacy.json",
        atom_descriptor(origin, OLD, atom_id="sample-legacy"))
    put("tests/keep.py", b"")
    put(ORPHAN_RETENTION, {
        "schema_version": 1,
        "retained": [{
            "ref": "package:sample-legacy", "reason": "frozen historical pin",
            "consumers": ["tests/keep.py"],
        }],
    })
    put(FROZEN_PINS, {
        "schema_version": 1,
        "frozen": [{"ref": "package:sample-history", "reason": "historical pin"}],
    })
    put(COMPOSITIONS + "sample-use.json", composition_descriptor(origin, OLD))
    base = commit(origin)
    put(SOURCE, NEW)
    head = commit(base)
    report = plan(head)
    assert report["status"] == "planned" and report["blocked"] == []
    assert [row["ref"] for row in report["atom_changes"]] == ["package:sample"]
    frozen = [
        Path(ATOMS + "sample-history.json").read_bytes(),
        Path(ATOMS + "sample-legacy.json").read_bytes(),
    ]
    git("update-ref", "HEAD", head)
    assert plan(head, apply=True)["applied"] is True
    assert [
        Path(ATOMS + "sample-history.json").read_bytes(),
        Path(ATOMS + "sample-legacy.json").read_bytes(),
    ] == frozen
    assert json.loads(Path(ATOMS + "sample.json").read_text())["metadata"]["sources"][0][
        "commit"
    ] == head


def test_legacy_package_alias_pin_stays_frozen(repo):
    put(SOURCE, OLD)
    origin = commit()
    put(ATOMS + "sample.json", atom_descriptor(origin, OLD))
    legacy_atom = atom_descriptor(origin, OLD, atom_id="sample-legacy")
    put(ATOMS + "sample-legacy.json", legacy_atom)
    alias_revision = revision_of(legacy_atom, origin)
    put(COMPOSITIONS + "sample-legacy-use.json",
        legacy_composition_descriptor(origin, OLD, alias_revision))
    put(COMPOSITIONS + "sample-use.json", composition_descriptor(origin, OLD))
    base = commit(origin)
    put(SOURCE, NEW)
    head = commit(base)
    report = plan(head)
    assert report["status"] == "planned" and report["blocked"] == []
    assert [row["ref"] for row in report["atom_changes"]] == ["package:sample"]
    assert [row["ref"] for row in report["composition_changes"]] == ["package:sample-use"]
    legacy_composition = Path(COMPOSITIONS + "sample-legacy-use.json").read_bytes()
    legacy_atom_bytes = Path(ATOMS + "sample-legacy.json").read_bytes()
    git("update-ref", "HEAD", head)
    assert plan(head, apply=True)["applied"] is True
    assert Path(COMPOSITIONS + "sample-legacy-use.json").read_bytes() == legacy_composition
    assert Path(ATOMS + "sample-legacy.json").read_bytes() == legacy_atom_bytes
    document = json.loads(legacy_composition)
    assert document["metadata"]["sources"][0]["commit"] == origin
    assert document["metadata"]["composition"]["nodes"]["alias"]["revision"] == alias_revision


def test_apply_rejects_dirty_source_path(repo):
    origin, base, head = setup_repo()
    git("update-ref", "HEAD", head)
    Path(SOURCE).write_bytes(b"local dirty copy\n")
    with pytest.raises(ValueError, match="checkout source differs"):
        plan(head, apply=True)
    assert json.loads(Path(ATOMS + "sample.json").read_text())["metadata"]["sources"][0][
        "commit"
    ] == origin


def test_apply_preserves_existing_sibling_files(repo):
    origin, base, head = setup_repo()
    git("update-ref", "HEAD", head)
    sibling = Path(ATOMS + "sample.json.tmp")
    sibling.write_bytes(b"keep me")
    assert plan(head, apply=True)["applied"] is True
    assert sibling.read_bytes() == b"keep me"
    assert json.loads(Path(ATOMS + "sample.json").read_text())["metadata"]["sources"][0][
        "commit"
    ] == head


def test_apply_rejects_destination_checkout_at_another_head(repo, tmp_path):
    origin, base, head = setup_repo()
    git("update-ref", "HEAD", head)
    other = tmp_path / "other-worktree"
    git("worktree", "add", "--detach", str(other), base)
    before = (other / ATOMS / "sample.json").read_bytes()
    with pytest.raises(ValueError, match="checkout HEAD differs"):
        plan(head, apply=True, checkout=other)
    assert (other / ATOMS / "sample.json").read_bytes() == before
