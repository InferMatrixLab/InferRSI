"""Exercise the remaining Ascend platform checkouts against the v0.3.4 receipts."""

import json
import re
import shutil
from posixpath import dirname, join, normpath

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration, filesystem_root
from inferrsi.knowledge.atomic_reader import permits_operations
from inferrsi.knowledge.catalog import _skill_search_source
from inferrsi.knowledge.decision_cards import DecisionSource
from tests.knowledge.pinned_library_fixtures import (
    historical_descriptor,
    revise_composition_nodes,
    stage_historical_atom,
    stage_historical_composition,
)
from tests.knowledge.test_atomic_casebooks import (
    ATOMS,
    FIXTURES,
    assert_empty,
    canonical,
    digest,
    select,
)
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import allow
from tools.release.stage_release_knowledge import _exclude_withheld_descriptors

RELEASE = json.loads((FIXTURES / "ascend-originals-v0.3.4.json").read_bytes())
GRAPH_MODE_RELEASE = json.loads((FIXTURES / "ascend-graph-mode-v0.3.4.json").read_bytes())
assert GRAPH_MODE_RELEASE["source_commit"] == RELEASE["source_commit"]
RELEASE["refs"].update(GRAPH_MODE_RELEASE["refs"])
RELEASE["refs"].pop("checkout:ascend-operator-profiling")
LIBRARY = "src/inferrsi/knowledge/data/skill_library/"
HELD_REFS = {
    "checkout:ascend-operator-tuning",
    "checkout:ascendc-tiling-design",
}
PUBLISHABLE_REFS = sorted(RELEASE["refs"].keys() - HELD_REFS)
L3_LICENSE_FILES = {
    "checkout:ascend-distributed-parallel": {"hccl-LICENSE.md"},
    "checkout:ascend-graph-mode": {"torchair-LICENSE.md"},
}


def add_checkout(author, pinned, ref):
    old = RELEASE["refs"][ref]
    slug = ref.removeprefix("checkout:")
    name = f"{slug}.json"
    spec = ATOMS.parent / "compositions" / name
    desc = stage_historical_composition(spec, author)
    nodes = desc["metadata"]["composition"]["nodes"]
    assert desc["directory_resources"].keys() == old["resources"].keys()
    for path, node in desc["directory_resources"].items():
        atom_name = nodes[node]["ref"].removeprefix("checkout:") + ".json"
        raw = stage_historical_atom(ATOMS / atom_name, author, pinned)
        assert digest(raw) == old["resources"][path]
    revise_composition_nodes(author, pinned, desc, spec)


@pytest.fixture(scope="module")
def installed_skills(tmp_path_factory):
    root = tmp_path_factory.mktemp("ascend-originals")
    author = make_author_root(root)
    pinned = filesystem_root(root / "release")
    shutil.copytree(RELEASE_ROOT, pinned)
    for ref in PUBLISHABLE_REFS:
        add_checkout(author, pinned, ref)
    target = root / "installed"
    seal = build_generation(
        author, target, permits=allow, source_roots={RELEASE["source_commit"]: pinned},
    )
    return InstalledGeneration(target, expected=seal)


def test_unresolved_license_cannot_be_redistributed(tmp_path):
    """Keep denial regression on a permitted synthetic copy; held originals stay out of ZIP."""
    ref = "checkout:ascend-device-health"
    author = make_author_root(tmp_path)
    pinned = filesystem_root(tmp_path / "release")
    shutil.copytree(RELEASE_ROOT, pinned)
    add_checkout(author, pinned, ref)
    name = ref.removeprefix("checkout:")
    for family, filename, field in (
        ("atoms", f"{name}.original.json", "atom"),
        ("compositions", f"{name}.json", "composition"),
    ):
        path = author / family / filename
        doc = json.loads(path.read_bytes())
        doc["metadata"][field]["license"] = "UNKNOWN"
        doc["metadata"][field]["permissions"] = {
            "read": True, "retain": True, "redistribute": False,
        }
        path.write_bytes(json.dumps(doc).encode("utf-8"))
        metadata = json.loads(path.read_bytes())["metadata"]
        assert metadata[field]["license"] == "UNKNOWN"
        assert permits_operations(metadata[field], {"read", "retain"})
        assert not permits_operations(metadata[field], {"redistribute"})
    target = tmp_path / "installed"
    message = rf"Publication denied for {re.escape(ref)}\.original$"
    with pytest.raises(PermissionError, match=message):
        build_generation(
            author, target, permits=allow, source_roots={RELEASE["source_commit"]: pinned},
        )
    assert not target.exists()

    _exclude_withheld_descriptors(author)
    seal = build_generation(
        author, target, permits=allow, source_roots={RELEASE["source_commit"]: pinned},
    )
    catalog = InstalledGeneration(target, expected=seal).catalog
    assert ref not in catalog and f"{ref}.original" not in catalog

@pytest.mark.parametrize("ref", PUBLISHABLE_REFS)
def test_released_checkout_layers_and_receipts(installed_skills, ref):
    installed = installed_skills
    old = RELEASE["refs"][ref]
    revision = installed.catalog[ref]["revision"]
    _, bundle = installed.read_resolved(ref, revision=revision)
    assert bundle.view()["resources"] == old["resources"]
    assert bundle.dependencies == old["dependencies"]
    assert bundle.metadata["required_resources"] == old["required_resources"]
    assert bundle.metadata["attribution"] == old["attribution"]
    assert bundle.metadata["sources"][1:] == old["sources"]
    metadata = dict(bundle.metadata)
    metadata.pop("composition")
    metadata["sources"] = metadata["sources"][1:]
    assert digest(canonical(metadata)) == old["metadata_sha256"]

    files = bundle.content
    guide = old["entrypoint"]
    layers = {}
    for layer in ("L0", "L1", "L2", "L3"):
        result = select(installed, ref, layer, sum(map(len, files.values())))
        assert result.receipt["status"] == "delivered"
        size = sum(map(len, result.bodies))
        assert result.receipt["body_bytes"] == size
        assert select(installed, ref, layer, size) == result
        short = select(installed, ref, layer, size - 1)
        assert_empty(short, "over_budget")
        assert short.receipt["required_bytes"] == size
        assert_empty(
            select(installed, ref, layer, size, revision=old["revision"]), "unavailable_revision",
        )
        delivered = result.receipt["delivered"]
        for item, body in zip(delivered, result.bodies, strict=True):
            start, end = item["source_byte_range"]
            path = item["source_path"].removeprefix(LIBRARY)
            assert item["source_path"] == LIBRARY + path
            assert item["source"]["commit"] == RELEASE["source_commit"]
            assert item["source_range_verification"] == "verified_at_build"
            assert body == files[path][start:end]
            assert digest(body) == item["source_sha256"]
        for denied in (ref, *(item["ref"] for item in delivered)):
            refusal = select(installed, ref, layer, size, permits=lambda pin, op: pin.ref != denied)
            assert_empty(refusal, "permission_denied")
        layers[layer] = result.bodies

    (navigation,) = layers["L0"]
    assert files[guide].startswith(navigation) and b"description:" in navigation
    assert b"metadata:" not in navigation
    (decision,) = layers["L1"]
    _, fields = _skill_search_source(decision.decode())
    card = DecisionSource(ref, old["revision"], "skill", guide, guide, fields).project()["card"]
    assert card["status"] == "partial"
    assert card["missing_fields"] == old["missing_fields"]
    assert digest(canonical(card)) == old["card_sha256"]
    assert len(canonical(card)) == old["card_bytes"]
    assert layers["L2"][0] == decision
    assert b"".join(layers["L2"][:2]) == files[guide]
    notices = L3_LICENSE_FILES.get(ref, set())
    assert layers["L2"][2:] == tuple(files[path] for path in old["l2_resources"]
                                     if path.rsplit("/", 1)[-1] not in notices)
    for name in notices:
        path = f"{dirname(guide)}/references/{name}"
        explicit = select(installed, ref, "L3", len(files[path]), resource=path)
        assert explicit.bodies == (files[path],)
    assert layers["L3"] == tuple(files[path] for path in bundle.metadata["required_resources"])


@pytest.mark.parametrize("ref", PUBLISHABLE_REFS)
def test_relative_links_keep_caller_scope_and_source_credit(installed_skills, ref):
    installed = installed_skills
    old = RELEASE["refs"][ref]
    _, bundle = installed.read_resolved(ref, revision=installed.catalog[ref]["revision"])
    name = ref.removeprefix("checkout:")
    assert name not in installed.skills
    for path, links in old["links"].items():
        for href, link in links.items():
            assert href.encode() in bundle.content[path]
            resolved = normpath(join(dirname(path), href.partition("#")[0]))
            assert resolved == link["resolved_path"]
            if link["in_scope"]:
                assert digest(bundle.content[resolved]) == old["resources"][resolved]
            else:
                assert resolved not in bundle.content
                for target, target_old in RELEASE["refs"].items():
                    if resolved == target_old["entrypoint"]:
                        if target in HELD_REFS:
                            assert target not in installed.catalog
                            continue
                        _, own = installed.read_resolved(
                            target, revision=installed.catalog[target]["revision"],
                        )
                        assert digest(own.content[resolved]) == target_old["resources"][resolved]

    spec = historical_descriptor(ATOMS.parent / "compositions" / (name + ".json"))
    nodes = bundle.metadata["composition"]["nodes"]
    for path, label in spec["directory_resources"].items():
        node = nodes[label]
        _, atom = installed.read_resolved(node["ref"], revision=node["revision"])
        if path.startswith("playbooks/"):
            original = historical_descriptor(
                ATOMS.parent / "compositions/video-diffusion-optimization.json"
            )
            original_label = original["directory_resources"][path]
            assert node == original["metadata"]["composition"]["nodes"][original_label]
        elif path == "systems/platforms/ascend/ascend-aclgraph-capture-replay/SKILL.md":
            original = historical_descriptor(
                ATOMS.parent / "compositions/ascend-aclgraph-capture-replay.json"
            )
            original_label = original["directory_resources"][path]
            assert node == original["metadata"]["composition"]["nodes"][original_label]
        else:
            assert atom.metadata["attribution"] == old["attribution"]
            assert atom.metadata["sources"][1:] == old["sources"]
            license_name = path.rsplit("/", 1)[-1]
            if license_name in {"hccl-LICENSE.md", "cannbot-CANN-2.0-LICENSE.md"}:
                assert atom.metadata["atom"]["license"] == "CANN-2.0"
            if license_name == "torchair-LICENSE.md":
                assert atom.metadata["atom"]["license"] == "BSD-3-Clause"
        pin = atom.metadata["sources"][0]
        assert pin["commit"] == RELEASE["source_commit"] and pin["path"] == LIBRARY + path
        assert atom.metadata["atom"]["source_span"]["sha256"] == old["resources"][path]
