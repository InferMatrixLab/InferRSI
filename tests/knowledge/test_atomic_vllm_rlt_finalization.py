from __future__ import annotations

import json
import re
import shutil

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from inferrsi.knowledge.catalog import _skill_search_source
from inferrsi.knowledge.decision_cards import DecisionSource
from tests.knowledge.test_atomic_casebooks import (
    ATOMS,
    FIXTURES,
    RELEASE_COMMIT,
    assert_empty,
    canonical,
    digest,
    select,
)
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import allow
from tools.plugin_bundle import _io_path

NAME = "audit-recurrent-kv-finalization"
REF = f"checkout:{NAME}"
LIBRARY = "src/inferrsi/knowledge/data/skill_library/"
RELEASE = json.loads((FIXTURES / f"{NAME}-v0.3.4.json").read_bytes())


@pytest.fixture(scope="module")
def vllm_rlt_finalization_installation(tmp_path_factory):
    root = tmp_path_factory.mktemp("vllm-rlt")
    author = make_author_root(root)
    release = _io_path(root / "release")
    shutil.copytree(RELEASE_ROOT, release)
    spec_file = ATOMS.parent / "compositions" / f"{NAME}.json"
    shutil.copyfile(spec_file, author / "compositions" / spec_file.name)
    spec = json.loads(spec_file.read_bytes())
    nodes = spec["metadata"]["composition"]["nodes"]
    assert spec["directory_resources"].keys() == RELEASE["resources"].keys()

    for logical, label in spec["directory_resources"].items():
        ref = nodes[label]["ref"]
        atom = ATOMS / f"{ref.removeprefix('checkout:')}.json"
        shutil.copyfile(atom, author / "atoms" / atom.name)
        (resource,) = json.loads(atom.read_bytes())["content"].values()
        raw = (ATOMS / resource["path"]).read_bytes()
        assert digest(raw) == RELEASE["resources"][logical]
        for destination in (author / "atoms" / resource["path"], release / LIBRARY / logical):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)

    guide_atom = ATOMS / f"{NAME}.guide.json"
    shutil.copyfile(guide_atom, author / "atoms" / guide_atom.name)

    target = root / "installed"
    generation = build_generation(
        author, target, permits=allow, source_roots={RELEASE_COMMIT: release}
    )
    return InstalledGeneration(target, expected=generation)


def test_vllm_rlt_finalization_replays_the_archived_checkout(vllm_rlt_finalization_installation):
    installed = vllm_rlt_finalization_installation
    _, bundle = installed.read_resolved(REF, revision=installed.catalog[REF]["revision"])
    assert bundle.view()["resources"] == RELEASE["resources"]
    assert bundle.dependencies == RELEASE["dependencies"]
    assert sum(map(len, bundle.content.values())) == RELEASE["original_bytes"]
    assert NAME not in installed.skills

    metadata = dict(bundle.metadata)
    metadata.pop("composition")
    metadata["sources"] = metadata["sources"][1:]
    assert digest(canonical(metadata)) == RELEASE["metadata_sha256"]

    guide = bundle.content[RELEASE["entrypoint"]]
    relative_links = [
        link for link in re.findall(r"\]\(([^)\s]+)\)", guide.decode()) if "://" not in link
    ]
    assert relative_links == RELEASE["relative_links"]
    l0 = select(installed, REF, "L0", 1_000_000)
    assert l0.bodies and guide.startswith(l0.bodies[0])
    l1 = select(installed, REF, "L1", 1_000_000)
    (decision,) = l1.bodies
    assert guide.startswith(decision)
    _, fields = _skill_search_source(decision.decode())
    card = DecisionSource(
        REF, RELEASE["revision"], "skill", RELEASE["entrypoint"], RELEASE["entrypoint"], fields
    ).project()["card"]
    assert card["status"] == "partial"
    assert card["missing_fields"] == RELEASE["missing_fields"]
    assert len(canonical(card)) == RELEASE["card_bytes"]
    assert digest(canonical(card)) == RELEASE["card_sha256"]

    l2 = select(installed, REF, "L2", 1_000_000)
    assert b"".join(l2.bodies[:2]) == guide
    assert l2.bodies[2:] == tuple(bundle.content[path] for path in RELEASE["l2_resources"])
    assert select(installed, REF, "L3", 1_000_000).bodies == tuple(
        bundle.content[path] for path in sorted(bundle.content)
    )


@pytest.mark.parametrize("level", ("L0", "L1", "L2", "L3"))
def test_vllm_rlt_finalization_preserves_byte_ranges_and_delivery_boundaries(
    vllm_rlt_finalization_installation,
    level,
):
    installed = vllm_rlt_finalization_installation
    _, bundle = installed.read_resolved(REF, revision=installed.catalog[REF]["revision"])
    delivered = select(installed, REF, level, 1_000_000)
    assert delivered.receipt["status"] == "delivered"
    size = delivered.receipt["body_bytes"]
    assert size > 0
    assert select(installed, REF, level, size).bodies == delivered.bodies
    assert_empty(select(installed, REF, level, size - 1), "over_budget")
    assert_empty(
        select(installed, REF, level, size, revision=RELEASE["revision"]),
        "unavailable_revision",
    )
    for denied in {REF, *(row["ref"] for row in delivered.receipt["delivered"])}:
        assert_empty(
            select(installed, REF, level, size, permits=lambda pin, _op: pin.ref != denied),
            "permission_denied",
        )
    for row, body in zip(delivered.receipt["delivered"], delivered.bodies, strict=True):
        start, stop = row["source_byte_range"]
        original = bundle.content[row["source_path"].removeprefix(LIBRARY)]
        assert row["source"]["commit"] == RELEASE_COMMIT
        assert row["source_range_verification"] == "verified_at_build"
        assert body == original[start:stop]
        assert row["source_sha256"] == digest(body)
