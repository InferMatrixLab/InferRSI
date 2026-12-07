"""Verify official atomic packaging of reason-mla-kernels pinned to #1136."""

import json
import shutil
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from inferrsi.knowledge.catalog import _skill_search_source
from tests.knowledge.pinned_library_fixtures import stage_library_atom
from tests.knowledge.test_atomic_casebooks import (
    ATOMS,
    RELEASE_COMMIT,
    assert_empty,
    digest,
    select,
)
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import allow
from tools.plugin_bundle import _io_path

NAME = "reason-mla-kernels"
REF = "checkout:" + NAME
PREFIX = f"systems/platforms/cuda/{NAME}/"
SPEC_FILE = ATOMS.parent / "compositions" / (NAME + ".json")
INDEX_ATOM = ATOMS / "skill-library.196dcd68.index.json"
REGISTRY_FILE = ATOMS.parent / "skill-registry.json"
SOURCE_COMMIT = "196dcd68c63905b65038be6c2d240782ef5497d7"
EXPECTED_REFS = (
    "references/mla-kv-formats-and-dsa-contracts.md",
    "references/split-kv-scheduling-and-dispatch.md",
    "references/sources.md",
    "references/source-inventory.json",
)


@pytest.fixture(scope="module")
def installed_mla(tmp_path_factory):
    root = tmp_path_factory.mktemp("mla-atomic")
    author = make_author_root(root)
    snapshot = _io_path(root / "snapshot")
    shutil.copyfile(SPEC_FILE, author / "compositions" / SPEC_FILE.name)
    shutil.copyfile(REGISTRY_FILE, author / "skill-registry.json")
    reg_ref = json.loads(REGISTRY_FILE.read_bytes())["ref"]
    reg_atom = ATOMS / (reg_ref.removeprefix("package:") + ".json")
    reg_commit = json.loads(reg_atom.read_bytes())["metadata"]["sources"][0]["commit"]
    source_roots = {RELEASE_COMMIT: RELEASE_ROOT, SOURCE_COMMIT: snapshot}
    reg_root = source_roots.setdefault(reg_commit, _io_path(root / "registry-snapshot"))
    stage_library_atom(reg_atom, author, reg_root)
    if reg_atom != INDEX_ATOM:
        stage_library_atom(INDEX_ATOM, author, snapshot)
    spec = json.loads(SPEC_FILE.read_bytes())
    assert spec["metadata"]["sources"][0]["commit"] == SOURCE_COMMIT
    nodes = spec["metadata"]["composition"]["nodes"]
    staged_bytes: dict[str, bytes] = {}
    for logical, label in spec["directory_resources"].items():
        atom = ATOMS / (nodes[label]["ref"].removeprefix("checkout:") + ".json")
        staged_bytes[logical] = stage_library_atom(atom, author, snapshot)
    target = root / "installed"
    seal = build_generation(
        author,
        target,
        permits=allow,
        source_roots=source_roots,
    )
    return InstalledGeneration(target, expected=seal), staged_bytes


def test_mla_atomic_registration_layers_inventory_and_receipts(installed_mla):
    installed, staged = installed_mla
    entry = installed.catalog[REF]
    assert entry["skill_registration"] == {
        "name": NAME,
        "path": f"systems/platforms/cuda/{NAME}",
        "backend": "cuda",
    }
    revision = entry["revision"]
    _, bundle = installed.read_resolved(REF, revision=revision)
    assert bundle.metadata["state"] == "candidate"
    assert bundle.metadata["empirical_validation"] == "not_run"
    assert bundle.metadata["applicability"]["architectures"] == [
        "sm90",
        "sm90a",
        "sm100",
        "sm100a",
        "sm103",
        "sm103a",
    ]
    for rel in ("SKILL.md", *EXPECTED_REFS):
        path = PREFIX + rel
        assert bundle.content[path] == staged[path]
    inv = json.loads(
        bundle.content[PREFIX + "references/source-inventory.json"].decode("utf-8")
    )
    assert inv["empirical_validation"] == "not_run"
    assert inv["cuda_readset_boundary_excludes_ascend_kernels"] is True
    assert sum(len(r["files"]) for r in inv["repositories"]) == 22

    dispatch_text = bundle.content[
        PREFIX + "references/split-kv-scheduling-and-dispatch.md"
    ].decode("utf-8")
    assert "_capabilities.py#L96-L122" in dispatch_text
    assert "supports_skip_softmax_with_lse" in dispatch_text

    guide = PREFIX + "SKILL.md"
    for layer in ("L0", "L1", "L2", "L3"):
        result = select(installed, REF, layer, 1_000_000)
        assert result.receipt["status"] == "delivered"
        size = sum(map(len, result.bodies))
        assert result.receipt["body_bytes"] == size
        short = select(installed, REF, layer, size - 1)
        assert_empty(short, "over_budget")
        assert short.receipt["required_bytes"] == size
        for item, body in zip(result.receipt["delivered"], result.bodies, strict=True):
            assert item["source"]["commit"] == SOURCE_COMMIT
            assert item["source_range_verification"] == "verified_at_build"
            assert digest(body) == item["source_sha256"]
        if layer == "L0":
            (nav,) = result.bodies
            assert b"name: reason-mla-kernels" in nav and b"metadata:" not in nav
        if layer == "L1":
            (decision,) = result.bodies
            _, fields = _skill_search_source(decision.decode("utf-8"))
            assert "FlashMLA" in fields["tags"]
        if layer == "L3":
            assert bundle.content[guide] in result.bodies
    assert_empty(
        select(installed, REF, "L3", 1_000_000, revision="sha256:" + "0" * 64),
        "unavailable_revision",
    )
    assert_empty(
        select(installed, REF, "L0", 1_000_000, permits=lambda pin, op: pin.ref != REF),
        "permission_denied",
    )


def test_mla_grant_contains_exact_pinned_composition(installed_mla):
    installed, _ = installed_mla
    repo = Path(__file__).resolve().parents[2]
    grant = json.loads(
        (repo / ".github/release-knowledge/grant.json").read_text(encoding="utf-8")
    )
    registry = json.loads(REGISTRY_FILE.read_bytes())
    assert grant["pins"][REF] == installed.catalog[REF]["revision"]
    assert "package:skill-library.196dcd68.index" in grant["pins"]
    assert grant["pins"][registry["ref"]] == registry["revision"]
    assert "checkout:reason-blackwell-kernels" in grant["pins"]
    assert "checkout:reason-moe-kernels" in grant["pins"]
    assert "package:skill-library.7ad48dfd.index" in grant["pins"]
    assert "package:skill-library.363c551f.index" in grant["pins"]
