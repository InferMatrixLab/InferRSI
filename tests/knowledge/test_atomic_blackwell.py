"""Verify official atomic packaging of reason-blackwell-kernels pinned to #979."""

import json
import shutil
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from inferrsi.knowledge.catalog import _skill_search_source
from tests.knowledge.pinned_library_fixtures import release_skill_index, stage_library_atom
from tests.knowledge.test_atomic_casebooks import (
    ATOMS,
    RELEASE_COMMIT,
    assert_empty,
    digest,
    select,
)
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import allow
from tools.plugins.plugin_bundle import _io_path

NAME = "reason-blackwell-kernels"
REF = "checkout:" + NAME
PREFIX = f"systems/platforms/cuda/{NAME}/"
LIBRARY = "src/inferrsi/knowledge/data/skill_library/"
SPEC_FILE = ATOMS.parent / "compositions" / (NAME + ".json")
INDEX_ATOM = ATOMS / "skill-library.7ad48dfd.index.json"
SOURCE_COMMIT = "d04e50d9b4dd0e569f0bcb9ee306b19bb2430500"
EXPECTED_REFS = (
    "references/tcgen05-and-tmem.md",
    "references/clc-and-scheduling.md",
    "references/block-scaled-fp4-fp8.md",
)


@pytest.fixture(scope="module")
def installed_blackwell(tmp_path_factory):
    root = tmp_path_factory.mktemp("blackwell-atomic")
    author = make_author_root(root)
    snapshot = _io_path(root / "snapshot")
    shutil.copyfile(SPEC_FILE, author / "compositions" / SPEC_FILE.name)
    reg_atom = release_skill_index(ATOMS)
    reg_commit = json.loads(reg_atom.read_bytes())["metadata"]["sources"][0]["commit"]
    source_roots = {RELEASE_COMMIT: RELEASE_ROOT, SOURCE_COMMIT: snapshot}
    reg_root = source_roots.setdefault(reg_commit, _io_path(root / "registry-snapshot"))
    stage_library_atom(reg_atom, author, reg_root)
    if reg_atom != INDEX_ATOM:
        index_root = source_roots.setdefault(
            "7ad48dfd939de5df84430aaf3b8f09414941911e", _io_path(root / "index-snapshot"),
        )
        stage_library_atom(INDEX_ATOM, author, index_root)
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


def test_blackwell_atomic_registration_layers_and_receipts(installed_blackwell):
    installed, staged = installed_blackwell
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
    assert bundle.metadata["applicability"]["architectures"] == ["sm100", "sm100a"]
    assert "wgmma" in bundle.metadata["applicability"]["excluded_mechanisms"]
    for rel in ("SKILL.md", *EXPECTED_REFS):
        path = PREFIX + rel
        assert bundle.content[path] == staged[path]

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
            assert b"name: reason-blackwell-kernels" in nav and b"metadata:" not in nav
        if layer == "L1":
            (decision,) = result.bodies
            _, fields = _skill_search_source(decision.decode("utf-8"))
            assert "tcgen05" in fields["tags"]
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


def test_blackwell_grant_contains_exact_pinned_composition(installed_blackwell):
    repo = Path(__file__).resolve().parents[2]
    grant = json.loads((repo / ".github/release-knowledge/grant.json").read_text(encoding="utf-8"))
    installed, _ = installed_blackwell
    assert grant["pins"][REF] == installed.catalog[REF]["revision"]
    assert "package:skill-library.7ad48dfd.index" in grant["pins"]
    registry_ref = f"package:{release_skill_index(ATOMS).stem}"
    assert grant["pins"][registry_ref] == installed.catalog[registry_ref]["revision"]
