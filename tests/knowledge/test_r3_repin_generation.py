"""Verify the current R3 re-pinned descriptors against the landed source commit."""

import json
import shutil
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from tests.knowledge.pinned_library_fixtures import (
    HISTORY_COMMIT,
    REPIN_COMMIT,
    stage_library_atom,
)
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import allow

ATOMS = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/atoms"
REPO_ROOT = Path(__file__).resolve().parents[2]
NAMES = (
    "inference-optimization-casebook",
    "skill-evolution-playbook",
    "ascend-distributed-parallel",
    "ascend-performance-analysis",
    "optimization-search-policy",
    "dense-performance-evidence",
)
REPO = "https://github.com/InferMatrixLab/InferRSI"


@pytest.mark.parametrize("name", NAMES)
def test_current_r3_pin_builds_from_landed_sources(tmp_path, name):
    author = make_author_root(tmp_path)
    release = tmp_path / "release"
    shutil.copytree(RELEASE_ROOT, release)
    composition = ATOMS.parent / "compositions" / (name + ".json")
    shutil.copyfile(composition, author / "compositions" / composition.name)
    declaration = json.loads(composition.read_bytes())
    nodes = declaration["metadata"]["composition"]["nodes"]
    commits = set()
    for label in declaration["directory_resources"].values():
        descriptor = ATOMS / (nodes[label]["ref"].removeprefix("checkout:") + ".json")
        spec = json.loads(descriptor.read_bytes())
        span = spec["metadata"]["atom"]["source_span"]
        source = spec["metadata"]["sources"][span["source_index"]]
        commits.add(source["commit"])
        raw = stage_library_atom(descriptor, author, release)
        start, end = span["byte_range"]
        assert raw == (REPO_ROOT / source["path"]).read_bytes()[start:end]
    assert commits == {REPIN_COMMIT}
    target = tmp_path / "installed"
    generation = build_generation(
        author, target, permits=allow,
        source_roots={REPIN_COMMIT: release, HISTORY_COMMIT: release},
    )
    reader = InstalledGeneration(target, expected=generation)
    ref = "checkout:" + name
    _, bundle = reader.read_resolved(ref, revision=reader.catalog[ref]["revision"])
    assert {item["commit"] for item in bundle.metadata["sources"]
            if isinstance(item, dict) and item.get("repo") == REPO} == {REPIN_COMMIT}
    assert set(bundle.view()["resources"]) == set(declaration["directory_resources"])
    if name == "inference-optimization-casebook":
        assert any(path.endswith("/cases/epd-cold-provisioning.json") for path in bundle.content)
        assert any(path.endswith("/cases/h3-rejected-directions.json") for path in bundle.content)
    if name == "ascend-distributed-parallel":
        assert not any("awesome-ascend-communication-tests" in path for path in bundle.content)
    if name == "skill-evolution-playbook":
        assert any("papers-20261015/QA.md" in path for path in bundle.content)
