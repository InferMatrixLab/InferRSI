"""Build the rolled directory descriptors against their current pinned sources."""

import json
import shutil
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration, filesystem_root
from tests.knowledge.pinned_library_fixtures import stage_library_atom
from tests.knowledge.test_atomic_casebooks import ATOMS, RELEASE_COMMIT, digest
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import allow

REPO = Path(__file__).resolve().parents[2]
LIBRARY = "src/inferrsi/knowledge/data/skill_library/"
LANDED_COMMIT = "d04e50d9b4dd0e569f0bcb9ee306b19bb2430500"
EXPECTED = {
    "ascend-optimization-casebook": (LANDED_COMMIT, 1),
    "audit-h3-runtime-residency": (LANDED_COMMIT, 11),
    "diagnose-attention-bottlenecks": (LANDED_COMMIT, 10),
    "diagnose-inference-bottleneck": (LANDED_COMMIT, 2),
    "kernel-writing-guide": (LANDED_COMMIT, 21),
    "performance-ceiling-analysis": ("d608a8bce3e7192e7da53528336a4b3d27533ddb", 27),
    "reason-blackwell-kernels": (LANDED_COMMIT, 9),
    "reason-hopper-kernels": (LANDED_COMMIT, 12),
    "reason-moe-kernels": (LANDED_COMMIT, 9),
    "vllm-ascend": (LANDED_COMMIT, 12),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_rolled_directory_builds_from_its_current_pins(tmp_path, name):
    commit, resource_count = EXPECTED[name]
    root = filesystem_root(tmp_path)
    author = make_author_root(root)
    composition = ATOMS.parent / "compositions" / f"{name}.json"
    spec = json.loads(composition.read_bytes())
    assert spec["metadata"]["sources"][0]["commit"] == commit
    shutil.copyfile(composition, author / "compositions" / composition.name)
    pinned = root / "pinned"
    nodes = spec["metadata"]["composition"]["nodes"]
    assert len(spec["directory_resources"]) == resource_count
    for logical, label in spec["directory_resources"].items():
        node = nodes[label]
        assert node["ref"].startswith("checkout:")
        atom = ATOMS / (node["ref"].removeprefix("checkout:") + ".json")
        raw = stage_library_atom(atom, author, pinned)
        assert raw == (REPO / LIBRARY / logical).read_bytes()

    destination = root / "installed"
    seal = build_generation(
        author, destination, permits=allow,
        source_roots={RELEASE_COMMIT: RELEASE_ROOT, commit: pinned},
    )
    installed = InstalledGeneration(destination, expected=seal)
    ref = "checkout:" + name
    _, bundle = installed.read_resolved(ref, revision=installed.catalog[ref]["revision"])
    assert bundle.metadata["sources"][0]["commit"] == commit
    for logical, label in spec["directory_resources"].items():
        assert bundle.content[logical] == (REPO / LIBRARY / logical).read_bytes()
        assert bundle.view()["resources"][logical] == digest(bundle.content[logical])
        node = nodes[label]
        assert installed.catalog[node["ref"]]["revision"] == node["revision"]

    grant = json.loads((REPO / ".github/release-knowledge/grant.json").read_text(encoding="utf-8"))
    assert grant["pins"][ref] == installed.catalog[ref]["revision"]
    for node in nodes.values():
        assert grant["pins"][node["ref"]] == node["revision"]


def test_rolled_directories_bind_only_rolling_members():
    for name in EXPECTED:
        spec = json.loads((ATOMS.parent / "compositions" / f"{name}.json").read_bytes())
        refs = {
            spec["metadata"]["composition"]["nodes"][label]["ref"]
            for label in spec["directory_resources"].values()
        }
        assert all(".7ad48dfd." not in ref and ".363c551f." not in ref for ref in refs)
    h3 = json.loads((ATOMS.parent / "compositions/audit-h3-runtime-residency.json").read_bytes())
    assert h3["metadata"]["composition"]["nodes"]["original"]["ref"] == (
        "checkout:audit-h3-runtime-residency.directory-original"
    )
    guide = json.loads((ATOMS.parent / "compositions/kernel-writing-guide.json").read_bytes())
    assert "playbooks/optimization/kernel-writing-guide/scripts/triton_tail.py" in guide[
        "directory_resources"
    ]
    assert "playbooks/optimization/kernel-writing-guide/scripts/verify_kernel.py" in guide[
        "directory_resources"
    ]
