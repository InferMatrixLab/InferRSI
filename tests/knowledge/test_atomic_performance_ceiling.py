"""Reopen the released performance-ceiling guide and its attachments through the Reader."""

import json
import runpy
import shutil
from argparse import Namespace
from pathlib import Path, PurePosixPath

import pytest

from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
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

NAME = "performance-ceiling-analysis"
REF = "checkout:" + NAME
REPO = Path(__file__).resolve().parents[2]
LIBRARY = "src/inferrsi/knowledge/data/skill_library/"
PREFIX = f"playbooks/measurement/{NAME}/"
RELEASE = json.loads((FIXTURES / "playbook-domain-v0.3.4.json").read_bytes())["refs"][REF]
SPEC_FILE = ATOMS.parent / "compositions" / (NAME + ".json")
SOURCE_COMMIT = json.loads(SPEC_FILE.read_bytes())["metadata"]["sources"][0]["commit"]
UPDATED_PATHS = {
    PREFIX + "scripts/roofline.py",
    PREFIX + "references/roofline-contract.md",
    PREFIX + "references/sm90-sm100-operator-sol.json",
}


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = tmp_path_factory.mktemp("ceiling")
    author = make_author_root(root)
    snapshot = _io_path(root / "snapshot")
    shutil.copyfile(SPEC_FILE, author / "compositions" / SPEC_FILE.name)
    spec = json.loads(SPEC_FILE.read_bytes())
    nodes = spec["metadata"]["composition"]["nodes"]
    assert spec["directory_resources"].keys() == (
        RELEASE["required_resources"].keys() | {PREFIX + "references/sm90-sm100-operator-sol.json"}
    )
    for logical, label in spec["directory_resources"].items():
        atom = ATOMS / (nodes[label]["ref"].removeprefix("checkout:") + ".json")
        shutil.copyfile(atom, author / "atoms" / atom.name)
        (resource,) = json.loads(atom.read_bytes())["content"].values()
        raw = (ATOMS / resource["path"]).read_bytes()
        assert raw == (REPO / LIBRARY / logical).read_bytes()
        if logical not in UPDATED_PATHS:
            assert digest(raw) == RELEASE["required_resources"][logical]
        for dest in (author / "atoms" / resource["path"], snapshot / LIBRARY / logical):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
    target = root / "installed"
    generation = build_generation(
        author,
        target,
        permits=allow,
        source_roots={RELEASE_COMMIT: RELEASE_ROOT, SOURCE_COMMIT: snapshot},
    )
    return InstalledGeneration(target, expected=generation)


def test_original_paths_permissions_and_released_decision(installed):
    _, bundle = installed.read_resolved(REF, revision=installed.catalog[REF]["revision"])
    expected_resources = {
        path: digest((REPO / LIBRARY / path).read_bytes())
        for path in bundle.content
    }
    assert bundle.view()["resources"] == expected_resources
    assert len(bundle.content) == 27
    assert bundle.dependencies == RELEASE["dependencies"] == {}
    metadata = dict(bundle.metadata)
    metadata.pop("composition")
    metadata["sources"] = metadata["sources"][1:]
    assert metadata["state"] == "candidate" and metadata["empirical_validation"] == "not_run"
    layers = {}
    for level in ("L0", "L1", "L2", "L3"):
        result = select(installed, REF, level, 1_000_000)
        size = sum(map(len, result.bodies))
        assert result.receipt["status"] == "delivered" and result.receipt["body_bytes"] == size
        assert select(installed, REF, level, size) == result
        short = select(installed, REF, level, size - 1)
        assert_empty(short, "over_budget")
        assert short.receipt["required_bytes"] == size
        assert_empty(
            select(installed, REF, level, size, revision=RELEASE["revision"]),
            "unavailable_revision",
        )
        for denied in {REF, *(row["ref"] for row in result.receipt["delivered"])}:
            incomplete = select(
                installed, REF, level, size, permits=lambda pin, op: pin.ref != denied
            )
            assert_empty(incomplete, "permission_denied")
        for body, row in zip(result.bodies, result.receipt["delivered"], strict=True):
            lo, hi = row["source_byte_range"]
            path = row["source_path"].removeprefix(LIBRARY)
            assert body == bundle.content[path][lo:hi]
            assert row["source"]["commit"] == SOURCE_COMMIT
            assert row["source_range_verification"] == "verified_at_build"
            assert row["source_sha256"] == digest(body)
        layers[level] = result.bodies
    guide = RELEASE["entrypoint"]
    (decision,) = layers["L1"]
    assert bundle.content[guide].startswith(layers["L0"][0])
    assert layers["L2"][0] == decision and b"".join(layers["L2"]) == bundle.content[guide]
    assert layers["L3"] == tuple(bundle.content[path] for path in sorted(bundle.content))
    _, fields = _skill_search_source(decision.decode())
    card = DecisionSource(REF, RELEASE["revision"], "skill", guide, guide, fields).project()["card"]
    assert card["status"] == "partial" and card["missing_fields"] == ["validation"]
    assert len(canonical(card)) == RELEASE["card_bytes"] == 9794
    assert digest(canonical(card)) == RELEASE["card_sha256"]


def test_public_saved_material_flags_read_only_the_selected_resource(installed):
    cli = AtomicKnowledgeCLI(installed)
    revision = installed.catalog[REF]["revision"]
    alias = PREFIX + "references/acceptance-criteria.md"
    options = {
        "id": REF,
        "revision": revision,
        "skill_root": None,
        "store": None,
        "layer": None,
        "resource": alias,
        "material": True,
        "omit_resources": True,
        "finding": None,
        "compact": False,
        "max_bytes": 5917,
    }

    def read(**overrides):
        return cli.read(Namespace(**(options | overrides)))

    for omit in (False, True):
        reply = read(omit_resources=omit)
        assert reply == read(material=False, omit_resources=omit)
        assert reply["status"] == "delivered"
        raw = reply["content"].encode("utf-8")
        assert len(raw) == 5917
        assert digest(raw) == RELEASE["required_resources"][alias]
        assert reply["receipt"]["body_bytes"] == len(raw)
        assert reply["receipt"]["delivered"][0]["source"]["path"] == LIBRARY + alias

    for updated in sorted(UPDATED_PATHS):
        expected_raw = (REPO / LIBRARY / updated).read_bytes()
        reply = read(resource=updated, max_bytes=len(expected_raw), layer="L3", material=False)
        assert reply["status"] == "delivered"
        assert reply["content"].encode("utf-8") == expected_raw
        assert reply["receipt"]["delivered"][0]["source"]["commit"] == SOURCE_COMMIT
        assert reply["receipt"]["delivered"][0]["source_range_verification"] == "verified_at_build"

    short = read(max_bytes=5916)
    assert short["status"] == "over_budget"
    assert short["receipt"]["body_bytes"] == 0
    assert short["receipt"]["required_bytes"] == 5917
    assert short["receipt"]["delivered"] == []
    assert "content" not in short
    assert "content_resource" not in short
    assert read(resource="references/acceptance-criteria.md")["status"] == "resource_unavailable"
    assert read(revision=RELEASE["revision"])["status"] == "unavailable_revision"


def test_source_scope_and_navigation(installed):
    _, bundle = installed.read_resolved(REF, revision=installed.catalog[REF]["revision"])
    parents = bundle.metadata["sources"][1:]
    assert len(parents) == len(bundle.metadata["attribution"]) == 8
    assert [p["revision_precision"] for p in parents[:3]] == ["prefix"] * 3
    assert [p["license"] for p in parents[3:]] == [
        "UNKNOWN",
        "CC-BY-4.0",
        "MIT",
        "UNKNOWN",
        "Apache-2.0 with component-specific notices",
    ]
    nodes = bundle.metadata["composition"]["nodes"]
    for label, readset in [
        ("mooncake-prefix-reuse-feasibility", "mooncake-prefix-reuse-feasibility.md"),
        ("flexgen-offload-feasibility", "flexgen-offload-feasibility.md"),
        ("huggingarch-checkpoint-anchor", "huggingarch-checkpoint-anchor.md"),
        ("huggingarch-source-identity", "huggingarch-checkpoint-anchor.md"),
        ("xllm-pd-handoff", "xllm-pd-handoff.md"),
    ]:
        node = nodes[label]
        _, material = installed.read_resolved(node["ref"], revision=node["revision"])
        target = "references/" + readset
        assert material.metadata["sources"][1:] == [
            p for p in parents if p.get("readset") == target
        ]
        assert material.metadata["attribution"] == [
            p for p in bundle.metadata["attribution"] if p.get("readset") == target
        ]
    links = RELEASE["relative_guide_links"].values()
    outside = {link["path"] for link in links if not link["in_directory"]}
    assert len(outside) == 3 and outside.isdisjoint(bundle.content)
    assert NAME not in installed.skills
    assert nodes["roofline"]["ref"] == REF + ".roofline"
    assert nodes["roofline-contract"]["ref"] == REF + ".roofline-contract"
    assert nodes["sm90-sm100-operator-sol"]["ref"] == REF + ".sm90-sm100-operator-sol"


def test_released_roofline_calculator_and_example(installed, tmp_path):
    delivered = select(installed, REF, "L3", 1_000_000)
    contents = {
        PurePosixPath(item["source_path"]).name: body
        for item, body in zip(delivered.receipt["delivered"], delivered.bodies, strict=True)
        if item["source_path"].endswith((
            "/scripts/roofline.py",
            "/references/roofline-example.json",
            "/references/sm90-sm100-operator-sol.json",
        ))
    }
    script = tmp_path / "roofline.py"
    script.write_bytes(contents["roofline.py"])
    module = runpy.run_path(str(script))
    analyze = module["analyze"]
    operator_sol_gap = module["operator_sol_gap"]
    example = json.loads(contents["roofline-example.json"])
    result = analyze(**example)
    assert result["analysis_status"] == "COMPUTED" and result["evidence_basis"] == "synthetic"
    assert (
        result["analytical_limiting_factor"] == "memory"
        and result["conditional_runtime_floor_s"] == 10
    )
    sol_cases = json.loads(contents["sm90-sm100-operator-sol.json"])["cases"]
    sm90 = sol_cases["sm90_h200_fp8_gemm_prefill"]
    sm100 = sol_cases["sm100_b200_nvfp4_decode_gemv"]
    assert operator_sol_gap(
        sm90["workload"], sm90["hardware"], sm90["observation"]
    )["analysis_status"] == "COMPUTED"
    assert operator_sol_gap(
        sm100["workload"], sm100["hardware"], sm100["observation"]
    )["analysis_status"] == "COMPUTED"
    mismatch = operator_sol_gap(sm90["workload"], sm90["hardware"], sm100["observation"])
    assert mismatch["analysis_status"] == "INSUFFICIENT_EVIDENCE"
    assert mismatch["sol_utilization_ratio"] is None
    del example["hardware"]["bandwidth"]["value"]
    incomplete = analyze(**example)
    assert incomplete["analysis_status"] == "INSUFFICIENT_EVIDENCE"
    assert incomplete["conditional_runtime_floor_s"] is None
    example["hardware"]["bandwidth"]["value"] = -1
    with pytest.raises(ValueError):
        analyze(**example)
