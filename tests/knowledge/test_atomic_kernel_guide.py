"""Reopen the released kernel guide, including the Case files readable under its own identity."""

import json
import shutil
from pathlib import PurePosixPath

import pytest

from inferrsi.knowledge.atomic.knowledge_find import find
from inferrsi.knowledge.atomic.library import InstalledKnowledge
from inferrsi.knowledge.atomic.read_contract import PinnedRead
from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from inferrsi.knowledge.catalog import _skill_search_source
from inferrsi.knowledge.decision_cards import DecisionSource
from tests.knowledge.pinned_library_fixtures import stage_library_atom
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
from tools.plugins.plugin_bundle import _io_path

NAME = "kernel-writing-guide"
REF = "checkout:" + NAME
LIBRARY = "src/inferrsi/knowledge/data/skill_library/"
RELEASE = json.loads((FIXTURES / "playbook-domain-v0.3.4.json").read_bytes())["refs"][REF]
NATIVE_COMMIT = "d04e50d9b4dd0e569f0bcb9ee306b19bb2430500"
NATIVE_GUIDES = {
    "CANN Ascend C custom operator ACLNN": "cann-custom-operator-development.md",
    "vLLM-Ascend custom operator Torch Meta ACLGraph": "vllm-ascend-custom-operator-development.md",
}
GUIDE_DIRECTORY = PurePosixPath(RELEASE["entrypoint"]).parent
SCRIPT_GUIDES = ("triton_tail.py", "verify_kernel.py")


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = tmp_path_factory.mktemp("kernel-guide").resolve()
    author = make_author_root(root)
    pinned = _io_path(root / "native")
    spec_file = ATOMS.parent / "compositions" / (NAME + ".json")
    shutil.copyfile(spec_file, author / "compositions" / spec_file.name)
    spec = json.loads(spec_file.read_bytes())
    nodes = spec["metadata"]["composition"]["nodes"]
    assert spec["directory_resources"].keys() == RELEASE["required_resources"].keys() | {
        (GUIDE_DIRECTORY / "references" / filename).as_posix()
        for filename in NATIVE_GUIDES.values()
    } | {(GUIDE_DIRECTORY / "scripts" / filename).as_posix() for filename in SCRIPT_GUIDES}
    for logical, label in spec["directory_resources"].items():
        atom = ATOMS / (nodes[label]["ref"].removeprefix("checkout:") + ".json")
        source = json.loads(atom.read_bytes())["metadata"]["sources"][0]
        assert (source["commit"], source["path"]) == (NATIVE_COMMIT, LIBRARY + logical)
        stage_library_atom(atom, author, pinned)
    target = root / "installed"
    generation = build_generation(
        author, target, permits=allow,
        source_roots={RELEASE_COMMIT: RELEASE_ROOT, NATIVE_COMMIT: pinned},
    )
    return InstalledGeneration(target, expected=generation)


def test_original_paths_permissions_and_pinned_decision(installed):
    revision = installed.catalog[REF]["revision"]
    _, bundle = installed.read_resolved(REF, revision=revision)
    resources = bundle.view()["resources"]
    assert len(resources) == (
        len(RELEASE["required_resources"]) + len(NATIVE_GUIDES) + len(SCRIPT_GUIDES)
    )
    for path, expected in RELEASE["required_resources"].items():
        if path != RELEASE["entrypoint"]:
            assert resources[path] == expected
    assert bundle.dependencies == RELEASE["dependencies"] == {}
    metadata = dict(bundle.metadata)
    metadata.pop("composition")
    metadata["sources"] = metadata["sources"][1:]
    metadata["required_resources"] = sorted(RELEASE["required_resources"])
    assert (
        digest(canonical(metadata))
        == "5c4b64f60da59273392e9f3c8a1392f2e37ac64fb2c5bc5fc0d4180c8cde44f2"
    )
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
            assert row["source"]["commit"] == NATIVE_COMMIT
            assert row["source_range_verification"] == "verified_at_build"
            assert row["source_sha256"] == digest(body)
        layers[level] = result.bodies
    guide = RELEASE["entrypoint"]
    (decision,) = layers["L1"]
    assert bundle.content[guide].startswith(layers["L0"][0])
    assert layers["L2"][0] == decision and b"".join(layers["L2"]) == bundle.content[guide]
    assert layers["L3"] == tuple(bundle.content[path] for path in sorted(bundle.content))
    _, fields = _skill_search_source(decision.decode())
    card = DecisionSource(REF, revision, "skill", guide, guide, fields).project()["card"]
    assert card["status"] == "partial" and card["missing_fields"] == ["validation"]
    read = InstalledKnowledge(installed).read(PinnedRead(REF, revision, layer="L1"))
    assert read["card"]["revision"] == revision
    assert read["card"]["decision"] == card["decision"]


@pytest.mark.parametrize(("query", "filename"), NATIVE_GUIDES.items())
def test_find_and_read_native_guide_at_result_revision(installed, query, filename):
    knowledge = InstalledKnowledge(installed)
    corpus = knowledge.corpus(("skill",), backend="ascend")
    result = find(query, corpus, render=knowledge.find_view)
    (hit,) = [row for row in result["items"] if row.get("read_args", [])[:2] == ["read", REF]]
    command, ref, _, revision, *_ = hit["read_args"]
    assert (command, ref, revision) == ("read", REF, installed.catalog[REF]["revision"])
    path = (GUIDE_DIRECTORY / "references" / filename).as_posix()
    read = knowledge.read(PinnedRead(ref, revision, layer="L3", resource=path))
    assert read["status"] == "delivered" and read["content_resource"] == path
    assert read["receipt"]["delivered"][0]["source"]["commit"] == NATIVE_COMMIT
    _, bundle = installed.read_resolved(ref, revision=revision)
    assert read["content"].encode() == bundle.content[path]


def test_kernel_guide_reuses_case_bytes_and_preserves_source_rights(installed):
    _, bundle = installed.read_resolved(REF, revision=installed.catalog[REF]["revision"])
    directory = PurePosixPath(RELEASE["entrypoint"]).parent
    manifest = json.loads((ATOMS.parent / "compositions" / (NAME + ".json")).read_bytes())
    nodes = bundle.metadata["composition"]["nodes"]
    shared = {
        "sglang-gdn-source-contract.json": "sglang-gdn-source-contract.original",
        "sglang-gdn-source-contract.md": "sglang-gdn-source-contract.guide",
        "vllm-gdn-causal-conv-contract.md": "vllm-gdn-source-contract.causal-conv",
        "vllm-gdn-source-contract.json": "vllm-gdn-source-contract.original",
        "vllm-gdn-source-contract.md": "vllm-gdn-source-contract.guide",
    }
    for path, label in manifest["directory_resources"].items():
        resource = PurePosixPath(path)
        if resource.parent != directory / "cases" or resource.name not in shared:
            continue
        pin = nodes[label]
        _, atom = installed.read_resolved(pin["ref"], revision=pin["revision"])
        assert list(atom.content.values()) == [bundle.content[path]]
        old = json.loads((ATOMS / f"case.{shared[resource.name]}.json").read_bytes())["metadata"]
        assert atom.metadata["atom"] == old["atom"]
        assert atom.metadata["sources"][0]["path"] == old["sources"][0]["path"] == LIBRARY + path
        assert atom.metadata["attribution"] == old["attribution"]
    credits = bundle.metadata["attribution"]
    assert [credit.get("license") for credit in credits] == [
        "BSD-3-Clause", None, "Apache-2.0", "Apache-2.0", "Apache-2.0", "UNKNOWN",
    ]
    assert bundle.metadata["sources"][1:] == [
        {**credit, "revision_precision": "full"} for credit in credits
    ]
    references = directory / "references"
    sources = json.loads(bundle.content[(references / "sglang-gdn-source-files.json").as_posix()])
    notice = bundle.content[(references / "licenses/sglang-LICENSE.md").as_posix()]
    (listed,) = [row for row in sources["files"] if row["path"] == "LICENSE"]
    assert len(notice) == listed["bytes"] == 11346 and digest(notice) == listed["sha256"]
    assert sources["commit"] == credits[4]["commit"] and sources["execution"] == "not_run"
    pplx = json.loads(bundle.content[(references / "pplx-gdn-caller-context.json").as_posix()])
    assert pplx["commit"] == credits[5]["commit"] and pplx["license"] == "UNKNOWN"
    assert pplx["relationship"] == "bounded_caller_context"
    assert pplx["empirical_validation"] == "not_run"
    akg = bundle.content[(references / "akg-affine-tail-guards.md").as_posix()]
    assert b"5aa15f3fe4d856eb60cd3b27447e04f5f1fb4dff" in akg
    assert b"Copyright 2019" in akg and b"Huawei Technologies" in akg

    links = RELEASE["relative_guide_links"].values()
    inside = [link["path"] for link in links if link["in_directory"]]
    outside = [link["path"] for link in links if not link["in_directory"]]
    assert len(inside) == 10 and set(inside).issubset(bundle.content)
    assert len(set(outside)) == 3 and set(outside).isdisjoint(bundle.content)
    assert NAME not in installed.skills
