"""Replay the video diffusion and weight loading Playbooks from the v0.3.4 release."""

import json
import shutil
import subprocess
import sys
from pathlib import PurePosixPath

import pytest

from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from inferrsi.knowledge.catalog import _skill_search_source
from inferrsi.knowledge.decision_cards import DecisionSource
from tests.knowledge.pinned_library_fixtures import (
    revise_composition_nodes,
    stage_historical_atom,
    stage_historical_composition,
    stage_v034_skill_registry,
)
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

VIDEO = "checkout:video-diffusion-optimization"
WEIGHTS = "checkout:weight-loading-optimization"
METADATA_SHA256 = {
    VIDEO: "a6414ae5a6c3e0d87f88ad3d81198b3cf0f41bea156430daee9026b18f7ad5eb",
    WEIGHTS: "605fc2ccbbf5124b570d323e97dac5f7e0b89f0827cffc139cbb5d78acd6b3bd",
}
RELEASE = json.loads((FIXTURES / "playbook-domain-v0.3.4.json").read_bytes())["refs"]
LIBRARY = "src/inferrsi/knowledge/data/skill_library/"

WEIGHTS_HISTORICAL_TITLE = (
    'Optimize the serving-level weight load path from storage to device: judge the '
    'load path on four dimensions (source, format, placement, duplication), account '
    'startup fixed overhead separately from per-request cost with bytes-and-counts '
    'lines and hit-criteria warmup validation, verify sharded weight downloads '
    'against the safetensors index, apply device-side weight prefetch only on '
    'profiled memory-bound hot spots, and order CPU-tier offload candidates by change '
    'surface. Includes source-scoped disk-loading modes, pinned staging, synchronous '
    'checkpoint save semantics and fastsafetensors broadcast/scatter/coalesced '
    'delivery; also audit streamed expert-cache byte correctness and begin/end '
    'overlap contracts. Use when startup/loading latency dominates or a streamed '
    'expert-cache change needs correctness verification; route DCP asynchronous save '
    'performance and distributed recovery validity to their separate skills.\n'
)

WEIGHTS_HISTORICAL_SCOPE = (
    'Diagnosing the serving-level weight load path from storage to device and '
    'choosing changes to it when startup or loading latency dominates: locating the '
    'cost by source, format, placement and duplication, accounting once-per-process '
    'loading and warmup apart from per-request cost, verifying sharded downloads, '
    'restricting device-side prefetch to profiled memory-bound hot spots and ordering '
    'CPU-tier offload; also covers source-scoped disk-loading modes, pinned staging, '
    'synchronous checkpoint save semantics, fastsafetensors '
    'broadcast/scatter/coalesced delivery and the separation of model preparation '
    'from serving. Request-time host overhead belongs to host-overhead-profiling, DCP '
    'asynchronous save performance to dcp-async-save-performance and distributed '
    'recovery validity to checkpoint-recovery-consistency; for disk-streamed routed '
    'experts, audit independent byte identity, resident/pending slot ownership, '
    'ordered accumulation and actual oracle callback coverage; the DeepSeek source '
    'slice describes POSIX storage, C/OpenMP and pthread ownership; target validation '
    'must identify its actual direct/buffered and reader-pool paths'
)

WEIGHTS_HISTORICAL_REVISION = (
    "sha256:bef0cadbf89563b84740b1eac940e97f35f1335f71534eb916b33165d7d3d06a"
)
WEIGHTS_HISTORICAL_NODES = {
    "checkout:weight-loading-optimization.original.decision":
        "sha256:6a6bc57fc80c405dadd4d578ccecabef84d77999e1e6c1cb36570993b653e6db",
    "checkout:weight-loading-optimization.deepseek-expert-cache-oracles":
        "sha256:276bdf99748b5bcee0791a2e32fe40c9d792eaa4d9cd91f7c40cca584d264735",
    "checkout:weight-loading-optimization.deepseek-expert-cache-source":
        "sha256:3ec493ec9c560277113fd7d80db34e7e8c935a6cf1d839da39339f99266d4631",
    "checkout:weight-loading-optimization.fastsafetensors-transfer-readset":
        "sha256:48073ef79f67a360301aab61abc2bfa974c6a79fb9efd723c8861b0da4fe00a7",
    "checkout:weight-loading-optimization.flare-preparation-boundary":
        "sha256:fa7543eb1b7d4e2f49003cd6d5c0a16cd932018b0ea30be9c1bb93f7591c64c7",
    "checkout:weight-loading-optimization.llama-loading-readset":
        "sha256:6cda6bd15fd3126648e6d2cb06ae6af8d738830d2d41940cdabafdbfb7e0a1ea",
    "checkout:weight-loading-optimization.original.navigation":
        "sha256:c288603970f02ef08ee3f3ebf5c23084eba0f2f4592807ccd4017d75baebc8c4",
    "checkout:weight-loading-optimization.original":
        "sha256:ff8f9b4fba69352382301af6c926c81ece62b43db05772f96c4389e48f76f730",
    "checkout:weight-loading-optimization.original.procedure":
        "sha256:2232542c416853be806983d9cdf1f1899cd57b0302a6c56fa3650d108f6a75a5",
}


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    root = tmp_path_factory.mktemp("optimization")
    author = make_author_root(root)
    release = root / "release"
    shutil.copytree(RELEASE_ROOT, release)
    stage_v034_skill_registry(author, release)
    task = author / "compositions/task-accuracy.json"
    spec = json.loads(task.read_bytes())
    spec["metadata"]["composition"]["skill"]["frontmatter"] = "host.yaml"
    spec["content"] = {"host.yaml": {"text": (
        "---\nname: task-accuracy\ndescription: Inspect the fixture.\n"
        "discovery_role: task-entry\n---\n"
    )}}
    task.write_bytes(canonical(spec))
    for ref in (VIDEO, WEIGHTS):
        composition = ATOMS.parent / "compositions" / (ref.removeprefix("checkout:") + ".json")
        spec = stage_historical_composition(composition, author)
        bindings = spec["directory_resources"]
        assert bindings.keys() == RELEASE[ref]["required_resources"].keys()
        nodes = spec["metadata"]["composition"]["nodes"]
        for logical, node in bindings.items():
            descriptor = ATOMS / (nodes[node]["ref"].removeprefix("checkout:") + ".json")
            raw = stage_historical_atom(descriptor, author, release)
            assert digest(raw) == RELEASE[ref]["required_resources"][logical]
        revise_composition_nodes(author, release, spec, composition)
    target = root / "installed"
    generation = build_generation(
        author, target, permits=allow, source_roots={RELEASE_COMMIT: release}
    )
    return InstalledGeneration(target, expected=generation)


def test_registered_find_and_skills_share_verified_guides(installed, monkeypatch):
    cli = AtomicKnowledgeCLI(installed)
    task = "task-accuracy"
    task_registration = cli.catalog[cli.skills.owners[task]]["skill_registration"]
    assert task_registration["discovery_role"] == "task-entry"
    names = {row["name"] for row in cli.skills.records()}
    name = WEIGHTS.removeprefix("checkout:")
    assert {name, task} <= names
    assert "analysis-example" not in names
    assert cli.skills.show(task)["instructions"]
    shown = cli.skills.show(name)
    assert "references/llama-loading-readset.md" in shown["resources"]
    guide = RELEASE[WEIGHTS]["entrypoint"]
    _, owner = installed.read_resolved(WEIGHTS, revision=installed.catalog[WEIGHTS]["revision"])
    assert shown["instructions"].strip() in owner.content[guide].decode("utf-8")
    path = "references/llama-loading-readset.md"
    resource = cli.skills.resource(name, path, reference=False)
    assert resource.read_bytes() == owner.content[guide.removesuffix("SKILL.md") + path]
    with pytest.raises(ValueError, match="Undeclared"):
        cli.skills.resource(name, path, reference=True)
    for scope, refs in [
        ({"repo": "inferrsi", "tier": "contribution", "scenario": "unrelated"}, {WEIGHTS, VIDEO}),
        ({"repo": "pytorch"}, set()), ({"tier": "peer"}, set()),
    ]:
        assert {doc.qualified for doc in cli.corpus(("skill",), **scope).documents} == refs
    with pytest.raises(ValueError):
        cli.skills.resource(name, "../other.md", reference=False)
    denied = owner.metadata["composition"]["resource_aliases"][guide]
    node = owner.metadata["composition"]["nodes"][denied]
    monkeypatch.setattr(cli.reader, "permits", lambda pin, op: pin.ref != node["ref"])
    assert name not in {row["name"] for row in cli.skills.records()}
    with pytest.raises(ValueError, match="unavailable"):
        cli.skills.show(name)
    allowed = cli.corpus(("skill",), repo="inferrsi").documents
    assert WEIGHTS not in {doc.qualified for doc in allowed}


@pytest.mark.parametrize("ref", [VIDEO, WEIGHTS])
def test_released_directory_and_all_four_layers(installed, ref):
    old = RELEASE[ref]
    _, bundle = installed.read_resolved(ref, revision=installed.catalog[ref]["revision"])
    assert bundle.dependencies == old["dependencies"] == {}
    assert bundle.view()["resources"] == old["required_resources"]
    metadata = dict(bundle.metadata)
    metadata.pop("composition")
    metadata["sources"] = metadata["sources"][1:]
    assert digest(canonical(metadata)) == METADATA_SHA256[ref]
    entry = old["entrypoint"]
    layers = {}
    for level in ("L0", "L1", "L2", "L3"):
        result = select(installed, ref, level, 1_000_000)
        assert result.receipt["status"] == "delivered"
        size = sum(map(len, result.bodies))
        assert result.receipt["body_bytes"] == size
        assert select(installed, ref, level, size) == result
        short = select(installed, ref, level, size - 1)
        assert_empty(short, "over_budget")
        assert short.receipt["required_bytes"] == size
        assert_empty(
            select(installed, ref, level, size, revision=old["revision"]), "unavailable_revision"
        )
        for item, body in zip(result.receipt["delivered"], result.bodies, strict=True):
            lo, hi = item["source_byte_range"]
            path = item["source_path"].removeprefix(LIBRARY)
            assert bundle.content[path][lo:hi] == body
            assert (
                item["source"]["commit"] == RELEASE_COMMIT and digest(body) == item["source_sha256"]
            )
            assert item["source_range_verification"] == "verified_at_build"
        for denied in {ref, *(item["ref"] for item in result.receipt["delivered"])}:
            failure = select(installed, ref, level, size, permits=lambda pin, op: pin.ref != denied)
            assert_empty(failure, "permission_denied")
        layers[level] = result.bodies
    assert bundle.content[entry].startswith(layers["L0"][0])
    (decision,) = layers["L1"]
    _, fields = _skill_search_source(decision.decode())
    card = DecisionSource(ref, old["revision"], "skill", entry, entry, fields).project()["card"]
    assert card["status"] == old["status"] == "partial"
    assert card["missing_fields"] == old["missing_fields"]
    assert (len(canonical(card)), digest(canonical(card))) == (
        old["card_bytes"],
        old["card_sha256"],
    )
    assert layers["L2"][0] == decision and b"".join(layers["L2"]) == bundle.content[entry]
    assert layers["L3"] == tuple(bundle.content[path] for path in sorted(bundle.content))


@pytest.mark.parametrize(("ref", "external_links"), [(VIDEO, 2), (WEIGHTS, 3)])
def test_navigation_does_not_grant_target_content(installed, ref, external_links):
    old = RELEASE[ref]
    _, bundle = installed.read_resolved(ref, revision=installed.catalog[ref]["revision"])
    links = tuple(old["relative_guide_links"].values())
    assert sum(not link["in_directory"] for link in links) == external_links
    for link in links:
        assert (link["path"] in bundle.content) == link["in_directory"]
    assert ref not in installed.skills.values()


def test_weight_reference_credits_stay_with_their_source(installed):
    _, guide = installed.read_resolved(WEIGHTS, revision=installed.catalog[WEIGHTS]["revision"])
    credits = {row["readset"]: row for row in guide.metadata["attribution"]}
    upstreams = {row["readset"]: row for row in guide.metadata["sources"][1:]}
    assert len(credits) == len(upstreams) == 4
    nodes = guide.metadata["composition"]["nodes"]
    for path in sorted(guide.content.keys() - {guide.metadata["entrypoint"]}):
        leaf = PurePosixPath(path)
        node = nodes[leaf.stem]
        _, atom = installed.read_resolved(node["ref"], revision=node["revision"])
        readset = "references/" + leaf.name
        if leaf.name == "deepseek-expert-cache-source.json":
            readset = "references/deepseek-expert-cache-oracles.md"
        assert atom.metadata["attribution"] == [credits[readset]]
        assert atom.metadata["sources"][1:] == [upstreams[readset]]
        assert credits[readset]["commit"] == upstreams[readset]["commit"]
        denied = select(
            installed,
            WEIGHTS,
            "L3",
            1_000_000,
            operations={"redistribute"},
            permits=lambda pin, op: (pin.ref, op) != (node["ref"], "redistribute"),
        )
        assert_empty(denied, "permission_denied")


def test_video_evaluator_accepts_the_delivered_template_and_reports_invalid_json(
    installed, tmp_path
):
    delivery = select(installed, VIDEO, "L3", 1_000_000)
    bodies = {
        PurePosixPath(row["source_path"]).name: body
        for row, body in zip(delivery.receipt["delivered"], delivery.bodies, strict=True)
    }
    script = tmp_path / "evaluate_target.py"
    script.write_bytes(bodies["evaluate_target.py"])
    for payload, code, verdict in (
        (bodies["campaign.template.json"], 0, "PASS"),
        (b"{", 2, "INVALID"),
    ):
        call = subprocess.run(
            [sys.executable, "-I", str(script), "-"], input=payload, capture_output=True
        )
        assert call.returncode == code and call.stderr == b""
        assert json.loads(call.stdout)["verdict"] == verdict


def test_historical_weight_loading_metadata_and_revisions(installed):
    assert installed.catalog[WEIGHTS]["revision"] == WEIGHTS_HISTORICAL_REVISION
    _, bundle = installed.read_resolved(WEIGHTS, revision=WEIGHTS_HISTORICAL_REVISION)
    nodes = bundle.metadata["composition"]["nodes"]
    assert {
        node["ref"]: node["revision"] for node in nodes.values()
    } == WEIGHTS_HISTORICAL_NODES
    for descriptor in sorted(ATOMS.glob("weight-loading-optimization*.json")):
        ref = "checkout:" + descriptor.stem
        _, atom = installed.read_resolved(ref, revision=WEIGHTS_HISTORICAL_NODES[ref])
        assert atom.metadata["applicability"]["scope"] == WEIGHTS_HISTORICAL_SCOPE
        if ref == WEIGHTS + ".original":
            assert atom.metadata["title"] == WEIGHTS_HISTORICAL_TITLE
