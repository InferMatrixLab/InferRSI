"""Replay the released H3 checkout, its exported host files and its partial decision card."""

import json
import re
import shutil
from pathlib import PurePosixPath
from urllib.parse import urlsplit

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration, filesystem_root
from inferrsi.knowledge.catalog import _skill_search_source
from inferrsi.knowledge.decision_cards import DecisionSource
from tests.knowledge.pinned_library_fixtures import stage_library_atom
from tests.knowledge.test_atomic_casebooks import (
    ATOMS,
    RELEASE_COMMIT,
    assert_empty,
    canonical,
    digest,
    select,
)
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, file_bytes, make_author_root
from tests.knowledge.test_atomic_reader import allow

NAME = "audit-h3-runtime-residency"
REF = "checkout:" + NAME
SOURCE_COMMIT = "d04e50d9b4dd0e569f0bcb9ee306b19bb2430500"
LIBRARY = PurePosixPath("src/inferrsi/knowledge/data/skill_library")
# Frozen from the released v0.3.4 CLI, including the original caller and source paths.
LEGACY_REVISION = "sha256:3e0c1665c7957e8a4fd980146176c746a521ef972b267c420ba4be001d90520d"
RESOURCE_DIGEST = "94407e47eba9f86dd51e4a3ddacd3efba1a983033a72fee540c8a0f0293f388b"
MANIFEST_DIGEST = "ba6b4177887ea01de6fdd749baf9b539dbb912cd9b1aa85db1b0cb46f86a114e"
CARD_DIGEST = "67039f56e5b6b6a359f7ea2a41ecca03a7cea91497db682d610fec114be5e6d0"
GUIDE_PIN = "sha256:bb51729d551934b51c2f61d2b8d8e303687acba8bfcf4332d80b5d8321f2b396"


@pytest.fixture(scope="module")
def h3(tmp_path_factory):
    root = filesystem_root(tmp_path_factory.mktemp("h3-runtime"))
    authored = make_author_root(root)
    release = root / "release"
    shutil.copytree(RELEASE_ROOT, release)
    composition = ATOMS.parent / "compositions" / (NAME + ".json")
    shutil.copyfile(composition, authored / "compositions" / composition.name)
    declaration = json.loads(composition.read_bytes())
    paths = declaration["directory_resources"]
    nodes = declaration["metadata"]["composition"]["nodes"]
    checksums = {}
    for logical, node in paths.items():
        descriptor = ATOMS / (nodes[node]["ref"].removeprefix("checkout:") + ".json")
        raw = stage_library_atom(descriptor, authored, release)
        checksums[logical] = digest(raw)
    assert len(checksums) == 11 and digest(canonical(checksums)) == RESOURCE_DIGEST
    target = root / "installed"
    generation = build_generation(
        authored, target, permits=allow,
        source_roots={RELEASE_COMMIT: release, SOURCE_COMMIT: release},
    )
    installed = InstalledGeneration(target, expected=generation)
    _, bundle = installed.read_resolved(REF, revision=installed.catalog[REF]["revision"])
    return installed, bundle, target / "skills" / NAME


def test_checkout_preserves_the_target_pin_attribution_and_host_navigation(h3):
    installed, bundle, host = h3
    metadata = dict(bundle.metadata)
    nodes = metadata.pop("composition")["nodes"]
    original, *upstream = metadata["sources"]
    metadata["sources"] = upstream
    assert digest(canonical(metadata)) == MANIFEST_DIGEST
    assert installed.skills[NAME] == REF and not bundle.dependencies
    guide = metadata["entrypoint"]
    assert (original["commit"], original["path"]) == (SOURCE_COMMIT, (LIBRARY / guide).as_posix())
    assert original["sha256"] == digest(bundle.content[guide])
    assert nodes["original"] == {"ref": REF + ".directory-original", "revision": GUIDE_PIN}
    assert installed.catalog[REF + ".directory-original"]["revision"] == GUIDE_PIN
    assert metadata["state"] == "candidate" and metadata["empirical_validation"] == "not_run"
    assert metadata["sources"][0]["license"] == "MIT"
    assert [src["license"] for src in metadata["sources"] if src["type"] == "document"] == [
        "UNKNOWN"
    ] * 2
    assert metadata["required_resources"] == sorted(bundle.content)
    assert digest(canonical(bundle.view()["resources"])) == RESOURCE_DIGEST
    assert sum(map(len, bundle.content.values())) == 84_230
    assert file_bytes(host) == {
        PurePosixPath(path).relative_to(PurePosixPath(guide).parent).as_posix(): raw
        for path, raw in bundle.content.items()
    }
    for key, license_id, holder in (
        ("license", "MIT", b"2026 Salvatore Sanfilippo"),
        ("third-party-notices", "BSD-3-Clause", b"2010, Liu Liu"),
    ):
        pin = nodes[key]
        _, atom = installed.read_resolved(pin["ref"], revision=pin["revision"])
        assert atom.metadata["atom"]["license"] == license_id
        assert holder in atom.content[atom.metadata["entrypoint"]]
    assert (
        json.loads((host / "references/source-identity.json").read_bytes())["native_execution"]
        == "not_run"
    )

    links = []
    for document in host.rglob("*.md"):
        for href in re.findall(r"\[[^\]]*\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
            uri = urlsplit(href)
            if uri.scheme or uri.netloc:
                continue
            target = (document.parent / uri.path).resolve() if uri.path else document.resolve()
            assert target.is_relative_to(host.resolve()) and target.is_file(), (document, href)
            if uri.fragment:
                assert (
                    uri.fragment == "adaln-and-prepared-state"
                    and b"## AdaLN and prepared state" in target.read_bytes()
                )
            links.append(document)
    assert len(links) == 31 and links.count(host / "SKILL.md") == 8


def test_four_layers_preserve_old_judgment_order_budget_and_permissions(h3):
    installed, bundle, _ = h3
    layers = {}
    for level in ("L0", "L1", "L2", "L3"):
        result = select(installed, REF, level, 1_000_000)
        size = sum(map(len, result.bodies))
        assert result.receipt["status"] == "delivered" and size == result.receipt["body_bytes"] > 0
        assert select(installed, REF, level, size) == result
        short = select(installed, REF, level, size - 1)
        assert_empty(short, "over_budget")
        assert short.receipt["required_bytes"] == size
        assert_empty(
            select(installed, REF, level, size, revision=LEGACY_REVISION), "unavailable_revision"
        )
        for item, body in zip(result.receipt["delivered"], result.bodies, strict=True):
            path = PurePosixPath(item["source_path"]).relative_to(LIBRARY).as_posix()
            start, end = item["source_byte_range"]
            assert item["source_range_verification"] == "verified_at_build"
            assert (
                item["source"]["commit"] == SOURCE_COMMIT
                and bundle.content[path][start:end] == body
            )
            forbidden = item["ref"]
            assert_empty(
                select(installed, REF, level, size, permits=lambda pin, op: pin.ref != forbidden),
                "permission_denied",
            )
        layers[level] = result.bodies

    guide = bundle.metadata["entrypoint"]
    (navigation,) = layers["L0"]
    assert (
        NAME.encode() in navigation
        and bundle.content[guide].startswith(navigation)
        and b"metadata:" not in navigation
    )
    (decision,) = layers["L1"]
    _, fields = _skill_search_source(decision.decode())
    card = DecisionSource(REF, LEGACY_REVISION, "skill", guide, guide, fields).project()["card"]
    assert card["status"] == "partial" and card["missing_fields"] == ["validation"]
    assert (len(canonical(card)), digest(canonical(card))) == (8_791, CARD_DIGEST)
    assert layers["L2"][0] == decision and b"".join(layers["L2"]) == bundle.content[guide]
    assert layers["L3"] == tuple(
        bundle.content[path] for path in bundle.metadata["required_resources"]
    )
