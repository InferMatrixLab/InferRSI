"""Check the migrated vLLM package provenance guide in an installed generation."""

import hashlib
import shutil
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from inferrsi.knowledge.atomic_package_bindings import (
    PackageOriginal,
    bind_shared_package_originals,
)
from inferrsi.knowledge.atomic_reader import AtomicReader, AtomPin, AtomUse
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import RELEASE, allow

KNOWLEDGE_ROOT = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge"
ATOM_ID = "engine-directory.vllm.repo-provenance-guide.original"
ATOM_PATH = Path("engines/vllm/references/repo-provenance.md")
PACKAGE_PATH = "data/skill_library/systems/engines/vllm/references/repo-provenance.md"
SOURCE_PATH = f"src/inferrsi/knowledge/{PACKAGE_PATH}"
ACTUAL_RELEASE = "e2f3be102c66c358803ed2186ed67bf627ebcbdf"
BODY_BYTES = 3261
BODY_SHA256 = "6e841c38c35ff2cd6ff8139cb1a6c8f75701647897f1089a94a5c62928609941"


@pytest.fixture()
def installed_guide(tmp_path):
    authors = make_author_root(tmp_path)
    release = tmp_path / "release"
    shutil.copytree(RELEASE_ROOT, release)
    atoms = KNOWLEDGE_ROOT / "atoms"
    descriptor = f"{ATOM_ID}.json"
    shutil.copyfile(atoms / descriptor, authors / "atoms" / descriptor)
    raw = (atoms / ATOM_PATH).read_bytes()
    assert len(raw) == BODY_BYTES
    assert hashlib.sha256(raw).hexdigest() == BODY_SHA256
    for destination in (authors / "atoms" / ATOM_PATH, release / SOURCE_PATH):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    target = tmp_path / "installed"
    generation = build_generation(
        authors, target, source_roots={RELEASE: release, ACTUAL_RELEASE: release}, permits=allow
    )
    installed = InstalledGeneration(target, expected=generation)
    ref = f"package:{ATOM_ID}"
    pin = AtomPin(ref, installed.catalog[ref]["revision"])
    original = PackageOriginal(PACKAGE_PATH, SOURCE_PATH, BODY_BYTES, BODY_SHA256)
    uses = bind_shared_package_originals(installed, (original,), {PACKAGE_PATH: pin})
    return installed, uses, raw


def test_vllm_provenance_guide_preserves_the_old_package_resource(installed_guide):
    installed, uses, raw = installed_guide
    assert len(uses) == 1
    assert uses[0].path == (PACKAGE_PATH,)
    assert f"checkout:{ATOM_ID}" not in installed.catalog
    assert ATOM_ID not in installed.skills

    reader = AtomicReader(installed, permits=allow)
    result = reader.read_group(
        uses, max_bytes=BODY_BYTES, context={}, operations=("retain", "redistribute")
    )
    assert result.bodies == (raw,)
    assert result.receipt["status"] == "delivered"
    assert result.receipt["body_bytes"] == BODY_BYTES
    (receipt,) = result.receipt["delivered"]
    assert receipt["ref"] == f"package:{ATOM_ID}"
    assert receipt["revision"] == uses[0].pin.revision
    assert receipt["layer"] == "L3"
    assert receipt["source"]["path"] == SOURCE_PATH
    assert receipt["source"]["commit"] == ACTUAL_RELEASE
    assert receipt["source_byte_range"] == [0, BODY_BYTES]
    assert receipt["source_range_verification"] == "verified_at_build"
    assert receipt["sha256"] == BODY_SHA256


def test_vllm_provenance_guide_denies_partial_and_unavailable_delivery(installed_guide):
    installed, uses, _ = installed_guide
    reader = AtomicReader(installed, permits=allow)
    over = reader.read_group(uses, max_bytes=BODY_BYTES - 1, context={})
    assert over.bodies == ()
    assert over.receipt == {
        "status": "over_budget",
        "body_bytes": 0,
        "delivered": [],
        "required_bytes": BODY_BYTES,
    }

    (use,) = uses
    stale = AtomUse(AtomPin(use.pin.ref, "sha256:" + "0" * 64), use.path)
    unavailable = reader.read_group((stale,), max_bytes=BODY_BYTES, context={})
    assert unavailable.bodies == ()
    assert unavailable.receipt["status"] == "unavailable_revision"
    assert unavailable.receipt["delivered"] == []


@pytest.mark.parametrize("operation", ["read", "retain", "redistribute"])
def test_vllm_provenance_guide_checks_each_requested_operation(installed_guide, operation):
    installed, uses, _ = installed_guide
    reader = AtomicReader(installed, permits=lambda _pin, op: op != operation)
    denied = reader.read_group(
        uses, max_bytes=BODY_BYTES, context={}, operations=(operation,)
    )
    assert denied.bodies == ()
    assert denied.receipt["status"] == "permission_denied"
    assert denied.receipt["delivered"] == []
