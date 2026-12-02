"""Install the library guide and index distributed as package material in v0.3.4."""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import PUBLIC_TASKS, InstalledGeneration
from inferrsi.knowledge.atomic_package_bindings import (
    PackageOriginal,
    bind_shared_package_originals,
)
from inferrsi.knowledge.atomic_package_projection import (
    FrozenPackageCaller,
    FrozenPackageMaterial,
    PackageCaller,
    PackageProjection,
)
from inferrsi.knowledge.atomic_reader import AtomicReader, AtomPin, AtomUse
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import RELEASE, allow

ATOMS = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/atoms"
SOURCE = "src/inferrsi/knowledge/data/skill_library/"
# SHA-256 and byte lengths from the released package material receipts.
ORIGINALS = (
    (
        "skill-library.v0-3-4.readme",
        "README.md",
        "library-guide.md",
        27_545,
        "f1bc0b65faba73511e32fd5750c468e0a0218e8863a3e674a396d498c83436c2",
    ),
    (
        "skill-library.v0-3-4.index",
        "skill-index.json",
        "library-index.json",
        11_203,
        "d243e2ae44c7badc8e68788153de35fe6ac31de618b7499fef6339eadf396871",
    ),
)
ROUTE = (
    "task-accuracy-route-card",
    "tasks/inference-task-router/references/routes/accuracy.json",
    "body.json",
    1411,
    "5a672842ec26262d8827f7ce8d92de9bd956859ff5244189c0519b8f0dd188e3",
)
PACKAGE_ORIGINALS = tuple(
    PackageOriginal("data/skill_library/" + original, SOURCE + original, length, digest)
    for _, original, _, length, digest in ORIGINALS
)


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    root = tmp_path_factory.mktemp("library-snapshot")
    authors = make_author_root(root)
    release = root / "release"
    shutil.copytree(RELEASE_ROOT, release)
    for identity, original, entrypoint, length, digest in (*ORIGINALS, ROUTE):
        descriptor = identity + ".json"
        author = json.loads((ATOMS / descriptor).read_bytes())
        body = author["content"][entrypoint]
        if "path" in body:
            relative = body["path"]
            raw = (ATOMS / relative).read_bytes()
            path = authors / "atoms" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        else:
            raw = body["text"].encode("utf-8")
        assert len(raw) == length and hashlib.sha256(raw).hexdigest() == digest
        shutil.copyfile(ATOMS / descriptor, authors / "atoms" / descriptor)
        path = release / SOURCE / original
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    target = root / "installed"
    generation = build_generation(authors, target, source_roots={RELEASE: release}, permits=allow)
    installed = InstalledGeneration(target, expected=generation)
    pins = {}
    for (identity, *_), original in reversed(list(zip(ORIGINALS, PACKAGE_ORIGINALS, strict=True))):
        ref = "package:" + identity
        pins[original.alias] = AtomPin(ref, installed.catalog[ref]["revision"])
    return installed, pins, target


def _frozen_material(body: bytes) -> FrozenPackageMaterial:
    return FrozenPackageMaterial(len(body), hashlib.sha256(body).hexdigest())


def _projection_caller(name: str, digit: str) -> PackageCaller:
    pin = AtomPin(f"package:{name}", "sha256:" + digit * 64)
    record = json.dumps({"id": name}).encode()
    l1 = json.dumps({"ref": pin.ref, "revision": pin.revision, "status": "partial"}).encode()
    return PackageCaller(pin, record, _frozen_material(record), l1, _frozen_material(l1))


def _frozen_caller(
    caller: PackageCaller, document: PackageOriginal | None = None
) -> FrozenPackageCaller:
    return FrozenPackageCaller(caller.pin, caller.record_receipt, caller.l1_receipt, document)


def test_projection_preserves_record_identity_and_package_order(snapshot):
    installed, pins, _ = snapshot
    first = _projection_caller("first", "a")
    second = _projection_caller("second", "b")
    projection = PackageProjection(
        installed,
        PACKAGE_ORIGINALS,
        pins,
        (first, second),
        frozen_callers=(_frozen_caller(first), _frozen_caller(second)),
        permits=lambda *args: True,
        permits_atom=lambda *args: True,
    )
    options = {"revision": first.pin.revision, "layer": "L3", "context": {}}
    record_alias = "record.json"
    for caller in (first, second):
        own_record = projection.read_selection(
            caller.pin.ref,
            revision=caller.pin.revision,
            layer="L3",
            resource=record_alias,
            max_bytes=len(caller.record),
            context={},
        )
        assert own_record.receipt["status"] == "delivered"
        assert own_record.bodies == (caller.record,)
    budget = 38748 + len(first.record)
    full = projection.read_selection(first.pin.ref, max_bytes=budget, **options)
    assert full.receipt["status"] == "delivered"
    assert full.bodies[-1] == first.record
    assert [_frozen_material(body).sha256 for body in full.bodies[:-1]] == [
        original.sha256 for original in PACKAGE_ORIGINALS
    ]
    assert full.receipt["body_bytes"] == budget
    short = projection.read_selection(first.pin.ref, max_bytes=budget - 1, **options)
    assert (short.receipt["status"], short.bodies) == ("over_budget", ())
    stale = projection.read_selection(
        first.pin.ref, revision=second.pin.revision, layer="L3", max_bytes=budget, context={}
    )
    assert (stale.receipt["status"], stale.bodies) == ("unavailable_revision", ())
    unknown = projection.read_selection(
        first.pin.ref, resource="../record.json", max_bytes=budget, **options
    )
    assert (unknown.receipt["status"], unknown.bodies) == ("invalid_selection", ())


def test_projection_preserves_exact_task_alias_permissions_and_order(snapshot):
    installed, pins, _ = snapshot
    identity, original, _, length, digest = ROUTE
    route = PackageOriginal("data/skill_library/" + original, SOURCE + original, length, digest)
    reference = "package:" + identity
    route_pin = AtomPin(reference, installed.catalog[reference]["revision"])
    originals = (PACKAGE_ORIGINALS[0], route, PACKAGE_ORIGINALS[1])
    supplied = {**pins, route.alias: route_pin}
    caller = _projection_caller("first", "a")
    frozen = (_frozen_caller(caller),)
    options = {
        "revision": caller.pin.revision,
        "layer": "L3",
        "context": {"task": "task-debug"},
    }
    budget = sum(original.size for original in originals) + len(caller.record)

    def project(permits=lambda *_: True, permits_atom=lambda *_: True):
        return PackageProjection(
            installed,
            originals,
            supplied,
            (caller,),
            frozen_callers=frozen,
            permits=permits,
            permits_atom=permits_atom,
        )

    projection = project()
    full = projection.read_selection(caller.pin.ref, max_bytes=budget, **options)
    assert full.receipt["status"] == "delivered"
    assert [_frozen_material(body).sha256 for body in full.bodies[:-1]] == [
        original.sha256 for original in originals
    ]
    assert full.bodies[-1] == caller.record

    single = projection.read_selection(
        caller.pin.ref, resource=route.alias, max_bytes=length, **options,
    )
    assert single.receipt["status"] == "delivered"
    assert len(single.bodies) == 1
    assert _frozen_material(single.bodies[0]).sha256 == digest

    over_budget = projection.read_selection(caller.pin.ref, max_bytes=budget - 1, **options)
    assert over_budget.receipt["status"] == "over_budget"
    assert over_budget.bodies == ()

    stale_options = options | {"revision": _projection_caller("second", "b").pin.revision}
    stale = projection.read_selection(
        caller.pin.ref, resource=route.alias, max_bytes=length, **stale_options,
    )
    assert stale.receipt["status"] == "unavailable_revision"
    assert stale.bodies == ()

    inexact = projection.read_selection(
        caller.pin.ref, resource="routes/accuracy.json", max_bytes=length, **options,
    )
    assert inexact.receipt["status"] == "invalid_selection"
    assert inexact.bodies == ()

    denies_alias = project(
        permits=lambda _, __, alias, action: (alias, action) != (route.alias, "retain"),
    )
    denies_atom = project(permits_atom=lambda _, pin, action: (pin, action) != (route_pin, "read"))
    for denied in (denies_alias, denies_atom):
        for resource, max_bytes in ((None, budget), (route.alias, length)):
            result = denied.read_selection(
                caller.pin.ref, resource=resource, max_bytes=max_bytes,
                operations=("retain",), **options,
            )
            assert result.receipt["status"] == "permission_denied"
            assert result.bodies == ()

    direct = AtomicReader(installed, permits=allow)
    uses = bind_shared_package_originals(installed, (route,), {route.alias: route_pin})
    wrong_task = direct.read_group(uses, max_bytes=length, context=options["context"])
    assert wrong_task.receipt["status"] == "not_applicable"
    assert wrong_task.bodies == ()
    matching_task = direct.read_group(uses, max_bytes=length, context={"task": "task-accuracy"})
    assert matching_task.receipt["status"] == "delivered"


def test_projection_refuses_incomplete_or_unpermitted_delivery_and_checks_frozen_bytes(snapshot):
    installed, pins, _ = snapshot
    caller = _projection_caller("first", "a")
    options = {"revision": caller.pin.revision, "context": {}, "max_bytes": 50000}

    def permits(caller_pin, layer, alias, action):
        assert caller_pin == caller.pin
        return (layer, alias, action) != ("L3", PACKAGE_ORIGINALS[1].alias, "retain")

    projection = PackageProjection(
        installed,
        PACKAGE_ORIGINALS,
        pins,
        (caller,),
        frozen_callers=(_frozen_caller(caller),),
        permits=permits,
        permits_atom=lambda *args: True,
    )
    judgment = projection.read_selection(caller.pin.ref, layer="L1", **options)
    assert judgment.bodies == (caller.l1,)
    denied = projection.read_selection(
        caller.pin.ref, layer="L3", operations=("retain",), **options
    )
    assert (denied.receipt["status"], denied.bodies) == ("permission_denied", ())
    incomplete = PackageProjection(
        installed,
        PACKAGE_ORIGINALS,
        {PACKAGE_ORIGINALS[0].alias: pins[PACKAGE_ORIGINALS[0].alias]},
        (caller,),
        frozen_callers=(_frozen_caller(caller),),
        permits=lambda *args: True,
        permits_atom=lambda *args: True,
    )
    omitted = incomplete.read_selection(caller.pin.ref, layer="L3", **options)
    assert (omitted.receipt["status"], omitted.bodies) == ("unavailable_revision", ())
    with pytest.raises(ValueError, match="receipt"):
        PackageProjection(
            installed,
            PACKAGE_ORIGINALS,
            pins,
            (replace(caller, record=caller.record + b" "),),
            frozen_callers=(_frozen_caller(caller),),
            permits=lambda *args: True,
            permits_atom=lambda *args: True,
        )


def test_projection_rejects_material_for_another_caller():
    caller = _projection_caller("example", "a")
    record = b'{"id":"another"}'
    with pytest.raises(ValueError, match="record belongs to another caller"):
        replace(caller, record=record, record_receipt=_frozen_material(record))

    another = _projection_caller("another", "b")
    with pytest.raises(ValueError, match="L1 receipt belongs to another caller"):
        replace(caller, l1=another.l1, l1_receipt=another.l1_receipt)

    with pytest.raises(ValueError, match="does not match its frozen receipt"):
        replace(caller, record=bytearray(caller.record))


@pytest.mark.parametrize(
    ("material", "receipt"), [("record", "record_receipt"), ("l1", "l1_receipt")]
)
def test_projection_rejects_self_attested_changes(snapshot, material, receipt):
    installed, pins, _ = snapshot
    caller = _projection_caller("example", "a")
    changed = getattr(caller, material) + b" "
    changed_caller = replace(caller, **{material: changed, receipt: _frozen_material(changed)})
    with pytest.raises(ValueError, match="material does not match the frozen inventory"):
        PackageProjection(
            installed,
            PACKAGE_ORIGINALS,
            pins,
            (changed_caller,),
            frozen_callers=(_frozen_caller(caller),),
            permits=lambda *args: True,
            permits_atom=lambda *args: True,
        )


def test_projection_pins_revision_and_exact_old_document(snapshot):
    installed, pins, _ = snapshot
    original_document, other_document = PACKAGE_ORIGINALS
    caller = replace(_projection_caller("example", "a"), document=original_document.alias)
    fixed = _frozen_caller(caller, original_document)

    def projection(package_caller, frozen_caller):
        return PackageProjection(
            installed,
            PACKAGE_ORIGINALS,
            pins,
            (package_caller,),
            frozen_callers=(frozen_caller,),
            permits=lambda *args: True,
            permits_atom=lambda *args: True,
        )

    projection(caller, fixed)
    other_revision = replace(caller.pin, revision="sha256:" + "f" * 64)
    with pytest.raises(ValueError, match="not pinned by the frozen inventory"):
        projection(caller, replace(fixed, pin=other_revision))

    with pytest.raises(ValueError, match="document does not match"):
        projection(replace(caller, document=other_document.alias), fixed)

    with pytest.raises(ValueError, match="document does not match"):
        projection(replace(caller, document=None), fixed)

    other_path = replace(original_document, source_path="other.md")
    with pytest.raises(ValueError, match="document does not match"):
        projection(caller, replace(fixed, document=other_path))


def test_snapshot_delivers_frozen_package_bytes_and_compositions_supply_host_entries(snapshot):
    installed, pins, target = snapshot
    uses = bind_shared_package_originals(installed, PACKAGE_ORIGINALS, pins)
    assert [use.path for use in uses] == [(item.alias,) for item in PACKAGE_ORIGINALS]
    result = AtomicReader(installed, permits=allow).read_group(
        uses,
        max_bytes=38_748,
        context={},
        operations=("retain", "redistribute"),
    )
    assert result.receipt["status"] == "delivered" and result.receipt["body_bytes"] == 38_748
    for spec, use, body, receipt in zip(
        ORIGINALS,
        uses,
        result.bodies,
        result.receipt["delivered"],
        strict=True,
    ):
        identity, original, _, length, digest = spec
        assert len(body) == length and hashlib.sha256(body).hexdigest() == digest
        assert receipt["ref"] == use.pin.ref and receipt["revision"] == use.pin.revision
        assert receipt["source_path"] == receipt["source"]["path"] == SOURCE + original
        assert receipt["source"]["commit"] == RELEASE
        assert receipt["source_byte_range"] == [0, length]
        assert receipt["sha256"] == receipt["source"]["sha256"] == digest
        assert receipt["layer"] == "L3"
        assert receipt["source_range_verification"] == "verified_at_build"
        _, bundle = installed.read_resolved(use.pin.ref, revision=use.pin.revision)
        assert bundle.metadata["atom"]["license"] == "Apache-2.0"
        assert bundle.metadata["attribution"] == "InferMatrixLab/InferRSI contributors"
        assert "checkout:" + identity not in installed.catalog
    released_index = json.loads(result.bodies[1])
    assert released_index["schema_version"] == 1 and len(released_index["skills"]) == 89
    assert set(installed.tasks) == PUBLIC_TASKS
    assert set(installed.skills) == PUBLIC_TASKS | {"analysis-example"}
    assert not list(target.rglob("skill-index.json"))


def test_short_budget_denied_permission_or_stale_revision_refuses_both_originals(snapshot):
    installed, pins, _ = snapshot
    uses = bind_shared_package_originals(installed, PACKAGE_ORIGINALS, pins)
    reader = AtomicReader(installed, permits=allow)
    short = reader.read_group(uses, max_bytes=38_747, context={})
    assert short.bodies == ()
    assert short.receipt == {
        "status": "over_budget",
        "body_bytes": 0,
        "delivered": [],
        "required_bytes": 38_748,
    }
    for index, use in enumerate(uses):
        for operation in ("read", "retain", "redistribute"):
            restricted = AtomicReader(
                installed,
                permits=lambda pin, op: (pin, op) != (use.pin, operation),
            )
            denied = restricted.read_group(
                uses,
                max_bytes=38_748,
                context={},
                operations=(operation,),
            )
            assert denied.bodies == ()
            assert denied.receipt == {
                "status": "permission_denied",
                "body_bytes": 0,
                "delivered": [],
            }
        stale = AtomUse(AtomPin(use.pin.ref, "sha256:" + "0" * 64), use.path)
        missing = reader.read_group(
            [*uses[:index], stale, *uses[index + 1 :]],
            max_bytes=38_748,
            context={},
        )
        assert missing.bodies == ()
        assert missing.receipt == {
            "status": "unavailable_revision",
            "body_bytes": 0,
            "delivered": [],
        }


def test_shared_package_binding_rejects_invalid_alias_sets_and_pins(snapshot):
    installed, pins, _ = snapshot
    guide, index = PACKAGE_ORIGINALS
    guide_pin, index_pin = (pins[original.alias] for original in PACKAGE_ORIGINALS)
    with pytest.raises(ValueError, match="unique aliases"):
        bind_shared_package_originals(installed, (guide, guide), pins)
    for invalid in ({guide.alias: guide_pin}, {**pins, "extra": guide_pin}):
        with pytest.raises(ValueError, match="must match the original aliases"):
            bind_shared_package_originals(installed, PACKAGE_ORIGINALS, invalid)
    with pytest.raises(ValueError, match="distinct atom pins"):
        bind_shared_package_originals(
            installed,
            PACKAGE_ORIGINALS,
            {**pins, index.alias: guide_pin},
        )
    with pytest.raises(ValueError, match="does not match the original"):
        bind_shared_package_originals(
            installed,
            PACKAGE_ORIGINALS,
            {guide.alias: index_pin, index.alias: guide_pin},
        )
    stale = replace(guide_pin, revision="sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="unverified shared package pin"):
        bind_shared_package_originals(
            installed,
            PACKAGE_ORIGINALS,
            {**pins, guide.alias: stale},
        )


def test_shared_package_binding_rejects_inexact_original_proofs(snapshot):
    installed, pins, _ = snapshot
    guide, index = PACKAGE_ORIGINALS
    for wrong in (
        replace(guide, source_path=index.source_path),
        replace(guide, size=guide.size - 1),
        replace(guide, sha256="0" * 64),
    ):
        with pytest.raises(ValueError, match="does not match the original"):
            bind_shared_package_originals(installed, (wrong, index), pins)
    with pytest.raises(ValueError, match="individual package caller"):
        replace(guide, alias="record.json")
    with pytest.raises(ValueError):
        replace(guide, alias="../README.md")
