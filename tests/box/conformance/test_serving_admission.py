"""In-process conformance tests for ServingAdmission provenance and install prevalidation."""

from __future__ import annotations

import importlib
import sys
import time
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest

from inferrsi.box import serving as serving_module
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import ManagedModule
from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
from inferrsi.box.protocol import (
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    receipt,
    runtime_manifest_digest,
    source_hash,
)
from inferrsi.box.serving import ServingAdmission


class _State:
    reset_items = ("requests",)

    def snapshot(self):
        return 0

    def reset(self):
        return self.reset_items

    def restore(self, snap):
        del snap


@pytest.fixture
def serving_fixture(tmp_path: Path):
    package = f"serving_{uuid4().hex[:8]}"
    name_a, name_b = f"{package}.a", f"{package}.b"
    root = tmp_path.resolve()
    directory = root / package
    directory.mkdir()
    (directory / "__init__.py").write_text("", encoding="utf-8")
    (directory / "a.py").write_text("def run(x):\n    return x + 1\n", encoding="utf-8")
    (directory / "b.py").write_text("def helper(x):\n    return x * 2\n", encoding="utf-8")
    sys.path.insert(0, str(root))
    try:
        mod_a = importlib.import_module(name_a)
        mod_b = importlib.import_module(name_b)
        mm_a = ManagedModule(root, mod_a, {"run": ()})
        mm_b = ManagedModule(root, mod_b, {"helper": ()})
        base_a = mm_a.describe()["source_hash"]
        base_b = mm_b.describe()["source_hash"]
        endpoint = Endpoint(
            Identity("inst-1", "lease-1", "worker", 0, "act-0"),
            {name_a: mm_a, name_b: mm_b},
            {"run": lambda x: mod_a.run(x)},
            _State(),
            create_module_policy=lambda name: root.joinpath(*name.split(".")).with_suffix(".py"),
        )
        admission = ServingAdmission(
            endpoint,
            profile="fixture",
            loaded_root=root,
            loaded_revision="rev-base",
            parent_hash=base_a,
        )
        yield {
            "root": root,
            "name_a": name_a,
            "name_b": name_b,
            "mod_a": mod_a,
            "mod_b": mod_b,
            "base_a": base_a,
            "base_b": base_b,
            "endpoint": endpoint,
            "admission": admission,
        }
    finally:
        sys.path.remove(str(root))
        for name in tuple(sys.modules):
            if name == package or name.startswith(package + "."):
                del sys.modules[name]


def _control(admission: ServingAdmission, message: dict) -> dict:
    return decode(admission.handle(encode({"schema_version": SCHEMA_VERSION, **message})))


def _tx(admission: ServingAdmission, endpoint: Endpoint, op: str, payload: dict) -> dict:
    tag = uuid4().hex[:8]
    cmd = Command(
        op, f"op-{op}-{tag}", f"tx-{op}-{tag}", time.monotonic() + 5.0, endpoint.identity, payload
    )
    return _control(admission, {"action": "transaction", "command": decode(cmd.wire())})


@pytest.fixture
def edits(serving_fixture):
    f = serving_fixture
    first = PatchSpec(
        "patch-A", f["name_a"], "inst-1", 0, f["base_a"], ("run",),
        "def run(x):\n    return x + 10\n", "rev-base", "rev-A",
    )
    second = replace(
        first, module=f["name_b"], base_hash=f["base_b"], targets=("helper",),
        source="def helper(x):\n    return x * 3\n",
    )
    helper = replace(
        first, module=f["mod_a"].__package__ + ".extra", action="create", base_hash=None,
        targets=(), source="def double(x):\n    return x * 2\n",
    )
    return first, second, helper


def _group(*edits):
    return CompoundPatchSpec(edits[0].patch_id, edits).payload()


@pytest.fixture
def compound(serving_fixture):
    f = serving_fixture
    return ServingAdmission(
        f["endpoint"], profile="fixture", loaded_root=f["root"], loaded_revision="rev-base",
        allow_compound=True, baseline_modules={f["name_a"]: f["base_a"], f["name_b"]: f["base_b"]},
    )


def test_partial_and_full_uninstall_restore_live_candidate_provenance(serving_fixture):
    admission = serving_fixture["admission"]
    endpoint = serving_fixture["endpoint"]
    name_a = serving_fixture["name_a"]
    mod_a = serving_fixture["mod_a"]
    base_a = serving_fixture["base_a"]

    src1 = "def run(x):\n    return x + 2\n"
    src2 = "def run(x):\n    return x + 3\n"
    src3 = "def run(x):\n    return x + 4\n"

    p1 = PatchSpec("patch-1", name_a, "inst-1", 0, base_a, ("run",), src1, "rev-base", "rev-1")
    assert _tx(admission, endpoint, "install", p1.payload())["result"]["code"] == "ok"
    p2 = PatchSpec(
        "patch-2", name_a, "inst-1", endpoint.identity.generation, source_hash(src1),
        ("run",), src2, "rev-1", "rev-2",
    )
    assert _tx(admission, endpoint, "install", p2.payload())["result"]["code"] == "ok"
    p3 = PatchSpec(
        "patch-3", name_a, "inst-1", endpoint.identity.generation, source_hash(src2),
        ("run",), src3, "rev-2", "rev-3",
    )
    assert _tx(admission, endpoint, "install", p3.payload())["result"]["code"] == "ok"
    stale_startup = _control(admission, {"action": "startup"})["result"]
    stale_provenance = {key: value for key, value in stale_startup.items() if key != "pid"}

    unwound = _tx(admission, endpoint, "uninstall", {"patch_id": "patch-2"})
    assert unwound["result"]["code"] == "ok"
    assert unwound["result"]["details"]["patch_stack"] == ["patch-1"]
    assert mod_a.run(1) == 3

    startup = _control(admission, {"action": "startup"})["result"]
    assert startup["revision"] == "rev-1"
    assert startup["artifact_id"] == "sha256:" + source_hash(src1)
    live_provenance = {key: value for key, value in startup.items() if key != "pid"}

    with admission.request() as req:
        assert req.lineage["revision"] == "rev-1"
        assert req.lineage["artifact_id"] == "sha256:" + source_hash(src1)

    deadline = time.monotonic() + 5.0
    stale_begin = _control(
        admission,
        {
            "action": "begin",
            "stage": {
                "stage_id": "stale-stage",
                "provenance": stale_provenance,
                "limit": 1,
                "deadline": deadline,
            },
        },
    )
    assert stale_begin["error"] == "stale_instance"

    valid_begin = _control(
        admission,
        {
            "action": "begin",
            "stage": {
                "stage_id": "live-stage",
                "provenance": live_provenance,
                "limit": 1,
                "deadline": deadline,
            },
        },
    )
    assert valid_begin["result"] == {"stage_id": "live-stage"}
    with admission.request("live-stage") as req:
        assert req.lineage["revision"] == "rev-1"
        assert req.lineage["artifact_id"] == "sha256:" + source_hash(src1)
        req.complete()
    finished = _control(
        admission, {"action": "finish", "stage_id": "live-stage", "deadline": deadline}
    )
    assert finished["result"]["requests"] == [req.lineage]

    cleared = _tx(admission, endpoint, "uninstall", {"patch_id": None})
    assert cleared["result"]["code"] == "ok"
    assert cleared["result"]["details"]["patch_stack"] == []
    assert mod_a.run(1) == 2

    baseline_startup = _control(admission, {"action": "startup"})["result"]
    assert baseline_startup["revision"] == "rev-base"
    assert baseline_startup["artifact_id"] == "sha256:" + base_a
    with admission.request() as req:
        assert req.lineage["revision"] == "rev-base"
        assert req.lineage["artifact_id"] == "sha256:" + base_a


@pytest.mark.parametrize(
    "kind",
    ["compound-two-modules", "compound-single-module", "revisionless", "core", "all", "create",
     "bad-base-hash"],
)
def test_default_path_rejects_all_invalid_shapes_without_generation_change(
    serving_fixture, edits, kind, monkeypatch,
):
    admission = serving_fixture["admission"]
    endpoint = serving_fixture["endpoint"]
    mod_a = serving_fixture["mod_a"]
    base_a = serving_fixture["base_a"]
    first, second, helper = edits
    payload = {
        "compound-two-modules": _group(first, second),
        "compound-single-module": _group(first),
        "revisionless": replace(first, baseline_revision=None, candidate_revision=None).payload(),
        "core": replace(first, role="core").payload(),
        "all": replace(first, role="all").payload(),
        "create": helper.payload(),
        "bad-base-hash": replace(first, base_hash="invalid").payload(),
    }[kind]
    with monkeypatch.context() as guard:
        guard.setattr(endpoint, "handle", lambda _: pytest.fail("reached endpoint"))
        guard.setattr(admission, "_wait", lambda *_: pytest.fail("began drain"))
        rejected = _tx(admission, endpoint, "install", payload)
    assert rejected["error"] == "invalid_request"
    assert endpoint.identity.generation == 0
    assert mod_a.run(1) == 2

    startup = _control(admission, {"action": "startup"})
    assert "error" not in startup
    assert startup["result"]["revision"] == "rev-base"
    assert startup["result"]["artifact_id"] == "sha256:" + base_a

    with admission.request() as req:
        assert req.lineage["revision"] == "rev-base"

    valid = _tx(admission, endpoint, "install", first.payload())
    assert valid["result"]["code"] == "ok"
    assert endpoint.identity.generation == 1
    assert mod_a.run(1) == 11


def test_runtime_manifest_digest_is_canonical():
    a, b = "a" * 64, "b" * 64
    expected = source_hash(f'{{"a":"{a}","b":"{b}"}}')
    assert runtime_manifest_digest({"a": a, "b": b}) == expected
    assert runtime_manifest_digest({"b": b, "a": a}) == expected


@pytest.mark.parametrize("manifest", [
    {}, {"module": "a" * 64, 1: "b" * 64}, {"": "a" * 64}, {"module": "z" * 64},
])
def test_runtime_manifest_digest_rejects_invalid_entries(manifest):
    with pytest.raises(BoxError) as error:
        runtime_manifest_digest(manifest)
    assert error.value.code == "invalid_request"


@pytest.mark.parametrize("kwargs", [
    {},
    {"parent_hash": "", "allow_compound": False},
    {"baseline_modules": {"m": "a" * 64}, "parent_hash": "a" * 64},
    {"allow_compound": True},
    {"allow_compound": True, "baseline_modules": {}},
    {"allow_compound": True, "baseline_modules": {"m": "invalid"}},
    {"allow_compound": True, "baseline_modules": {"m": "a" * 64}, "parent_hash": "b" * 64},
    {"allow_compound": "false", "baseline_modules": {"m": "a" * 64}},
])
def test_admission_requires_enrolled_baseline(serving_fixture, kwargs):
    with pytest.raises(BoxError) as error:
        ServingAdmission(
            serving_fixture["endpoint"], profile="fixture", loaded_root=serving_fixture["root"],
            loaded_revision="rev-base", **kwargs,
        )
    assert error.value.code == "invalid_request"


def test_compound_baseline_hash_and_modules_use_the_same_snapshot(serving_fixture):
    class ChangingManifest(UserDict):
        def __getitem__(self, name):
            digest = super().__getitem__(name)
            self.data[name] = "b" * 64
            return digest

    parent = {"m": "a" * 64}
    admission = ServingAdmission(
        serving_fixture["endpoint"], profile="fixture", loaded_root=serving_fixture["root"],
        loaded_revision="rev-base", allow_compound=True, baseline_modules=ChangingManifest(parent),
        parent_hash=runtime_manifest_digest(parent),
    )
    with admission.request() as req:
        _assert_manifest(req.lineage, parent, "rev-base")


@pytest.mark.parametrize("kind", [
    "baseline-revision", "candidate-revision", "no-revisions", "create-base", "create-target",
    "bad-edit-base", "unregistered-edit", "stale-base", "create-existing",
    "single", "rebuild", "sizes", "release_old", "core", "all",
])
def test_compound_prevalidation_rejects_invalid_payloads(
    compound, serving_fixture, edits, kind, monkeypatch,
):
    first, second, helper = edits
    payload = {
        "baseline-revision": _group(first, replace(second, baseline_revision="other")),
        "candidate-revision": _group(first, replace(second, candidate_revision="other")),
        "no-revisions": _group(replace(first, baseline_revision=None, candidate_revision=None)),
        "create-base": _group(first, replace(helper, base_hash=first.base_hash)),
        "create-target": _group(first, replace(helper, targets=("double",))),
        "bad-edit-base": _group(first, replace(second, base_hash="bad")),
        "unregistered-edit": _group(first, replace(second, module=helper.module)),
        "stale-base": _group(first, replace(second, base_hash="0" * 64)),
        "create-existing": _group(first, replace(helper, module=second.module)),
        "single": first.payload(),
        "rebuild": {**_group(first), "rebuild": ["recapture"]},
        "sizes": {**_group(first), "sizes": None},
        "release_old": {**_group(first), "rebuild": ["recapture"], "release_old": True},
        "core": _group(first, replace(second, role="core")),
        "all": _group(first, replace(second, role="all")),
    }[kind]
    endpoint = serving_fixture["endpoint"]
    expected = {"stale-base": "base_mismatch", "create-existing": "conflict"}
    with monkeypatch.context() as guard:
        guard.setattr(endpoint, "handle", lambda _: pytest.fail("reached endpoint"))
        guard.setattr(compound, "_wait", lambda *_: pytest.fail("began drain"))
        assert _tx(compound, endpoint, "install", payload)["error"] == expected.get(
            kind, "invalid_request"
        )
    startup = _control(compound, {"action": "startup"})["result"]
    assert startup["identity"]["generation"] == endpoint.identity.generation == 0
    with compound.request() as req:
        assert req.lineage["revision"] == "rev-base"


def _assert_manifest(lineage, modules, revision):
    assert lineage["modules"] == modules
    assert lineage["artifact_id"] == "sha256:" + runtime_manifest_digest(modules)
    assert lineage["revision"] == revision


def test_compound_install_partial_and_full_uninstall_provenance(compound, serving_fixture, edits):
    f = serving_fixture
    endpoint = f["endpoint"]
    first, second, helper = edits
    baseline = {first.module: first.base_hash, second.module: second.base_hash}
    modules_a = {edit.module: source_hash(edit.source) for edit in (first, second)}
    _assert_manifest(_control(compound, {"action": "startup"})["result"], baseline, "rev-base")

    def assert_mutation(op, payload, modules, revision, stack):
        reply = _tx(compound, endpoint, op, payload)["result"]
        assert reply["code"] == "ok", reply
        assert reply["details"]["patch_stack"] == stack
        assert reply["details"]["source_hashes"] == modules
        with compound.request() as req:
            _assert_manifest(req.lineage, modules, revision)
            assert req.lineage["identity"] == reply["identity"]

    assert_mutation("install", _group(first, second), modules_a, "rev-A", ["patch-A"])
    assert (f["mod_a"].run(1), f["mod_b"].helper(2)) == (11, 6)

    new_revision = {
        "patch_id": "patch-B", "generation": 1,
        "baseline_revision": "rev-A", "candidate_revision": "rev-B",
    }
    updated = replace(
        first, base_hash=modules_a[first.module], source="def run(x):\n    return x + 20\n",
        **new_revision,
    )
    created = replace(helper, **new_revision)
    modules_b = {
        **modules_a, updated.module: source_hash(updated.source),
        created.module: source_hash(created.source),
    }
    assert_mutation("install", _group(updated, created), modules_b, "rev-B", ["patch-A", "patch-B"])
    assert_mutation("reset_state", {}, modules_b, "rev-B", ["patch-A", "patch-B"])
    package = sys.modules[f["mod_a"].__package__]
    assert package.extra is sys.modules[helper.module]
    assert (f["mod_a"].run(1), package.extra.double(3)) == (21, 6)

    assert_mutation("uninstall", {"patch_id": None}, modules_a, "rev-A", ["patch-A"])
    assert helper.module not in endpoint.log.modules
    assert helper.module not in sys.modules
    assert "extra" not in vars(package)
    assert (f["mod_a"].run(1), f["mod_b"].helper(2)) == (11, 6)
    assert_mutation("uninstall", {"patch_id": "patch-A"}, baseline, "rev-base", [])
    assert (f["mod_a"].run(1), f["mod_b"].helper(2)) == (2, 4)


@pytest.mark.parametrize("kind", [
    "summary", "missing-module", "extra-module", "untouched-drift", "missing-structures",
    "structure-keys", "structure-digest", "uninstall-helper", "uninstall-missing-hashes",
    "reset-stack", "reset-manifest",
])
def test_compound_forged_receipt_isolates_as_in_doubt(
    compound, serving_fixture, edits, kind, monkeypatch,
):
    endpoint = serving_fixture["endpoint"]
    first, second, helper = edits
    op, payload = "install", _group(first, helper)
    if kind.startswith("uninstall"):
        assert _tx(compound, endpoint, op, payload)["result"]["code"] == "ok"
        op, payload = "uninstall", {"patch_id": first.patch_id}
    elif kind.startswith("reset"):
        assert _tx(compound, endpoint, op, payload)["result"]["code"] == "ok"
        op, payload = "reset_state", {}
    handle = endpoint.handle

    def forge(wire):
        reply = decode(handle(wire))
        assert reply["code"] == "ok", reply
        details = reply["details"]
        if kind == "summary":
            details["edits"][0]["candidate_revision"] = "forged"
        elif kind == "missing-module":
            del details["source_hashes"][first.module]
        elif kind == "extra-module":
            details["source_hashes"]["unknown"] = "a" * 64
        elif kind == "untouched-drift":
            details["source_hashes"][second.module] = "a" * 64
        elif kind == "missing-structures":
            del details["structure_hashes"]
        elif kind == "structure-keys":
            del details["structure_hashes"][second.module]
        elif kind == "structure-digest":
            details["structure_hashes"][helper.module] = "invalid"
        elif kind == "uninstall-helper":
            details["source_hashes"][helper.module] = source_hash(helper.source)
        elif kind == "reset-stack":
            details["patch_stack"] = []
        elif kind == "reset-manifest":
            details["source_hashes"][first.module] = first.base_hash
        else:
            del details["source_hashes"]
        return encode(reply)

    monkeypatch.setattr(endpoint, "handle", forge)
    assert _tx(compound, endpoint, op, payload)["error"] == "in_doubt"
    assert _control(compound, {"action": "startup"})["error"] == "in_doubt"
    with pytest.raises(BoxError) as error, compound.request():
        pytest.fail("isolated admission accepted a request")
    assert error.value.code == "unsafe_point"


def test_compound_receipt_preserves_repair_value_types(
    compound, serving_fixture, edits, monkeypatch,
):
    endpoint = serving_fixture["endpoint"]
    first = replace(edits[0], targets=(), repairs={"Layer": {"enabled": {"value": True}}})
    handle = endpoint.handle

    def forged_repair(wire):
        command = Command.parse(wire)
        repairs = command.payload["edits"][0].pop("repairs")
        reply = decode(handle(command.wire()))
        assert reply["code"] == "ok", reply
        repairs["Layer"]["enabled"]["value"] = 1
        reply["details"]["edits"][0]["repairs"] = repairs
        return encode(reply)

    monkeypatch.setattr(endpoint, "handle", forged_repair)
    assert _tx(compound, endpoint, "install", _group(first))["error"] == "in_doubt"
    assert _control(compound, {"action": "startup"})["error"] == "in_doubt"


@pytest.mark.parametrize("drift", [False, True])
def test_compound_rollback_requires_the_active_manifest(
    compound, serving_fixture, edits, monkeypatch, drift,
):
    endpoint = serving_fixture["endpoint"]
    first, second, helper = edits
    monkeypatch.setattr(endpoint.log.state, "reset", lambda: ())
    if drift:
        handle = endpoint.handle

        def forge(wire):
            reply = decode(handle(wire))
            assert reply["code"] == "rolled_back", reply
            reply["details"]["source_hashes"][second.module] = "a" * 64
            return encode(reply)

        monkeypatch.setattr(endpoint, "handle", forge)
    reply = _tx(compound, endpoint, "install", _group(first, helper))
    startup = _control(compound, {"action": "startup"})
    if drift:
        assert reply["error"] == startup["error"] == "in_doubt"
    else:
        assert reply["result"]["code"] == "rolled_back"
        baseline = {first.module: first.base_hash, second.module: second.base_hash}
        _assert_manifest(startup["result"], baseline, "rev-base")
        assert helper.module not in sys.modules
        assert serving_fixture["mod_a"].run(1) == 2


def test_inflight_three_phase_atomic_visibility_and_per_request_witness(
    compound, serving_fixture, edits, monkeypatch,
):
    f = serving_fixture
    endpoint = f["endpoint"]
    first, second, helper = edits
    baseline = {first.module: first.base_hash, second.module: second.base_hash}
    parent_identity = asdict(endpoint.identity)
    admitted, draining, release = Event(), Event(), Event()
    wait = compound._wait

    def on_drain(active, deadline):
        draining.set()
        return wait(active, deadline)

    monkeypatch.setattr(compound, "_wait", on_drain)

    def parent_request():
        with compound.request() as req:
            assert f["mod_a"].run(2) == 3
            admitted.set()
            assert release.wait(5)
            assert f["mod_a"].run(2) == 3
            assert helper.module not in sys.modules
            req.complete()
            return req

    def candidate_request():
        with compound.request("candidate") as req:
            assert f["mod_a"].run(2) == 12
            assert f["mod_b"].helper(2) == 6
            assert sys.modules[helper.module].double(3) == 6
            req.complete()
            return req, copy_context()

    with ThreadPoolExecutor(max_workers=2) as pool:
        parent = pool.submit(parent_request)
        try:
            assert admitted.wait(5)
            switch = pool.submit(_tx, compound, endpoint, "install", _group(*edits))
            assert draining.wait(5)
            with pytest.raises(BoxError) as error, compound.request():
                pytest.fail("request entered while the parent was draining")
            assert error.value.code == "unsafe_point"
            assert not switch.done()
        finally:
            release.set()
        old = parent.result(timeout=5)
        reply = switch.result(timeout=5)["result"]
        assert reply["code"] == "ok", reply
        _assert_manifest(old.lineage, baseline, "rev-base")
        assert old.lineage["identity"] == parent_identity
        assert old.witnesses == {f"{first.module}:run": {"hit": True, "calls": 2}}

        startup = _control(compound, {"action": "startup"})["result"]
        del startup["pid"]
        deadline = time.monotonic() + 5
        stage = {"stage_id": "candidate", "provenance": startup, "limit": 1, "deadline": deadline}
        assert _control(compound, {"action": "begin", "stage": stage})["result"] == {
            "stage_id": "candidate",
        }
        new, finished_context = pool.submit(candidate_request).result(timeout=5)

    finished_context.run(f["mod_a"].run, 2)
    modules = {edit.module: source_hash(edit.source) for edit in edits}
    _assert_manifest(new.lineage, modules, "rev-A")
    assert new.lineage["identity"] == reply["identity"]
    assert new.lineage["identity"]["activation_id"] != parent_identity["activation_id"]
    witnesses = {
        f"{first.module}:run": {"hit": True, "calls": 1},
        f"{second.module}:helper": {"hit": True, "calls": 1},
        f"{helper.module}:double": {"hit": True, "calls": 1},
    }
    assert new.witnesses == witnesses
    finished = _control(
        compound, {"action": "finish", "stage_id": "candidate", "deadline": deadline},
    )
    assert finished["result"]["requests"] == [{**new.lineage, "witnesses": witnesses}]


def test_oversize_finish_preserves_closed_stage_for_retry(compound, serving_fixture, monkeypatch):
    provenance = _control(compound, {"action": "startup"})["result"]
    del provenance["pid"]
    stage = {
        "stage_id": "batch", "provenance": provenance, "limit": 3, "deadline": time.monotonic() + 5,
    }
    begin = {"action": "begin", "stage": stage}
    finish = {"action": "finish", "stage_id": "batch", "deadline": stage["deadline"]}
    assert _control(compound, begin)["result"] == {"stage_id": "batch"}
    rows = []
    for _ in range(2):
        with compound.request("batch") as request:
            serving_fixture["mod_a"].run(1)
            request.complete()
        rows.append({**request.lineage, "witnesses": request.witnesses})
    expected = {"schema_version": SCHEMA_VERSION, "result": {"stage_id": "batch", "requests": rows}}
    with monkeypatch.context() as limit:
        limit.setattr("inferrsi.box.protocol.MAX_MESSAGE_BYTES", len(encode(expected)) - 1)
        assert _control(compound, finish)["error"] == "oversize"
        with pytest.raises(BoxError) as error, compound.request("batch"):
            pytest.fail("closing stage accepted another request")
        assert error.value.code == "stale_instance"
    assert _control(compound, finish) == expected
    assert _control(compound, finish)["error"] == "stale_instance"
    next_stage = {**stage, "stage_id": "next"}
    assert _control(compound, {"action": "begin", "stage": next_stage})["result"] == {
        "stage_id": "next",
    }
    assert _control(compound, {**finish, "stage_id": "next"})["result"]["requests"] == []


def test_unknown_patch_after_uninstall_isolates_admission(tmp_path: Path):
    class _ForgedUninstallEndpoint:
        def __init__(self):
            self.identity = Identity("inst-1", "lease-1", "worker", 0, "act-0")

        def handle(self, data: bytes) -> bytes:
            cmd = Command.parse(data)
            self.identity = replace(
                self.identity,
                generation=self.identity.generation + 1,
                activation_id=f"act-{self.identity.generation + 1}",
            )
            return encode(
                receipt(
                    cmd,
                    self.identity,
                    "ok",
                    phase="committed",
                    details={"patch_stack": ["unknown-patch"]},
                )
            )

    endpoint = _ForgedUninstallEndpoint()
    admission = ServingAdmission(
        endpoint,
        profile="fixture",
        loaded_root=tmp_path,
        loaded_revision="rev-base",
        parent_hash="a" * 64,
    )
    response = _tx(admission, endpoint, "uninstall", {"patch_id": "unknown-patch"})
    assert response["error"] == "in_doubt"
    assert _control(admission, {"action": "startup"})["error"] == "in_doubt"
    with pytest.raises(BoxError) as exc_info:
        with admission.request():
            pass
    assert exc_info.value.code == "unsafe_point"


@pytest.mark.parametrize(
    ("op", "code", "phase", "advance_identity", "details_override", "reply_override"),
    [
        pytest.param("install", "ok", "observed", False, None, None, id="install-ok-observed"),
        pytest.param("install", "ok", "rolled_back", True, None, None, id="install-ok-rolled-back"),
        pytest.param(
            "uninstall", "ok", "rejected", False, {"patch_stack": []}, None,
            id="uninstall-ok-rejected",
        ),
        pytest.param(
            "install", "base_mismatch", "committed", True, None, None,
            id="install-error-committed",
        ),
        pytest.param(
            "install", "rolled_back", "rejected", False, None, None,
            id="install-rollback-rejected",
        ),
        pytest.param("reset_state", "ok", "observed", False, {}, None, id="reset-ok-observed"),
        pytest.param(
            "install", "ok", "committed", True, {"source_hashes": {"mod_a": ""}}, None,
            id="install-empty-sha256",
        ),
        pytest.param(
            "install", "ok", "committed", True, {"source_hashes": {"mod_a": "z" * 64}}, None,
            id="install-non-hex-sha256",
        ),
        pytest.param(
            "install", "ok", "committed", True, {"patch_id": "forged-pid"}, None,
            id="install-mismatched-patch-id",
        ),
        pytest.param(
            "install", "ok", "committed", True, {"candidate_revision": "rev-evil"}, None,
            id="install-mismatched-revision",
        ),
        pytest.param(
            "install", "ok", "committed", True, {"source_hashes": {"mod_a": "b" * 64}}, None,
            id="install-mismatched-source-hash",
        ),
        pytest.param(
            "install", "ok", "committed", True, None, {"operation_id": "wrong-op-id"},
            id="install-mismatched-operation-id",
        ),
        pytest.param(
            "source", "ok", "in_doubt", False, {"module": "mod_a"}, None,
            id="source-ok-in-doubt",
        ),
        pytest.param(
            "source", "ok", "rejected", False, {"module": "mod_a"}, None,
            id="source-ok-rejected",
        ),
        pytest.param(
            "source", "rolled_back", "rejected", False, {"module": "mod_a"}, None,
            id="source-rolled-back",
        ),
        pytest.param(
            "install", "ok", "committed", True, None, {"deadline": 1.0},
            id="install-mismatched-deadline",
        ),
        pytest.param(
            "install", "ok", "committed", True, None, {"participants": ["other-worker"]},
            id="install-mismatched-participants",
        ),
        pytest.param(
            "install", "ok", "committed", True, None, {"unexpected": True},
            id="install-extra-header-field",
        ),
        pytest.param(
            "install", "rolled_back", "rolled_back", True, {"patch_stack": ["patch-1"]}, None,
            id="install-rolled-back-forged-stack",
        ),
        pytest.param(
            "uninstall-empty-payload", "ok", "committed", True, {"patch_stack": []}, None,
            id="uninstall-missing-patch-id-key",
        ),
    ],
)
def test_inconsistent_or_forged_mutation_replies_isolate_admission(
    tmp_path: Path, op, code, phase, advance_identity, details_override, reply_override
):
    src = "def run(x):\n    return x + 2\n"
    expected_sha = source_hash(src)
    base_sha = "a" * 64

    class _StubEndpoint:
        def __init__(self):
            self.identity = Identity("inst-1", "lease-1", "worker", 0, "act-0")
            self.mode = "forged"

        def handle(self, data: bytes) -> bytes:
            cmd = Command.parse(data)
            if self.mode == "commit_install":
                self.identity = replace(
                    self.identity,
                    generation=self.identity.generation + 1,
                    activation_id=f"act-{self.identity.generation + 1}",
                )
                return encode(
                    receipt(
                        cmd,
                        self.identity,
                        "ok",
                        phase="committed",
                        details={
                            "patch_id": "patch-1",
                            "candidate_revision": "rev-1",
                            "module": "mod_a",
                            "source_hashes": {"mod_a": expected_sha},
                            "patch_stack": ["patch-1"],
                        },
                    )
                )
            if advance_identity:
                self.identity = replace(
                    self.identity,
                    generation=self.identity.generation + 1,
                    activation_id=f"act-{self.identity.generation + 1}",
                )
            details = {
                "patch_id": "patch-1",
                "candidate_revision": "rev-1",
                "module": "mod_a",
                "source_hashes": {"mod_a": expected_sha},
                "patch_stack": ["patch-1"],
            }
            if details_override is not None:
                details.update(details_override)
            body = receipt(cmd, self.identity, code, phase=phase, details=details)
            if reply_override is not None:
                body.update(reply_override)
            return encode(body)

    endpoint = _StubEndpoint()
    admission = ServingAdmission(
        endpoint,
        profile="fixture",
        loaded_root=tmp_path,
        loaded_revision="rev-base",
        parent_hash=base_sha,
    )
    if op in ("uninstall", "uninstall-empty-payload"):
        endpoint.mode = "commit_install"
        seed = PatchSpec(
            "patch-1", "mod_a", "inst-1", 0, base_sha, ("run",), src, "rev-base", "rev-1"
        )
        assert _tx(admission, endpoint, "install", seed.payload())["result"]["code"] == "ok"
        endpoint.mode = "forged"
        payload = {"patch_id": "patch-1"} if op == "uninstall" else {}
        op = "uninstall"
    elif op == "install":
        payload = PatchSpec(
            "patch-1", "mod_a", "inst-1", 0, base_sha, ("run",), src, "rev-base", "rev-1"
        ).payload()
    elif op == "source":
        payload = {"module": "mod_a"}
    else:
        payload = {}

    response = _tx(admission, endpoint, op, payload)
    assert response["error"] == "in_doubt"
    assert _control(admission, {"action": "startup"})["error"] == "in_doubt"
    with pytest.raises(BoxError) as exc_info:
        with admission.request():
            pass
    assert exc_info.value.code == "unsafe_point"


def test_rolled_back_mutation_with_fresh_activation_keeps_admission_open(tmp_path: Path):
    base_sha = "a" * 64
    src = "def run(x):\n    return x + 2\n"

    class _RollbackEndpoint:
        def __init__(self):
            self.identity = Identity("inst-1", "lease-1", "worker", 0, "act-0")

        def handle(self, data: bytes) -> bytes:
            cmd = Command.parse(data)
            self.identity = replace(
                self.identity,
                generation=self.identity.generation + 1,
                activation_id=f"act-{self.identity.generation + 1}",
            )
            return encode(
                receipt(
                    cmd,
                    self.identity,
                    "rolled_back",
                    phase="rolled_back",
                    details={"patch_stack": [], "reason": "reset failed"},
                )
            )

    endpoint = _RollbackEndpoint()
    admission = ServingAdmission(
        endpoint,
        profile="fixture",
        loaded_root=tmp_path,
        loaded_revision="rev-base",
        parent_hash=base_sha,
    )
    patch = PatchSpec(
        "patch-1", "mod_a", "inst-1", 0, base_sha, ("run",), src, "rev-base", "rev-1"
    )
    response = _tx(admission, endpoint, "install", patch.payload())
    assert response["result"]["code"] == "rolled_back"
    assert response["result"]["phase"] == "rolled_back"
    startup = _control(admission, {"action": "startup"})["result"]
    assert startup["revision"] == "rev-base"
    assert startup["artifact_id"] == "sha256:" + base_sha
    assert startup["identity"]["generation"] == 1
    with admission.request() as req:
        assert req.lineage["revision"] == "rev-base"


@pytest.mark.parametrize("mode", ["deadline", "isolated"])
def test_transaction_post_deadline_or_isolation_returns_in_doubt(tmp_path: Path, monkeypatch, mode):
    now = [10.0]
    monkeypatch.setattr(serving_module, "monotonic", lambda: now[0])
    base_sha = "a" * 64
    src = "def run(x):\n    return x + 2\n"
    expected_sha = source_hash(src)
    admission_ref: list[ServingAdmission] = []

    class _LateEndpoint:
        def __init__(self):
            self.identity = Identity("inst-1", "lease-1", "worker", 0, "act-0")

        def handle(self, data: bytes) -> bytes:
            cmd = Command.parse(data)
            self.identity = replace(
                self.identity,
                generation=self.identity.generation + 1,
                activation_id=f"act-{self.identity.generation + 1}",
            )
            if mode == "deadline":
                now[0] = cmd.deadline
            else:
                admission_ref[0].isolate()
            return encode(
                receipt(
                    cmd,
                    self.identity,
                    "ok",
                    phase="committed",
                    details={
                        "patch_id": "patch-1",
                        "candidate_revision": "rev-1",
                        "module": "mod_a",
                        "source_hashes": {"mod_a": expected_sha},
                        "patch_stack": ["patch-1"],
                    },
                )
            )

    endpoint = _LateEndpoint()
    admission = ServingAdmission(
        endpoint,
        profile="fixture",
        loaded_root=tmp_path,
        loaded_revision="rev-base",
        parent_hash=base_sha,
    )
    admission_ref.append(admission)
    patch = PatchSpec(
        "patch-1", "mod_a", "inst-1", 0, base_sha, ("run",), src, "rev-base", "rev-1"
    )
    cmd = Command("install", "op-1", "tx-1", 15.0, endpoint.identity, patch.payload())
    response = _control(admission, {"action": "transaction", "command": decode(cmd.wire())})
    assert response["error"] == "in_doubt"
    assert "result" not in response
    assert admission._isolated is True
    assert admission._blocked is True
    assert _control(admission, {"action": "startup"})["error"] == "in_doubt"
    with pytest.raises(BoxError) as exc_info:
        with admission.request():
            pass
    assert exc_info.value.code == "unsafe_point"


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param({}, id="missing-action"),
        pytest.param({"action": "startup", "extra": 1}, id="startup-extra-key"),
        pytest.param({"action": "transaction"}, id="transaction-missing-command"),
        pytest.param(
            {"action": "transaction", "command": {}, "extra": 1},
            id="transaction-extra-key",
        ),
        pytest.param({"action": "transaction", "command": "bad"}, id="transaction-non-dict"),
        pytest.param({"action": "begin"}, id="begin-missing-stage"),
        pytest.param(
            {
                "action": "begin",
                "stage": {"stage_id": "s1", "provenance": {}, "limit": 1, "deadline": 1.0},
                "extra": 1,
            },
            id="begin-extra-key",
        ),
        pytest.param({"action": "finish", "deadline": 1.0}, id="finish-missing-stage-id"),
        pytest.param({"action": "finish", "stage_id": "s1"}, id="finish-missing-deadline"),
        pytest.param(
            {"action": "finish", "stage_id": "s1", "deadline": 1.0, "extra": 1},
            id="finish-extra-key",
        ),
        pytest.param(
            {"action": "finish", "stage_id": 123, "deadline": 1.0},
            id="finish-invalid-stage-id",
        ),
    ],
)
def test_malformed_control_frames_return_invalid_request(serving_fixture, frame):
    admission = serving_fixture["admission"]
    response = _control(admission, frame)
    assert response["error"] == "invalid_request"
    assert "result" not in response
    assert admission._blocked is False
    assert admission._isolated is False
    assert _control(admission, {"action": "startup"})["result"]["revision"] == "rev-base"


@pytest.mark.parametrize(
    "bad_deadline",
    [
        pytest.param("soon", id="str"),
        pytest.param(None, id="none"),
        pytest.param(True, id="bool-true"),
        pytest.param(False, id="bool-false"),
        pytest.param(0, id="zero"),
        pytest.param(-1.0, id="negative"),
        pytest.param(10**400, id="overflow-int"),
    ],
)
def test_invalid_deadline_in_begin_and_finish_does_not_wedge_admission(
    serving_fixture, bad_deadline
):
    admission = serving_fixture["admission"]
    startup = _control(admission, {"action": "startup"})["result"]
    provenance = {key: value for key, value in startup.items() if key != "pid"}

    bad_begin = _control(
        admission,
        {
            "action": "begin",
            "stage": {
                "stage_id": "stage-1",
                "provenance": provenance,
                "limit": 1,
                "deadline": bad_deadline,
            },
        },
    )
    assert bad_begin["error"] == "invalid_request"
    assert admission._blocked is False
    assert admission._isolated is False

    valid_deadline = time.monotonic() + 5.0
    assert _control(
        admission,
        {
            "action": "begin",
            "stage": {
                "stage_id": "stage-1",
                "provenance": provenance,
                "limit": 1,
                "deadline": valid_deadline,
            },
        },
    )["result"] == {"stage_id": "stage-1"}

    bad_finish = _control(
        admission,
        {"action": "finish", "stage_id": "stage-1", "deadline": bad_deadline},
    )
    assert bad_finish["error"] == "invalid_request"
    assert admission._blocked is False
    assert admission._isolated is False

    finished = _control(
        admission,
        {"action": "finish", "stage_id": "stage-1", "deadline": valid_deadline},
    )
    assert finished["result"] == {"stage_id": "stage-1", "requests": []}


@pytest.mark.parametrize("bad_deadline", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_deadline_rejected_without_blocking(serving_fixture, bad_deadline):
    admission = serving_fixture["admission"]
    startup = _control(admission, {"action": "startup"})["result"]
    provenance = {key: value for key, value in startup.items() if key != "pid"}
    with pytest.raises(BoxError) as exc_info:
        admission._begin(
            {
                "stage_id": "stage-1",
                "provenance": provenance,
                "limit": 1,
                "deadline": bad_deadline,
            }
        )
    assert exc_info.value.code == "invalid_request"
    assert admission._blocked is False
    assert admission._isolated is False
    with pytest.raises(BoxError) as exc_info:
        admission._finish("stage-1", bad_deadline)
    assert exc_info.value.code == "invalid_request"
    assert admission._blocked is False
    assert admission._isolated is False
