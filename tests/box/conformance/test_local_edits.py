"""CPU acceptance for bounded module deltas."""

from dataclasses import replace

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import ManagedModule, discover_targets
from inferrsi.box.patch import (
    MAX_DELTA_SOURCE_BYTES,
    CompoundPatchSpec,
    PatchSpec,
    SourceDelta,
    validate_source,
)
from inferrsi.box.protocol import MAX_SOURCE_BYTES, BoxError, Identity, decode, encode, source_hash
from tests.box.conformance.test_safepoint_gc_batching import _load_module
from tests.box.conformance.test_structural_transactions import LocalLab, State, command

BASE = "def f(y, x):\n    return x + y\n"
LOCAL = """\
def f(y, x):
    def helper():
        return x + y + 5
    return helper()
"""
CHANGED = LOCAL.replace("x + y + 5", "x + 7")
LARGE = "#例" + "x" * (MAX_SOURCE_BYTES + 10) + "\n"


def _worker(tmp_path, monkeypatch, base, *, delta=False):
    module = _load_module(tmp_path, monkeypatch, base)
    name = module.__name__
    targets = discover_targets(tmp_path, module, allow_source_deltas=delta)
    managed = ManagedModule(
        tmp_path, module, targets, allow_source_deltas=delta
    )
    endpoint = Endpoint(Identity("cpu", "lease", "local", 0, "start"), {name: managed}, {}, State())
    return module, endpoint, Box(LocalLab(endpoint), source_bases={name: base} if delta else {})


def _patch(module, before, after, *, delta=False, generation=0):
    source = after
    if delta:
        start = len(before.split("def f")[0].encode())
        text = after.encode()[start:].decode()
        source = SourceDelta(((start, len(before.encode()), text),), source_hash(after))
    return PatchSpec(
        f"p{generation}", module.__name__, "cpu", generation, source_hash(before), ("f",), source
    )


def test_delta_multiple_utf8_ranges_and_exact_limit(tmp_path, monkeypatch):
    before = "#例\n" + BASE
    module, endpoint, box = _worker(tmp_path, monkeypatch, before, delta=True)
    text = "文" + "x" * (MAX_SOURCE_BYTES - 4)
    end = before.encode().index(b"+")
    candidate = before.replace("例", text).replace("+", "-")
    delta = SourceDelta(((1, 4, text), (end, end + 1, "-")), source_hash(candidate))
    patch = replace(_patch(module, before, candidate), source=delta)
    assert box.install(patch)["code"] == "ok"
    assert endpoint.log.modules[module.__name__].source == candidate
    assert module.f(3, 2) == -1 and box.uninstall()["code"] == "ok"


def test_delta_parent_rechecked_at_commit(tmp_path, monkeypatch):
    module, endpoint, box = _worker(tmp_path, monkeypatch, BASE, delta=True)
    patch = _patch(module, BASE, BASE.replace("+", "-"), delta=True)
    wire = command(box, "install", patch.payload())
    plan = endpoint.preflight_mutation(wire)
    endpoint.log.modules[module.__name__].source += "# changed parent\n"
    assert decode(endpoint.apply_prepared(wire, plan))["code"] == "base_mismatch"
    assert not endpoint.log.stack and module.f(3, 2) == 5


def test_delta_digest_only_round_trip_and_retry(tmp_path, monkeypatch):
    before = LARGE + BASE
    after = before.replace("x + y", "x - y")
    module, endpoint, box = _worker(tmp_path, monkeypatch, before, delta=True)
    name = module.__name__
    original = endpoint.handle

    def exchange(data):
        reply = original(data)
        assert len(data) < 2048 and len(reply) < 2048
        return reply

    monkeypatch.setattr(endpoint, "handle", exchange)
    details = box.source(name)["details"]
    assert "source" not in details and details["source_hash"] == source_hash(before)
    assert details["bindings"]["f"] and details["patch_stack"] == []
    assert box.install(_patch(module, before, after))["code"] == "oversize"
    edit = _patch(module, before, after, delta=True)
    first = box.install(edit, operation_id="once")
    assert first["code"] == "ok" and module.f(3, 2) == -1
    assert box.install(edit, operation_id="once") == first
    assert box.source(name)["details"]["source_hash"] == source_hash(after)
    assert box.uninstall()["code"] == "ok" and module.f(3, 2) == 5
    assert box.source(name)["details"]["source_hash"] == source_hash(before)


@pytest.mark.parametrize(
    "fault,expected",
    [
        ("base", "base_mismatch"),
        ("candidate", "binding_mismatch"),
        ("past_end", "invalid_request"),
        ("unordered", "invalid_request"),
        ("overlap", "invalid_request"),
        ("boolean", "invalid_request"),
        ("split_utf8", "invalid_request"),
        ("split_end", "invalid_request"),
        ("oversize", "oversize"),
        ("syntax", "restart_required"),
    ],
)
def test_delta_each_side_refuses_before_write(tmp_path, monkeypatch, fault, expected):
    before = LARGE + BASE
    module, endpoint, box = _worker(tmp_path, monkeypatch, before, delta=True)
    edit = _patch(module, before, LARGE + ("def f(:" if fault == "syntax" else LOCAL), delta=True)
    ranges = {
        "past_end": ((0, len(before.encode()) + 1, ""),),
        "unordered": ((7, 9, ""), (4, 6, "")),
        "overlap": ((4, 7, ""), (6, 8, "")),
        "boolean": ((False, 1, ""),),
        "split_utf8": ((2, 4, ""),),
        "split_end": ((0, 2, ""),),
        "oversize": ((0, 0, "例" * (MAX_SOURCE_BYTES // 3 + 1)),),
    }
    if fault == "base":
        edit = replace(edit, base_hash=source_hash(before.replace("例", "外")))
    elif fault == "candidate":
        edit = replace(edit, source=replace(edit.source, candidate_hash=source_hash(BASE)))
    elif fault in ranges:
        edit = replace(edit, source=replace(edit.source, ranges=ranges[fault]))
    if fault != "syntax":
        monkeypatch.setattr(box._lab, "exchange", lambda *_: pytest.fail("sent invalid delta"))
    assert box.install(edit)["code"] == expected
    wire = command(box, "install", edit.payload())
    assert decode(endpoint.handle(wire.wire()))["code"] == expected
    assert module.f(3, 2) == 5 and not endpoint.log.stack and endpoint.log.state.requests == 5


def test_delta_needs_both_opt_ins(tmp_path, monkeypatch):
    module, endpoint, box = _worker(tmp_path, monkeypatch, BASE)
    edit = _patch(module, BASE, CHANGED, delta=True)
    assert box.install(edit)["code"] == "restart_required"
    other = Box(LocalLab(endpoint), source_bases={module.__name__: BASE})
    assert other.source(module.__name__)["code"] == "restart_required"
    assert other.install(edit)["code"] == "restart_required"


def test_full_candidate_from_large_managed_parent(tmp_path, monkeypatch):
    before = LARGE + BASE
    module, _, box = _worker(tmp_path, monkeypatch, before, delta=True)
    assert box.install(_patch(module, before, BASE.replace("+", "-")))["code"] == "ok"
    assert module.f(3, 2) == -1
    assert box.uninstall()["code"] == "ok"
    assert box.source(module.__name__)["details"]["source_hash"] == source_hash(before)


def test_initial_reset_cannot_enroll_a_different_parent(tmp_path, monkeypatch):
    module, endpoint, _ = _worker(tmp_path, monkeypatch, BASE, delta=True)
    box = Box(LocalLab(endpoint), source_bases={module.__name__: LOCAL})
    assert box.reset()["code"] == "in_doubt" and box.isolated


def test_delta_parent_limit_applies_to_both_sides(tmp_path, monkeypatch):
    source = "#" + "例" * (MAX_DELTA_SOURCE_BYTES // 3) + "\n" + BASE
    module = _load_module(tmp_path, monkeypatch, source)
    with pytest.raises(BoxError, match="cannot read managed source"):
        ManagedModule(tmp_path, module, {"f": ()}, allow_source_deltas=True)
    with pytest.raises(BoxError, match="size limit"):
        Box(LocalLab(None), source_bases={module.__name__: source})


def test_delta_oversize_and_transaction_budget(tmp_path, monkeypatch):
    before = "#" + "x" * (MAX_DELTA_SOURCE_BYTES - len(BASE) - 2) + "\n" + BASE
    after = before.replace("x + y", "x - y")
    assert len(before.encode()) == len(after.encode()) == MAX_DELTA_SOURCE_BYTES
    with pytest.raises(BoxError, match="size limit"):
        validate_source(before)
    modules = [_load_module(tmp_path, monkeypatch, before) for _ in range(9)]
    managed = {
        m.__name__: ManagedModule(tmp_path, m, {"f": ()}, allow_source_deltas=True) for m in modules
    }
    endpoint = Endpoint(Identity("cpu", "lease", "local", 0, "start"), managed, {}, State())
    box = Box(LocalLab(endpoint), source_bases=dict.fromkeys(managed, before), timeout=20)
    assert box.install(_patch(modules[0], before, after + " ", delta=True))["code"] == "oversize"
    edits = tuple(_patch(m, before, after, delta=True) for m in modules)
    group = CompoundPatchSpec("group", edits)
    assert box.install(group)["code"] == "oversize"
    wire = command(box, "install", group.payload())
    assert decode(endpoint.handle(wire.wire()))["code"] == "oversize"
    assert all(m.f(3, 2) == 5 for m in modules) and not endpoint.log.stack
    assert box.install(CompoundPatchSpec("group", edits[:8]))["code"] == "ok"
    assert box.uninstall()["code"] == "ok"
    assert all(m.f(3, 2) == 5 for m in modules)


def test_delta_rejects_forged_success(tmp_path, monkeypatch):
    module, endpoint, box = _worker(tmp_path, monkeypatch, BASE, delta=True)
    original = endpoint.handle

    def corrupt(data):
        receipt = decode(original(data))
        receipt["details"]["source_hashes"][module.__name__] = source_hash(BASE)
        return encode(receipt)

    monkeypatch.setattr(endpoint, "handle", corrupt)
    edit = _patch(module, BASE, BASE.replace("+", "-"), delta=True)
    assert box.install(edit)["code"] == "in_doubt"
    assert box.isolated
