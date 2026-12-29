"""CPU acceptance for opt-in frozen local calls and bounded module deltas."""

import gc
import sys
from contextlib import contextmanager
from dataclasses import replace
from threading import Event, Thread
from types import CodeType, FunctionType

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel import frozen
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


def _worker(tmp_path, monkeypatch, base, *, delta=False, captures=False):
    module = _load_module(tmp_path, monkeypatch, base)
    name = module.__name__
    targets = discover_targets(tmp_path, module, allow_source_deltas=delta)
    managed = ManagedModule(
        tmp_path, module, targets, allow_source_deltas=delta, allow_frozen_captures=captures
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


def _helper(code):
    return next(c for c in code.co_consts if isinstance(c, CodeType))


@contextmanager
def _freeze():
    if sys.implementation.name != "cpython" or sys.version_info[:2] not in frozen._MEASUREMENT_REFS:
        pytest.skip("requires calibrated CPython")
    already_frozen = gc.get_freeze_count()
    if not already_frozen:
        gc.freeze()
    try:
        assert gc.get_freeze_count()
        yield
    finally:
        if not already_frozen:
            gc.unfreeze()


@pytest.fixture
def frozen_heap():
    with _freeze():
        yield


@pytest.mark.usefixtures("frozen_heap")
def test_reference_measurement_overhead():
    indexed = {0: compile("pass", "<test>", "exec")}
    count = sys.getrefcount(indexed[0])
    assert count == frozen._MEASUREMENT_REFS[sys.version_info[:2]]


@pytest.mark.usefixtures("frozen_heap")
@pytest.mark.parametrize("delta", [False, True])
def test_frozen_install_change_remove_and_undo(tmp_path, monkeypatch, delta):
    prefix = LARGE if delta else ""
    module, endpoint, box = _worker(
        tmp_path, monkeypatch, prefix + BASE, captures=True, delta=delta
    )
    monkeypatch.setattr(gc, "get_referrers", lambda *_: pytest.fail("enumerated frozen heap"))
    for generation, (before, after, result) in enumerate(
        [(BASE, LOCAL, 10), (LOCAL, CHANGED, 9), (CHANGED, BASE, 5)]
    ):
        edit = _patch(module, prefix + before, prefix + after, delta=delta, generation=generation)
        reply = box.install(edit)
        assert reply["code"] == "ok", reply
        assert module.f(3, 2) == result and module.f.__doc__ is None
    assert box.uninstall()["code"] == "ok" and module.f(3, 2) == 9
    assert box.uninstall("p0")["code"] == "ok" and module.f(3, 2) == 5
    assert not endpoint.log.stack


@pytest.mark.usefixtures("frozen_heap")
def test_auto_binding_shares_helper_code_across_witness_switches(tmp_path, monkeypatch):
    module = _load_module(tmp_path, monkeypatch, LOCAL)
    managed = ManagedModule.inspect(tmp_path, module, {"f": ()}, allow_frozen_captures=True)
    endpoint = Endpoint(
        Identity("cpu", "lease", "local", 0, "start"),
        {},
        {},
        State(),
        module_resolver=lambda _: managed,
        auto_bind_modules=True,
    )
    box = Box(LocalLab(endpoint))
    result = box.install(_patch(module, LOCAL, CHANGED))
    assert result["code"] == "ok", result
    binding = managed.bindings["f"]
    assert _helper(binding.canonical_code) is _helper(binding.live_code)
    managed.deactivate()
    assert module.f(3, 2) == 9
    managed.activate()
    assert box.uninstall()["code"] == "ok"
    assert module.f(3, 2) == 10 and not endpoint.log.modules


@pytest.mark.usefixtures("frozen_heap")
def test_frozen_missing_journal_entry_cannot_be_offset_by_external_refs(tmp_path, monkeypatch):
    module, endpoint, box = _worker(tmp_path, monkeypatch, BASE, captures=True)
    assert box.install(_patch(module, BASE, LOCAL))["code"] == "ok"
    installed = endpoint.log.stack[-1]
    kept = next(e for e in installed.undo if e.slot and e.slot.name == "live_code")
    installed.undo = tuple(e for e in installed.undo if e is not kept)
    result = box.uninstall()
    assert result["code"] == "in_doubt" and "journal" in result["details"]["reason"]
    assert box.isolated and module.f(3, 2) == 10


@pytest.mark.usefixtures("frozen_heap")
@pytest.mark.parametrize("parent", [True, False])
@pytest.mark.parametrize(
    "body",
    [
        LOCAL.replace("return helper()", "return helper"),
        LOCAL.replace("return helper()", "return helper").replace("x + y + 5", "5"),
        LOCAL.replace("return helper()", "return list([helper])"),
        LOCAL.replace("return helper()", "return locals()"),
        LOCAL.replace("return x + y + 5", "yield x"),
        LOCAL.replace("def helper()", "async def helper()"),
        LOCAL.replace("return helper()", "def helper(): return y\n    return helper()"),
    ],
)
def test_frozen_refuses_escaping_or_unmapped_helpers(tmp_path, monkeypatch, parent, body):
    before, after = (body, BASE) if parent else (BASE, body)
    module, endpoint, box = _worker(tmp_path, monkeypatch, before, captures=True)
    result = box.install(_patch(module, before, after))
    assert result["code"] == "restart_required", result
    assert not endpoint.log.stack and endpoint.log.state.requests == 5


@pytest.mark.parametrize("live", [False, True])
def test_frozen_unlisted_owner_before_prepare(tmp_path, monkeypatch, live):
    module, endpoint, box = _worker(tmp_path, monkeypatch, LOCAL, captures=True)
    code = _helper(endpoint.log.modules[module.__name__].bindings["f"].canonical_code)
    if live:
        holder = FunctionType(code, {}, closure=((lambda: live).__closure__[0],) * 2)
    else:
        holder = [code]
    del code
    with _freeze():
        monkeypatch.setattr(gc, "get_referrers", lambda *_: [])
        result = box.install(_patch(module, LOCAL, BASE))
    assert result["code"] == "restart_required" and "unaccounted" in result["details"]["reason"]
    assert holder and module.f(3, 2) == 10 and not endpoint.log.stack


@pytest.mark.usefixtures("frozen_heap")
def test_frozen_active_frame_rejects_before_write(tmp_path, monkeypatch):
    before = BASE.replace("return x + y", "x.set()\n    y.wait()")
    module, endpoint, box = _worker(tmp_path, monkeypatch, before, captures=True)
    started, release = Event(), Event()
    thread = Thread(target=module.f, args=(release, started))
    thread.start()
    try:
        assert started.wait(5)
        reply = box.install(replace(_patch(module, before, LOCAL), targets=()))
        assert reply["code"] == "restart_required" and "live frame" in reply["details"]["reason"]
        assert not endpoint.log.stack
    finally:
        release.set()
        thread.join(5)


@pytest.mark.usefixtures("frozen_heap")
@pytest.mark.parametrize("undo", [False, True])
@pytest.mark.parametrize("fault", ["slot", "count", "proof"])
def test_frozen_rechecks_at_commit_and_undo(tmp_path, monkeypatch, undo, fault):
    module, endpoint, box = _worker(tmp_path, monkeypatch, LOCAL, captures=True)
    edit = _patch(module, LOCAL, CHANGED)
    if undo:
        assert box.install(edit)["code"] == "ok"
        wire = command(box, "uninstall", {"patch_id": None})
    else:
        wire = command(box, "install", edit.payload())
    plan = endpoint.preflight_mutation(wire)
    change = plan[0][0]
    if fault == "slot":
        compiled = change.plan.codes["f"]
        count = sys.getrefcount(change.frozen[0].after[1])
        external = compiled.live
        object.__setattr__(compiled, "live", external.replace())
        after = sys.getrefcount(change.frozen[0].after[1])
        assert after == count
    else:
        if fault == "proof":
            change.frozen = ()
        external = [_helper(module.f.__code__)]
        assert external
    result = decode(endpoint.apply_prepared(wire, plan))
    assert result["code"] == ("in_doubt" if undo else "restart_required"), result
    assert ("unaccounted" if fault == "count" else "slot") in result["details"]["reason"]
    assert endpoint._isolated is undo and len(endpoint.log.stack) == int(undo)


@pytest.mark.usefixtures("frozen_heap")
def test_frozen_rollback_requires_proof_slot(tmp_path, monkeypatch):
    module, endpoint, box = _worker(tmp_path, monkeypatch, BASE, captures=True)
    wire = command(box, "install", _patch(module, BASE, LOCAL).payload())
    plan = endpoint.preflight_mutation(wire)

    def fail():
        plan[0][0].frozen = ()
        raise ValueError("reset failed")

    endpoint.log.state.reset = fail
    assert decode(endpoint.apply_prepared(wire, plan))["code"] == "in_doubt"
    assert endpoint._isolated


@pytest.mark.usefixtures("frozen_heap")
@pytest.mark.parametrize("access", ["visible()", "builtins.vars()", "vars(*())"])
def test_frame_alias_cannot_return_helper(tmp_path, monkeypatch, access):
    imports = "import builtins\nfrom builtins import locals as visible\n"
    before = imports + BASE
    after = imports + LOCAL.replace("return helper()", f"return helper(), {access}['helper']")
    module, endpoint, box = _worker(tmp_path, monkeypatch, before, captures=True)
    result = box.install(replace(_patch(module, before, after), targets=()))
    assert result["code"] == "restart_required" and not endpoint.log.stack


@pytest.mark.usefixtures("frozen_heap")
def test_direct_calls_follow_lexical_bindings(tmp_path, monkeypatch):
    prefix = "def g(x):\n    return x\n"
    before = prefix + LOCAL
    moved = before.replace("return x\n", "x += 1\n    return x\n")
    after = moved.replace(
        "return helper()",
        "def other(helper): return helper + 1\n"
        "    currentframe = 2\n"
        "    return helper() + other(currentframe)",
    )
    module, _, box = _worker(tmp_path, monkeypatch, before, captures=True)
    assert box.install(replace(_patch(module, before, moved), targets=("g",)))["code"] == "ok"
    assert box.install(_patch(module, moved, after, generation=1))["code"] == "ok"
    assert module.f(3, 2) == 13
    assert box.uninstall("p0")["code"] == "ok" and module.f(3, 2) == 10


@pytest.mark.usefixtures("frozen_heap")
def test_batch_undo_through_binding_removal(tmp_path, monkeypatch):
    keep = "def g(): return 0\n"
    module, _, box = _worker(tmp_path, monkeypatch, keep + BASE, captures=True)
    assert box.install(_patch(module, keep + BASE, keep + LOCAL))["code"] == "ok"
    removal = replace(_patch(module, keep + LOCAL, keep, generation=1), targets=())
    assert box.install(removal)["code"] == "ok" and not hasattr(module, "f")
    assert box.uninstall("p0")["code"] == "ok" and module.f(3, 2) == 5


@pytest.mark.usefixtures("frozen_heap")
def test_witness_changed_between_preflight_and_commit(tmp_path, monkeypatch):
    module, endpoint, box = _worker(tmp_path, monkeypatch, LOCAL, captures=True)
    wire = command(box, "install", _patch(module, LOCAL, CHANGED).payload())
    plan = endpoint.preflight_mutation(wire)
    managed = endpoint.log.modules[module.__name__]
    managed.deactivate()
    monkeypatch.setattr(managed, "apply", lambda *_: pytest.fail("wrote after witness drift"))
    assert decode(endpoint.apply_prepared(wire, plan))["code"] == "restart_required"


@pytest.mark.skipif(gc.get_freeze_count() != 0, reason="needs an initially enumerable heap")
def test_enumerable_history_before_frozen_edit(tmp_path, monkeypatch):
    module, _, box = _worker(tmp_path, monkeypatch, BASE, captures=True)
    assert box.install(_patch(module, BASE, LOCAL))["code"] == "ok"
    with _freeze():
        assert box.install(_patch(module, LOCAL, CHANGED, generation=1))["code"] == "ok"
        assert box.uninstall()["code"] == "ok" and module.f(3, 2) == 10
        assert box.uninstall()["code"] == "ok" and module.f(3, 2) == 5


@pytest.mark.skipif(gc.get_freeze_count() != 0, reason="needs an initially enumerable heap")
@pytest.mark.parametrize("fault", [None, "missing_edge", "live_helper"])
def test_direct_calls_reproved_after_freeze(tmp_path, monkeypatch, fault):
    module, endpoint, box = _worker(tmp_path, monkeypatch, LOCAL, captures=True)
    wire = command(box, "install", _patch(module, LOCAL, CHANGED).payload())
    plan = endpoint.preflight_mutation(wire)
    with _freeze():
        monkeypatch.setattr(gc, "get_referrers", lambda *_: pytest.fail("enumerated frozen heap"))
        assert decode(endpoint.apply_prepared(wire, plan))["code"] == "ok"
        change = plan[0][0]
        if fault == "missing_edge":
            held = change.plan.reversals.pop()
            assert held.code is _helper(module.f.__code__)
        elif fault == "live_helper":
            held = _helper(module.f.__code__)
        undo = command(endpoint, "uninstall", {"patch_id": None})
        result = decode(endpoint.handle(undo.wire()))
        assert result["code"] == ("in_doubt" if fault else "ok"), result
        assert module.f(3, 2) == (9 if fault else 10)


@pytest.mark.skipif(gc.get_freeze_count() != 0, reason="needs an initially enumerable heap")
@pytest.mark.parametrize("undo", [False, True])
def test_freeze_invalidates_enumeration_with_escaped_helper(tmp_path, monkeypatch, undo):
    before = LOCAL.replace("return helper()", "return helper")
    after = before.replace("+ 5", "+ 7")
    module, endpoint, box = _worker(tmp_path, monkeypatch, before, captures=True)
    edit = _patch(module, before, after)
    if undo:
        assert box.install(edit)["code"] == "ok"
        escaped = module.f(4, 2)
        with _freeze():
            assert box.uninstall()["code"] == "in_doubt" and box.isolated
        assert escaped() == module.f(4, 2)() == 13
    else:
        wire = command(box, "install", edit.payload())
        plan = endpoint.preflight_mutation(wire)
        escaped = module.f(4, 2)
        with _freeze():
            assert decode(endpoint.apply_prepared(wire, plan))["code"] == "restart_required"
        assert escaped() == module.f(4, 2)() == 11


@pytest.mark.usefixtures("frozen_heap")
@pytest.mark.parametrize("leak", [False, True])
def test_frozen_rollback_proof(tmp_path, monkeypatch, leak):
    module, endpoint, box = _worker(tmp_path, monkeypatch, LARGE + BASE, delta=True, captures=True)
    held = []

    def fail():
        if leak:
            held.append(_helper(module.f.__code__))
        raise ValueError("injected reset failure")

    endpoint.log.state.reset = fail
    result = box.install(_patch(module, LARGE + BASE, LARGE + LOCAL, delta=True))
    assert result["code"] == ("in_doubt" if leak else "rolled_back"), result
    assert box.isolated is leak
    if not leak:
        assert result["details"]["source_hashes"] == {module.__name__: source_hash(LARGE + BASE)}
        assert module.f(3, 2) == 5


@pytest.mark.usefixtures("frozen_heap")
@pytest.mark.parametrize("undo", [False, True])
def test_frozen_group_reversal(tmp_path, monkeypatch, undo):
    module, endpoint, box = _worker(tmp_path, monkeypatch, BASE, captures=True)
    edit = _patch(module, BASE, LOCAL)
    if undo:
        assert box.install(edit)["code"] == "ok"
        wire = command(box, "uninstall", {"patch_id": None})
    else:
        wire = command(box, "install", edit.payload())
    plan = endpoint.preflight_mutation(wire)
    checkpoint = endpoint.log.checkpoint(plan[0])
    assert decode(endpoint.apply_prepared(wire, plan, checkpoint=checkpoint))["code"] == "ok"
    assert endpoint.log.reverse(checkpoint)["restored_request_state"]
    assert module.f(3, 2) == (10 if undo else 5)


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
