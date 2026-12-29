"""Conformance tests for Box safe-point GC batching and closed-world refcount gating."""

from __future__ import annotations

import dis
import gc
import importlib
import os
import subprocess
import sys
import types
import weakref
from contextlib import closing
from pathlib import Path
from time import monotonic
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import (
    ClosureReversal,
    LocalCapture,
    ManagedModule,
    _plan_code_refcounts,
    arm_closures,
    restore_closures,
    verify_captures,
)
from inferrsi.box.kernel.transaction import TransactionLog
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Identity, source_hash
from tests.box.conformance.test_structural_transactions import LocalLab


class _State:
    reset_items = ("kv",)

    def __init__(self):
        self.value = 0
        self.on_reset = None

    def snapshot(self):
        return self.value

    def reset(self):
        if self.on_reset is not None:
            self.on_reset()
        return ("kv",)

    def restore(self, snap):
        self.value = snap


class _Pause:
    def __await__(self):
        yield "paused"


def _load_module(tmp_path: Path, monkeypatch, source: str, prefix: str = "box_gc"):
    name = f"{prefix}_{uuid4().hex[:10]}"
    (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _setup_log(tmp_path: Path, monkeypatch, source: str, targets, *, auto_bind: bool = False):
    module = _load_module(tmp_path, monkeypatch, source)
    state = _State()
    if auto_bind:
        managed = ManagedModule(tmp_path, module, {t: () for t in targets}, instrument=False)
        log = TransactionLog(
            {},
            state,
            module_resolver=lambda _name: managed,
            auto_bind_modules=True,
        )
    else:
        managed = ManagedModule(tmp_path, module, {t: () for t in targets}, instrument=True)
        log = TransactionLog({module.__name__: managed}, state)
    return module, managed, log, state


def _install(log: TransactionLog, module, old_src: str, new_src: str, patch_id: str = "p1"):
    patch = PatchSpec(patch_id, module.__name__, "inst", 0, source_hash(old_src), (), new_src)
    plan = log.install(patch)
    return log.execute(*plan, monotonic() + 30.0)


def _uninstall(log: TransactionLog, patch_id: str | None = None):
    plan = log.uninstall(patch_id)
    return log.execute(*plan, monotonic() + 30.0)


def _count_gc_scans(monkeypatch, fn):
    orig_ref = gc.get_referrers
    orig_obj = gc.get_objects
    counts = {"referrers": 0, "objects": 0}

    def wrapped_ref(*args):
        counts["referrers"] += 1
        return orig_ref(*args)

    def wrapped_obj(*args, **kwargs):
        counts["objects"] += 1
        return orig_obj(*args, **kwargs)

    monkeypatch.setattr(gc, "get_referrers", wrapped_ref)
    monkeypatch.setattr(gc, "get_objects", wrapped_obj)
    return fn(), counts


@pytest.fixture
def enumerable_heap():
    if gc.get_freeze_count():
        pytest.skip("interpreter heap is frozen")


@pytest.mark.usefixtures("enumerable_heap")
@pytest.mark.parametrize("kind", ["unstarted_gen", "suspended_gen", "yield_from", "coro", "agen"])
def test_batched_referrers_detects_all_suspended_frame_types_and_cycles(
    tmp_path, monkeypatch, kind
):
    base = "def f(x, pause=None):\n    return x\n"
    bodies = {
        "unstarted_gen": "def f(x, pause=None):\n    return (x + i for i in range(3))\n",
        "suspended_gen": "def f(x, pause=None):\n    return (x + i for i in range(3))\n",
        "yield_from": (
            "def f(x, pause=None):\n"
            "    def sub():\n"
            "        yield x\n"
            "        yield x + 1\n"
            "    def top():\n"
            "        yield from sub()\n"
            "    return top()\n"
        ),
        "coro": (
            "def f(x, pause=None):\n"
            "    async def inner():\n"
            "        await pause()\n"
            "        return x\n"
            "    return inner()\n"
        ),
        "agen": (
            "def f(x, pause=None):\n"
            "    async def inner():\n"
            "        yield x\n"
            "        yield x + 1\n"
            "    return inner()\n"
        ),
    }
    mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("f",))
    status, _ = _install(log, mod, base, bodies[kind])
    assert status == "ok"

    obj = mod.f(7, _Pause)
    if kind in ("suspended_gen", "yield_from"):
        assert next(obj) == 7
    elif kind == "coro":
        assert obj.send(None) == "paused"
    elif kind == "agen":
        with pytest.raises(StopIteration):
            obj.__anext__().send(None)

    w = weakref.ref(obj)
    gc.disable()
    try:
        cycle_holder = [obj]
        cycle_holder.append(cycle_holder)
        del obj, cycle_holder
        assert w() is not None
        with pytest.raises(BoxError, match="suspended frame") as exc_info:
            _uninstall(log)
        assert exc_info.value.code == "in_doubt"
    finally:
        held = w()
        if held is not None:
            if kind == "agen":
                with pytest.raises(StopIteration):
                    held.aclose().send(None)
            else:
                held.close()
            del held
        gc.enable()
        gc.collect()


@pytest.mark.usefixtures("enumerable_heap")
def test_closed_generator_coroutine_and_async_generator_allow_uninstall(tmp_path, monkeypatch):
    base = "def g(x):\n    return x\ndef c(x):\n    return x\ndef a(x):\n    return x\n"
    new = (
        "def g(x):\n    return (x + i for i in range(2))\n"
        "def c(x):\n    async def inner():\n        return x\n    return inner()\n"
        "def a(x):\n    async def inner():\n        yield x\n    return inner()\n"
    )
    mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("g", "c", "a"))
    assert _install(log, mod, base, new)[0] == "ok"

    gen = mod.g(1)
    coro = mod.c(2)
    agen = mod.a(3)
    gen.close()
    coro.close()
    with pytest.raises(StopIteration):
        agen.aclose().send(None)

    assert _uninstall(log)[0] == "ok"
    del gen, coro, agen


@pytest.mark.usefixtures("enumerable_heap")
@pytest.mark.parametrize("drop_holder", ["captures", "reversals_verify", "reversals_gen", "codes"])
def test_missing_internal_ref_and_external_ref_cannot_cancel_out(
    tmp_path, monkeypatch, drop_holder
):
    base = "def f(x):\n    return x + 1\n"
    if drop_holder == "reversals_gen":
        new = "def f(x):\n    return (x + i for i in range(3))\n"
    else:
        new = "def f(x):\n    def inner():\n        return x + 2\n    return inner\n"
    mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("f",))
    assert _install(log, mod, base, new)[0] == "ok"
    entry = log.stack[-1]
    plan = entry.changes[0].plan

    leaked = mod.f(9)
    foreign = None
    try:
        if drop_holder == "captures":
            armed = entry.closures[0].armed_refcount
            assert armed is not None
            plan.captures.clear()
            rc = sys.getrefcount(entry.closures[0].code) - 1
            assert rc == armed
            with pytest.raises(BoxError) as exc_info:
                _uninstall(log)
            assert exc_info.value.code == "in_doubt"
        elif drop_holder == "reversals_verify":
            capture = plan.captures["f"]
            armed = capture.armed_refcounts[id(capture.candidate[0])]
            foreign = types.FunctionType(
                capture.candidate[0], {}, "evil", None, leaked.__closure__
            )
            del leaked
            leaked = None
            plan.reversals.clear()
            entry.closures = ()
            rc = sys.getrefcount(capture.candidate[0]) - 1
            assert rc == armed
            with pytest.raises(BoxError, match="cannot verify a live nested function") as exc_info:
                verify_captures((capture,), undo=True, changes=entry.changes)
            assert exc_info.value.code == "in_doubt"
        elif drop_holder == "reversals_gen":
            assert next(leaked) == 9
            capture = plan.captures["f"]
            armed = capture.armed_refcounts[id(capture.candidate[0])]
            plan.reversals.clear()
            entry.closures = ()
            rc = sys.getrefcount(capture.candidate[0]) - 1
            assert rc >= armed
            with pytest.raises(BoxError, match="suspended frame") as exc_info:
                _uninstall(log)
            assert exc_info.value.code == "in_doubt"
        else:
            armed = entry.closures[0].armed_refcount
            assert armed is not None
            plan.codes.pop("f")
            with pytest.raises(BoxError) as exc_info:
                _uninstall(log)
            assert exc_info.value.code == "in_doubt"
    finally:
        if drop_holder == "reversals_gen" and leaked is not None:
            leaked.close()
        del leaked, foreign


@pytest.mark.usefixtures("enumerable_heap")
def test_direct_unarmed_verify_and_restore_fail_closed_without_changes(tmp_path, monkeypatch):
    base = "def f(x):\n    return x + 1\n"
    new = "def f(x):\n    return (x + i for i in range(3))\n"
    mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("f",))
    assert _install(log, mod, base, new)[0] == "ok"
    capture = log.stack[-1].changes[0].plan.captures["f"]
    gen = mod.f(5)
    assert next(gen) == 5
    try:
        with pytest.raises(BoxError, match="suspended frame") as exc_info:
            capture.verify(undo=True)
        assert exc_info.value.code == "in_doubt"
    finally:
        gen.close()


@pytest.mark.usefixtures("enumerable_heap")
def test_pre_arm_external_ref_swap_attack_fails_closed(tmp_path, monkeypatch):
    base = "def f(x):\n    return x + 1\n"
    new = "def f(x):\n    def inner():\n        return x + 2\n    return inner\n"
    mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("f",))
    patch = PatchSpec("p_swap", mod.__name__, "inst", 0, source_hash(base), (), new)
    changes, stack, details = log.install(patch)
    extra_ref = changes[0].plan.reversals[0].code
    assert log.execute(changes, stack, details, monotonic() + 30.0)[0] == "ok"
    assert log.stack[-1].closures[0].armed_refcount is None
    del extra_ref

    leaked = mod.f(11)
    try:
        with pytest.raises(BoxError) as exc_info:
            _uninstall(log)
        assert exc_info.value.code == "in_doubt"
    finally:
        del leaked


@pytest.mark.usefixtures("enumerable_heap")
def test_migrated_closure_dies_while_new_closure_escapes(tmp_path, monkeypatch):
    base = (
        "def f(x):\n"
        "    def inner():\n"
        "        return x + 1\n"
        "    return inner\n"
    )
    new = (
        "def f(x):\n"
        "    y = x + 1\n"
        "    (lambda: y)()\n"
        "    def inner():\n"
        "        return x * 2\n"
        "    return inner\n"
    )
    mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("f",))
    pre = mod.f(5)
    assert _install(log, mod, base, new)[0] == "ok"
    entry = log.stack[-1]
    assert all(c.armed_refcount is None for c in entry.closures)
    migrated_codes = {id(code) for _, code in entry.changes[0].plan.codes["f"].nested}
    assert migrated_codes
    assert migrated_codes.isdisjoint(entry.changes[0].plan.captures["f"].armed_refcounts)
    assert pre() == 10
    del pre
    gc.collect()

    post = mod.f(7)
    assert post() == 14
    assert _uninstall(log)[0] == "ok"
    assert post() == 8


@pytest.mark.usefixtures("enumerable_heap")
def test_multi_target_cross_target_isolation_and_same_line_lambdas(tmp_path, monkeypatch):
    base = (
        "def target_a(x):\n"
        "    return x + 1\n"
        "def target_b(x):\n"
        "    return x + 2\n"
        "def lambdas(x):\n"
        "    return x\n"
    )
    new = (
        "def target_a(x):\n"
        "    def inner_a():\n"
        "        return x + 10\n"
        "    return inner_a\n"
        "def target_b(x):\n"
        "    def inner_b():\n"
        "        return x + 20\n"
        "    return inner_b\n"
        "def lambdas(x):\n"
        "    return (lambda: x, lambda: x)\n"
    )
    mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("target_a", "target_b", "lambdas"))
    assert _install(log, mod, base, new)[0] == "ok"

    pair = mod.lambdas(3)
    assert (pair[0](), pair[1]()) == (3, 3)
    del pair
    gc.collect()

    clean_res, counts = _count_gc_scans(monkeypatch, lambda: _uninstall(log))
    assert clean_res[0] == "ok"
    assert counts["referrers"] == 0 and counts["objects"] == 0

    assert _install(log, mod, base, new, patch_id="p2")[0] == "ok"
    leaked_a = mod.target_a(4)
    try:
        with pytest.raises(BoxError) as exc_info:
            _uninstall(log)
        assert exc_info.value.code == "in_doubt"
    finally:
        del leaked_a

    mod2, _, log2, _ = _setup_log(tmp_path, monkeypatch, base, ("target_a", "target_b", "lambdas"))
    assert _install(log2, mod2, base, new)[0] == "ok"
    nested_code = next(
        c for c in mod2.target_a.__code__.co_consts if isinstance(c, types.CodeType)
    )
    helper = mod2.target_a(1)
    foreign = types.FunctionType(nested_code, {}, "foreign", None, helper.__closure__)
    del helper
    try:
        with pytest.raises(BoxError, match="cannot verify a live nested function") as exc_info:
            verify_captures(
                tuple(log2.stack[-1].changes[0].plan.captures.values()),
                undo=True,
                changes=log2.stack[-1].changes,
            )
        assert exc_info.value.code == "in_doubt"
    finally:
        del foreign, nested_code


@pytest.mark.usefixtures("enumerable_heap")
def test_witness_targets_toggle_clean_zero_scan_and_leak_detection(tmp_path, monkeypatch):
    base = "def f(x):\n    return x + 1\ndef g(x):\n    return x + 2\n"
    new = (
        "def f(x):\n"
        "    def outer():\n"
        "        def deep():\n"
        "            return x + 10\n"
        "        return deep\n"
        "    return outer()\n"
        "def g(x):\n"
        "    return (x + i for i in range(x))\n"
    )
    mod, mm, log, _ = _setup_log(tmp_path, monkeypatch, base, ("f", "g"), auto_bind=True)
    assert _install(log, mod, base, new)[0] == "ok"
    mm.deactivate()
    assert mod.f(5)() == 15
    assert list(mod.g(3)) == [3, 4, 5]
    mm.activate()
    un_res, counts = _count_gc_scans(monkeypatch, lambda: _uninstall(log))
    assert un_res[0] == "ok"
    assert counts["referrers"] == 0 and counts["objects"] == 0

    mod2, mm2, log2, _ = _setup_log(tmp_path, monkeypatch, base, ("f", "g"), auto_bind=True)
    assert _install(log2, mod2, base, new)[0] == "ok"
    mm2.deactivate()
    leaked_deep = mod2.f(5)
    mm2.activate()
    try:
        with pytest.raises(BoxError) as exc_info:
            _uninstall(log2)
        assert exc_info.value.code == "in_doubt"
    finally:
        del leaked_deep

    mod3, mm3, log3, _ = _setup_log(tmp_path, monkeypatch, base, ("f", "g"), auto_bind=True)
    assert _install(log3, mod3, base, new)[0] == "ok"
    mm3.deactivate()
    leaked_gen = mod3.g(3)
    assert next(leaked_gen) == 3
    mm3.activate()
    try:
        with pytest.raises(BoxError, match="suspended frame") as exc_info:
            _uninstall(log3)
        assert exc_info.value.code == "in_doubt"
    finally:
        leaked_gen.close()


@pytest.mark.usefixtures("enumerable_heap")
def test_rollback_clean_zero_scan_and_leaked_in_doubt_isolation(tmp_path, monkeypatch):
    base = "def f(x):\n    return x + 1\n"
    new = "def f(x):\n    def inner():\n        return x + 2\n    return inner\n"
    mod, _, log, state = _setup_log(tmp_path, monkeypatch, base, ("f",))
    state.on_reset = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    res, counts = _count_gc_scans(monkeypatch, lambda: _install(log, mod, base, new))
    assert res[0] == "rolled_back"
    assert counts["referrers"] == 0 and counts["objects"] == 0
    assert mod.f(3) == 4

    mod2 = _load_module(tmp_path, monkeypatch, base, prefix="box_iso")
    state2 = _State()
    leaked = []

    def leak_and_fail():
        leaked.append(mod2.f(3))
        raise RuntimeError("boom after leak")

    state2.on_reset = leak_and_fail
    mm2 = ManagedModule(tmp_path, mod2, {"f": ()})
    identity = Identity(uuid4().hex, "lease", "cpu-0", 0, uuid4().hex)
    endpoint = Endpoint(identity, {mod2.__name__: mm2}, {"run": lambda x: mod2.f(x)}, state2)
    box = Box(LocalLab(endpoint), timeout=10)
    patch = PatchSpec(
        "p_rb_iso", mod2.__name__, identity.instance_id, 0, source_hash(base), (), new
    )
    try:
        with closing(box):
            reply = box.install(patch)
            assert reply["code"] == "in_doubt"
            assert box.isolated
            follow = box.source(mod2.__name__)
            assert follow["code"] == "in_doubt"
    finally:
        leaked.clear()


def test_post_arm_gc_freeze_fails_closed_in_child_process():
    script = (
        "import gc, importlib, sys, tempfile\n"
        "gc.unfreeze()\n"
        "from pathlib import Path\n"
        "from time import monotonic\n"
        "from inferrsi.box.kernel.journal import Journal\n"
        "from inferrsi.box.kernel.swap import LocalCapture, ManagedModule, restore_closures\n"
        "from inferrsi.box.kernel.transaction import TransactionLog\n"
        "from inferrsi.box.patch import PatchSpec\n"
        "from inferrsi.box.protocol import BoxError, source_hash\n"
        "class S:\n"
        "    reset_items = ('kv',)\n"
        "    def snapshot(self): return 0\n"
        "    def reset(self): return ('kv',)\n"
        "    def restore(self, s): pass\n"
        "base = 'def f(x):\\n    return x + 1\\n'\n"
        "new = 'def f(x):\\n    return sum(x + i for i in range(x))\\n'\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    p = Path(td)\n"
        "    (p / 'm_frz.py').write_text(base, encoding='utf-8')\n"
        "    sys.path.insert(0, td)\n"
        "    mod = importlib.import_module('m_frz')\n"
        "    mm = ManagedModule(p, mod, {'f': ()})\n"
        "    log = TransactionLog({'m_frz': mm}, S())\n"
        "    patch = PatchSpec('p1', 'm_frz', 'i', 0, source_hash(base), (), new)\n"
        "    assert log.execute(*log.install(patch), monotonic() + 30)[0] == 'ok'\n"
        "    entry = log.stack[-1]\n"
        "    assert entry.closures and all(c.armed_refcount is not None for c in entry.closures)\n"
        "    gc.freeze()\n"
        "    try:\n"
        "        LocalCapture((), (), {}, {}).verify(undo=False)\n"
        "        raise AssertionError('expected restart_required')\n"
        "    except BoxError as exc:\n"
        "        assert exc.code == 'restart_required'\n"
        "    try:\n"
        "        LocalCapture((), (), {}, {}).verify(undo=True)\n"
        "        raise AssertionError('expected in_doubt')\n"
        "    except BoxError as exc:\n"
        "        assert exc.code == 'in_doubt'\n"
        "    orig_ref = gc.get_referrers\n"
        "    calls = [0]\n"
        "    def spy(*a):\n"
        "        calls[0] += 1\n"
        "        return orig_ref(*a)\n"
        "    gc.get_referrers = spy\n"
        "    try:\n"
        "        restore_closures(entry.closures, Journal(), lambda: None, changes=entry.changes)\n"
        "    finally:\n"
        "        gc.get_referrers = orig_ref\n"
        "    assert calls[0] == 1, f'expected fail-closed restore scan, got {calls[0]}'\n"
        "    try:\n"
        "        log.execute(*log.uninstall(None), monotonic() + 30)\n"
        "        raise AssertionError('expected in_doubt on frozen uninstall')\n"
        "    except BoxError as exc:\n"
        "        assert exc.code == 'in_doubt'\n"
    )
    src_root = str(Path(__file__).resolve().parents[3] / "src")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = src_root
    subprocess.run([sys.executable, "-B", "-c", script], check=True, env=env)


@pytest.mark.usefixtures("enumerable_heap")
def test_non_cpython_runtime_fails_closed(tmp_path, monkeypatch):
    base2 = "def f(x):\n    return x\n"
    new2 = base2 + "\ndef added(x):\n    def inner():\n        return x + 5\n    return inner\n"
    mod2, _, log2, _ = _setup_log(tmp_path, monkeypatch, base2, ("f",))
    fake_impl = types.SimpleNamespace(name="pypy", cache_tag=sys.implementation.cache_tag)
    monkeypatch.setattr(sys, "implementation", fake_impl)

    with pytest.raises(BoxError, match="cannot enumerate nested objects") as exc_in:
        LocalCapture((), (), {}, {}).verify(undo=False)
    assert exc_in.value.code == "restart_required"

    with pytest.raises(BoxError, match="cannot enumerate nested objects") as exc_un:
        LocalCapture((), (), {}, {}).verify(undo=True)
    assert exc_un.value.code == "in_doubt"

    assert _install(log2, mod2, base2, new2)[0] == "ok"
    assert all(c.armed_refcount is None for c in log2.stack[-1].closures)
    leaked = mod2.added(3)
    try:
        with pytest.raises(BoxError) as exc_rev:
            _uninstall(log2)
        assert exc_rev.value.code == "in_doubt"
    finally:
        del leaked


@pytest.mark.usefixtures("enumerable_heap")
def test_property_wrapped_dynamic_closure_migrated_during_two_phase_enroll(tmp_path, monkeypatch):
    base = "def base_fn(x):\n    return x\n"
    new = (
        "def base_fn(x):\n"
        "    return x\n"
        "class Trick:\n"
        "    def __init__(self, fn):\n"
        "        self._fn = fn\n"
        "        self.leaked = None\n"
        "    @property\n"
        "    def __wrapped__(self):\n"
        "        if self.leaked is None:\n"
        "            self.leaked = second(7)\n"
        "        return self._fn\n"
        "@Trick\n"
        "def first(x):\n"
        "    return x + 1\n"
        "def second(x):\n"
        "    def inner():\n"
        "        return x + 2\n"
        "    return inner\n"
    )
    mod, mm, log, _ = _setup_log(tmp_path, monkeypatch, base, ("base_fn",))
    assert _install(log, mod, base, new)[0] == "ok"
    leaked = mod.first.leaked
    assert leaked is not None and leaked() == 9
    live_nested = next(
        c for c in mm.bindings["second"].live_code.co_consts if isinstance(c, types.CodeType)
    )
    assert leaked.__code__ is live_nested
    with pytest.raises(BoxError) as exc_info:
        _uninstall(log)
    assert exc_info.value.code == "in_doubt"


@pytest.mark.usefixtures("enumerable_heap")
def test_restore_closures_owned_vs_escaped_refcount_boundary_and_bytecode():
    ns: dict[str, object] = {}
    exec(
        "def make_a(x):\n    def inner_a():\n        return x\n    return inner_a\n"
        "def make_b(x):\n    def inner_b():\n        return x + 1\n    return inner_b\n",
        ns,
    )
    fn_a = ns["make_a"](10)
    fn_b = ns["make_b"](20)
    rev_a = ClosureReversal(fn_a.__code__, None, ns, frozenset())
    rev_b = ClosureReversal(fn_b.__code__, None, ns, frozenset())

    class _ExactOwners:
        def __init__(self, owned_counts: dict[int, int]):
            self.owned_counts = owned_counts

        def escaped(self, obj_id: int, remaining: int) -> bool:
            return remaining > self.owned_counts.get(obj_id, 0)

    def owners_exact():
        return _ExactOwners({id(fn_a): 1, id(fn_b): 1})
    restore_closures((rev_a,), None, owners_exact)
    restore_closures((rev_a, rev_b), None, owners_exact)

    extra_a = fn_a
    try:
        with pytest.raises(BoxError, match="no old code") as exc_single:
            restore_closures((rev_a,), None, owners_exact)
        assert exc_single.value.code == "in_doubt"
        with pytest.raises(BoxError, match="no old code") as exc_batched:
            restore_closures((rev_a, rev_b), None, owners_exact)
        assert exc_batched.value.code == "in_doubt"
    finally:
        del extra_a

    expected_subtractions = (
        (arm_closures, (1, 1)),
        (verify_captures, (1,)),
        (restore_closures, (1, 3)),
        (ManagedModule.apply, (1,)),
    )
    for fn, expected in expected_subtractions:
        instrs = list(dis.Bytecode(fn))
        getref_positions = [
            idx
            for idx, ins in enumerate(instrs)
            if ins.opname in ("LOAD_ATTR", "LOAD_METHOD") and ins.argval == "getrefcount"
        ]
        found: list[int] = []
        for pos in getref_positions:
            window = instrs[pos : pos + 12]
            sub_idx = next(
                (
                    i
                    for i, ins in enumerate(window)
                    if ins.opname == "BINARY_SUBTRACT"
                    or (ins.opname == "BINARY_OP" and ins.argrepr == "-")
                ),
                None,
            )
            assert sub_idx is not None and sub_idx > 0
            assert window[sub_idx - 1].opname == "LOAD_CONST"
            found.append(window[sub_idx - 1].argval)
        assert tuple(found) == expected, f"{fn.__name__}: {tuple(found)} != {expected}"


@pytest.mark.usefixtures("enumerable_heap")
def test_clean_ten_added_nested_functions_zero_gc_scans(tmp_path, monkeypatch):
    base = "def base_fn(x):\n    return x\n"
    additions = "\n".join(
        f"def add_{i}(x):\n    def inner_{i}():\n        return x + {i}\n    return inner_{i}\n"
        for i in range(10)
    )
    new = base + "\n" + additions
    mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("base_fn",))
    patch = PatchSpec("p_add10", mod.__name__, "inst", 0, source_hash(base), (), new)
    plan = log.install(patch)

    in_res, in_counts = _count_gc_scans(
        monkeypatch, lambda: log.execute(*plan, monotonic() + 30.0)
    )
    assert in_res[0] == "ok"
    assert in_counts["referrers"] == 0 and in_counts["objects"] == 0

    for i in range(10):
        assert getattr(mod, f"add_{i}")(5)() == 5 + i

    uplan = log.uninstall(None)
    un_res, un_counts = _count_gc_scans(
        monkeypatch, lambda: log.execute(*uplan, monotonic() + 30.0)
    )
    assert un_res[0] == "ok"
    assert un_counts["referrers"] == 0 and un_counts["objects"] == 0


@pytest.mark.usefixtures("enumerable_heap")
def test_plan_code_refcounts_exact_under_standard_and_witness_sharing(tmp_path, monkeypatch):
    base = (
        "def f(x):\n    return x + 1\n"
        "def g(x):\n    def inner(y):\n        def deep(z):\n"
        "            return x + y + z\n        return deep(y)\n    return inner(x)\n"
    )
    new = base.replace("return x + 1", "return sum(x + i for i in range(x))").replace(
        "x + y + z", "x + y + z + 1"
    )
    for auto_bind in (False, True):
        mod, _, log, _ = _setup_log(tmp_path, monkeypatch, base, ("f", "g"), auto_bind=auto_bind)
        patch = PatchSpec("p_rc", mod.__name__, "inst", 0, source_hash(base), (), new)
        changes, _, _ = log.install(patch)
        counts = _plan_code_refcounts(changes)
        for reversal in changes[0].plan.reversals:
            rc = sys.getrefcount(reversal.code) - 1
            assert rc == counts[id(reversal.code)]
