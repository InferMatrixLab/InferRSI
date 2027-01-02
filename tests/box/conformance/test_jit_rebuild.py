"""Native JIT contract tests with real source drafts and fake binaries."""

import importlib.util
import sys
from pathlib import Path
from time import monotonic

import pytest

from inferrsi.box.kernel import jit
from inferrsi.box.kernel.swap import ManagedModule, discover_targets
from inferrsi.box.kernel.transaction import TransactionLog
from inferrsi.box.kernel.witness import WitnessWindow
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, source_hash

SOURCE = """\
from fake_jit import FakeJit

@FakeJit
def kernel(value, delta: int = 1):
    return value + delta
"""
CALLER = """\
from fake_jit import FakeJit, FakeTuner
from jit_base import kernel as imported

@FakeJit
def near(value, function=imported):
    alias = function
    return alias(value)

@FakeTuner
@FakeJit
def kernel(value):
    return near(value)
"""


class State:
    reset_items = ()

    def snapshot(self):
        return ()

    def restore(self, value):
        assert value == ()

    def reset(self):
        return ()


@pytest.fixture
def modules(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "vllm_common"))

    def load(name, source):
        path = tmp_path / f"{name}.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    return (
        load("jit_base", SOURCE),
        load("jit_caller", CALLER),
        load("jit_unrelated", SOURCE),
    )


def _patch(module, new):
    return PatchSpec(
        patch_id="jit-edit",
        module=module.__name__,
        instance_id="cpu",
        generation=0,
        base_hash=source_hash(SOURCE),
        targets=("kernel",),
        source=new,
    )


def test_jit_invalidates_transitive_aliases_and_restores_binary_objects(tmp_path, modules):
    base, caller, unrelated = modules
    assert caller.kernel.run(2) == 3
    assert unrelated.kernel.run(2) == 3
    native = caller.kernel.fn
    old_cache = native.device_caches
    old_globals = native.used_global_vals
    old_tuner = caller.kernel.cache
    original_hooks = native.pre_run_hooks
    original_raw = base.kernel.raw_src
    old_binary = old_cache[0][0]["binary"]
    unrelated_cache = unrelated.kernel.device_caches
    assert jit.discover_callers(base.kernel).kernels == (base.kernel, caller.near, native)

    targets = discover_targets(tmp_path, base)
    managed = ManagedModule(tmp_path, base, targets)
    assert managed.describe()["bindings"]["kernel"]["kind"] == "triton_jit"
    log = TransactionLog({base.__name__: managed}, State())
    old_code = managed.bindings["kernel"].canonical_code
    code, _ = log.execute(
        *log.install(_patch(base, SOURCE.replace("value + delta", "value + delta + 5"))),
        monotonic() + 3,
    )
    assert code == "ok"
    assert native.device_caches is not old_cache and not native.device_caches
    assert native.hash is None
    assert caller.kernel.cache == {}
    assert unrelated.kernel.device_caches is unrelated_cache
    assert "__inferrsi_box_hit__" not in base.kernel._src
    binding = managed.bindings["kernel"]
    prefix = binding.witness_key
    window = WitnessWindow((prefix, *binding.jit_witness_keys()))
    assert caller.kernel.run(2) == 8
    hits = window.finish()[1]
    proof = jit.compilation_proof(binding.jit_scope, prefix, hits)
    assert hits[prefix]["calls"] == proof["triton_launches"] == 1
    assert proof["compiled_cache_entries"] == 1

    code, _ = log.execute(*log.uninstall(None), monotonic() + 3)
    assert code == "ok"
    assert native.device_caches is old_cache
    assert native.used_global_vals is old_globals
    assert caller.kernel.cache is old_tuner
    assert native.pre_run_hooks is original_hooks
    assert base.kernel.raw_src is original_raw
    assert native.device_caches[0][0]["binary"] is old_binary
    assert managed.bindings["kernel"].canonical_code is old_code
    assert caller.kernel.run(2) == 3
    assert native.compiles == 2


@pytest.mark.parametrize(
    "changed",
    [
        SOURCE.replace("delta: int", "delta: float").replace("value + delta", "value - delta"),
        SOURCE.replace("@FakeJit", "@FakeJit()").replace("value + delta", "value - delta"),
    ],
)
def test_jit_signature_and_decorator_changes_require_restart(tmp_path, modules, changed):
    base, caller, _ = modules
    assert caller.kernel.run(4) == 5
    compiled = caller.kernel.fn.device_caches
    managed = ManagedModule(tmp_path, base, discover_targets(tmp_path, base))
    with pytest.raises(BoxError) as rejected:
        managed.prepare(_patch(base, changed))
    assert rejected.value.code == "restart_required"
    assert caller.kernel.fn.device_caches is compiled
    assert caller.kernel.run(4) == 5
    assert caller.kernel.fn.compiles == 1


def test_auto_bind_native_jit_toggle_witness_and_rollback(tmp_path, modules):
    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.protocol import Command, Identity, decode

    base, caller, _ = modules
    user_hook_calls = []

    def user_hook(*args):
        user_hook_calls.append(args)

    base.kernel.pre_run_hooks.append(user_hook)
    caller.near.pre_run_hooks.append(user_hook)
    native = caller.kernel.fn
    native.pre_run_hooks.append(user_hook)
    assert caller.kernel.run(2) == 3
    old_cache = native.device_caches
    old_binary = old_cache[0][0]["binary"]
    original_hooks = native.pre_run_hooks

    def resolve(name):
        mod = {base.__name__: base, caller.__name__: caller}[name]
        return ManagedModule.inspect(tmp_path, mod, discover_targets(tmp_path, mod))

    identity = Identity("inst-auto-jit", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, State(), module_resolver=resolve, auto_bind_modules=True
    )

    def send(op, payload):
        cmd = Command(op, f"op-{op}-{endpoint.identity.generation}", f"tx-{op}", monotonic() + 5,
                      endpoint.identity, payload)
        return decode(endpoint.handle(cmd.wire()))

    patch = PatchSpec(
        patch_id="auto-jit",
        module=base.__name__,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=source_hash(SOURCE),
        targets=(),
        source=SOURCE.replace("value + delta", "value + delta + 5"),
    )
    installed = send("install", patch.payload())
    assert installed["code"] == "ok", installed
    assert installed["details"]["first_bindings"] == [base.__name__]
    assert installed["details"]["runtime_targets"] == {base.__name__: ["kernel"]}
    assert installed["details"]["bindings"][base.__name__]["kernel"]["kind"] == "triton_jit"

    managed = endpoint.log.modules[base.__name__]
    binding = managed.bindings["kernel"]
    prefix = binding.witness_key
    window = WitnessWindow((prefix, *binding.jit_witness_keys()))
    assert caller.kernel.run(2) == 8
    hits = window.finish()[1]
    assert hits[prefix]["calls"] == 1

    managed.deactivate()
    managed.verify(quiescent=True)
    assert base.kernel.pre_run_hooks == [user_hook]
    assert caller.near.pre_run_hooks == [user_hook]
    assert native.pre_run_hooks == [user_hook]
    quiet = WitnessWindow((prefix, *jit.witness_keys(binding.jit_scope, prefix)))
    assert caller.kernel.run(3) == 9
    assert quiet.finish()[1][prefix]["calls"] == 0

    managed.activate()
    managed.verify(quiescent=True)
    rearmed = WitnessWindow((prefix, *binding.jit_witness_keys()))
    assert caller.kernel.run(4) == 10
    assert rearmed.finish()[1][prefix]["calls"] == 1

    undone = send("uninstall", {"patch_id": "auto-jit"})
    assert undone["code"] == "ok", undone
    assert undone["details"]["patch_stack"] == []
    assert not endpoint.log.modules
    assert native.device_caches is old_cache
    assert native.device_caches[0][0]["binary"] is old_binary
    assert native.pre_run_hooks is original_hooks
    assert base.kernel.pre_run_hooks == [user_hook]
    assert caller.kernel.run(2) == 3
    assert len(user_hook_calls) >= 5


def test_auto_bind_native_jit_stacked_cross_module_and_tamper_fail_closed(tmp_path, modules):
    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.protocol import Command, Identity, decode

    base, caller, _ = modules
    assert caller.kernel.run(2) == 3

    def resolve(name):
        mod = {base.__name__: base, caller.__name__: caller}[name]
        return ManagedModule.inspect(tmp_path, mod, discover_targets(tmp_path, mod))

    identity = Identity("inst-stack-jit", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, State(), module_resolver=resolve, auto_bind_modules=True
    )

    def send(op, payload):
        cmd = Command(op, f"op-{op}-{endpoint.identity.generation}", f"tx-{op}", monotonic() + 5,
                      endpoint.identity, payload)
        return decode(endpoint.handle(cmd.wire()))

    p1 = PatchSpec(
        patch_id="p1",
        module=base.__name__,
        instance_id=endpoint.identity.instance_id,
        generation=endpoint.identity.generation,
        base_hash=source_hash(SOURCE),
        targets=(),
        source=SOURCE.replace("value + delta", "value + delta + 4"),
    )
    assert send("install", p1.payload())["code"] == "ok"

    p2 = PatchSpec(
        patch_id="p2",
        module=caller.__name__,
        instance_id=endpoint.identity.instance_id,
        generation=endpoint.identity.generation,
        base_hash=source_hash(CALLER),
        targets=(),
        source=CALLER.replace("return alias(value)", "return alias(value) + 10"),
    )
    assert send("install", p2.payload())["code"] == "ok"
    assert caller.kernel.run(2) == 17

    for mod in endpoint.log.modules.values():
        mod.deactivate()
    for mod in reversed(list(endpoint.log.modules.values())):
        mod.activate()
        mod.verify(quiescent=True)

    assert send("uninstall", {"patch_id": "p2"})["code"] == "ok"
    assert caller.kernel.run(2) == 7

    endpoint.log.modules[base.__name__].deactivate()
    disarmed_undo = send("uninstall", {"patch_id": "p1"})
    assert disarmed_undo["code"] == "in_doubt"

    tampered = endpoint.log.modules[base.__name__]
    tampered.activate()
    base.kernel.pre_run_hooks = []
    with pytest.raises(BoxError) as err:
        tampered.verify(quiescent=True)
    assert err.value.code == "binding_mismatch"


def test_auto_bind_native_jit_external_hook_tamper_fails_uninstall(tmp_path, modules):
    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.protocol import Command, Identity, decode

    base, _, _ = modules

    def resolve(name):
        return ManagedModule.inspect(tmp_path, base, discover_targets(tmp_path, base))

    identity = Identity("inst-tamper-jit", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, State(), module_resolver=resolve, auto_bind_modules=True
    )

    def send(op, payload):
        cmd = Command(op, f"op-{op}-{endpoint.identity.generation}", f"tx-{op}", monotonic() + 5,
                      endpoint.identity, payload)
        return decode(endpoint.handle(cmd.wire()))

    patch = PatchSpec(
        patch_id="p1",
        module=base.__name__,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=source_hash(SOURCE),
        targets=(),
        source=SOURCE.replace("value + delta", "value + delta + 4"),
    )
    assert send("install", patch.payload())["code"] == "ok"
    base.kernel.pre_run_hooks = [*base.kernel.pre_run_hooks, lambda *_: None]
    undone = send("uninstall", {"patch_id": "p1"})
    assert undone["code"] == "in_doubt"


def test_auto_bind_native_jit_addition_and_rollback(tmp_path, modules):
    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.protocol import Command, Identity, decode

    base, _, _ = modules

    def resolve(name):
        return ManagedModule.inspect(tmp_path, base, discover_targets(tmp_path, base))

    identity = Identity("inst-add-jit", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, State(), module_resolver=resolve, auto_bind_modules=True
    )

    def send(op, payload):
        cmd = Command(op, f"op-{op}-{endpoint.identity.generation}", f"tx-{op}", monotonic() + 5,
                      endpoint.identity, payload)
        return decode(endpoint.handle(cmd.wire()))

    added_source = SOURCE + "\n@FakeJit\ndef helper(value):\n    return value * 3\n"
    patch = PatchSpec(
        patch_id="add-jit",
        module=base.__name__,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=source_hash(SOURCE),
        targets=(),
        source=added_source,
    )
    installed = send("install", patch.payload())
    assert installed["code"] == "ok", installed
    assert installed["details"]["runtime_targets"] == {base.__name__: ["helper"]}
    assert base.helper.run(4) == 12

    managed = endpoint.log.modules[base.__name__]
    managed.deactivate()
    managed.verify(quiescent=True)
    assert base.helper.pre_run_hooks == []
    managed.activate()
    managed.verify(quiescent=True)

    undone = send("uninstall", {"patch_id": "add-jit"})
    assert undone["code"] == "ok", undone
    assert not hasattr(base, "helper")
    assert not endpoint.log.modules


@pytest.mark.parametrize("order", [("base", "caller"), ("caller", "base")])
def test_auto_bind_native_jit_compound_disconnect_both_orders(tmp_path, modules, order):
    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.patch import CompoundPatchSpec
    from inferrsi.box.protocol import Command, Identity, decode

    base, caller, _ = modules
    assert caller.kernel.run(2) == 3

    def resolve(name):
        mod = {base.__name__: base, caller.__name__: caller}[name]
        return ManagedModule.inspect(tmp_path, mod, discover_targets(tmp_path, mod))

    identity = Identity("inst-compound-order", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, State(), module_resolver=resolve, auto_bind_modules=True
    )

    def send(op, payload):
        cmd = Command(op, f"op-{op}-{endpoint.identity.generation}", f"tx-{op}", monotonic() + 5,
                      endpoint.identity, payload)
        return decode(endpoint.handle(cmd.wire()))

    specs = {
        "base": PatchSpec(
            patch_id="compound",
            module=base.__name__,
            instance_id=identity.instance_id,
            generation=identity.generation,
            base_hash=source_hash(SOURCE),
            targets=(),
            source=SOURCE.replace("value + delta", "value + delta + 5"),
        ),
        "caller": PatchSpec(
            patch_id="compound",
            module=caller.__name__,
            instance_id=identity.instance_id,
            generation=identity.generation,
            base_hash=source_hash(CALLER),
            targets=(),
            source=CALLER.replace("return alias(value)", "return value + 100"),
        ),
    }
    compound = CompoundPatchSpec("compound", tuple(specs[key] for key in order))
    assert send("install", compound.payload())["code"] == "ok"

    base_binding = endpoint.log.modules[base.__name__].bindings["kernel"]
    near_binding = endpoint.log.modules[caller.__name__].bindings["near"]

    def observe_run():
        keys = (
            base_binding.witness_key,
            *base_binding.jit_witness_keys(),
            near_binding.witness_key,
            *near_binding.jit_witness_keys(),
        )
        window = WitnessWindow(keys)
        assert caller.kernel.run(2) == 102
        hits = window.finish()[1]
        base_proof = jit.compilation_proof(
            base_binding.jit_scope, base_binding.witness_key, hits
        )
        near_proof = jit.compilation_proof(
            near_binding.jit_scope, near_binding.witness_key, hits
        )
        assert hits[base_binding.witness_key]["hit"] is False
        assert base_proof["triton_launches"] == 0
        assert hits[near_binding.witness_key]["hit"] is True
        assert near_proof["triton_launches"] == 1

    observe_run()

    for mod in endpoint.log.modules.values():
        mod.deactivate()
    for mod in reversed(list(endpoint.log.modules.values())):
        mod.activate()
        mod.verify(quiescent=True)

    observe_run()

    undone = send("uninstall", {"patch_id": "compound"})
    assert undone["code"] == "ok", undone
    assert not endpoint.log.modules
    assert caller.kernel.run(2) == 3


@pytest.mark.parametrize("order", [("base", "caller"), ("caller", "base")])
def test_auto_bind_native_jit_stacked_compound_disconnect_both_orders(tmp_path, modules, order):
    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.kernel.witness import WitnessWindow
    from inferrsi.box.patch import CompoundPatchSpec
    from inferrsi.box.protocol import Command, Identity, decode

    base, caller, _ = modules
    assert caller.kernel.run(2) == 3

    def resolve(name):
        mod = {base.__name__: base, caller.__name__: caller}[name]
        return ManagedModule.inspect(tmp_path, mod, discover_targets(tmp_path, mod))

    identity = Identity(f"inst-stacked-{order[0]}", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, State(), module_resolver=resolve, auto_bind_modules=True
    )

    def send(op, payload):
        cmd = Command(op, f"op-{op}-{endpoint.identity.generation}", f"tx-{op}", monotonic() + 5,
                      endpoint.identity, payload)
        return decode(endpoint.handle(cmd.wire()))

    layer1_base_source = SOURCE.replace("value + delta", "value + delta + 4")
    layer1 = PatchSpec(
        patch_id="layer-1",
        module=base.__name__,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=source_hash(SOURCE),
        targets=(),
        source=layer1_base_source,
    )
    assert send("install", layer1.payload())["code"] == "ok"
    assert caller.kernel.run(2) == 7

    specs = {
        "base": PatchSpec(
            patch_id="layer-2-base",
            module=base.__name__,
            instance_id=endpoint.identity.instance_id,
            generation=endpoint.identity.generation,
            base_hash=source_hash(layer1_base_source),
            targets=(),
            source=SOURCE.replace("value + delta", "value + delta + 9"),
        ),
        "caller": PatchSpec(
            patch_id="layer-2-caller",
            module=caller.__name__,
            instance_id=endpoint.identity.instance_id,
            generation=endpoint.identity.generation,
            base_hash=source_hash(CALLER),
            targets=(),
            source=CALLER.replace("return alias(value)", "return value + 100"),
        ),
    }
    layer2 = CompoundPatchSpec("layer-2", tuple(specs[key] for key in order))
    assert send("install", layer2.payload())["code"] == "ok"

    base_binding = endpoint.log.modules[base.__name__].bindings["kernel"]
    near_binding = endpoint.log.modules[caller.__name__].bindings["near"]

    def observe_disconnected(*, expect_near_hit: bool):
        keys = (
            base_binding.witness_key,
            *base_binding.jit_witness_keys(),
            near_binding.witness_key,
            *near_binding.jit_witness_keys(),
        )
        window = WitnessWindow(keys)
        assert caller.kernel.run(2) == 102
        hits = window.finish()[1]
        base_proof = jit.compilation_proof(
            base_binding.jit_scope, base_binding.witness_key, hits
        )
        near_proof = jit.compilation_proof(
            near_binding.jit_scope, near_binding.witness_key, hits
        )
        assert hits[base_binding.witness_key]["hit"] is False
        assert hits[base_binding.witness_key]["calls"] == 0
        assert base_proof["triton_launches"] == 0
        assert hits[near_binding.witness_key]["hit"] is expect_near_hit
        assert near_proof["triton_launches"] == (1 if expect_near_hit else 0)

    observe_disconnected(expect_near_hit=True)

    for mod in endpoint.log.modules.values():
        mod.deactivate()
        mod.verify(quiescent=True)
    observe_disconnected(expect_near_hit=False)

    for mod in reversed(list(endpoint.log.modules.values())):
        mod.activate()
        mod.verify(quiescent=True)
    observe_disconnected(expect_near_hit=True)

    undo_l2 = send("uninstall", {"patch_id": "layer-2"})
    assert undo_l2["code"] == "ok", undo_l2
    keys_l1 = (base_binding.witness_key, *base_binding.jit_witness_keys())
    window_l1 = WitnessWindow(keys_l1)
    assert caller.kernel.run(2) == 7
    hits_l1 = window_l1.finish()[1]
    assert hits_l1[base_binding.witness_key]["hit"] is True
    assert (
        jit.compilation_proof(base_binding.jit_scope, base_binding.witness_key, hits_l1)[
            "triton_launches"
        ]
        == 1
    )

    undo_l1 = send("uninstall", {"patch_id": "layer-1"})
    assert undo_l1["code"] == "ok", undo_l1
    assert not endpoint.log.modules
    assert caller.kernel.run(2) == 3


def test_auto_bind_native_jit_user_hook_tamper_rejected_before_measurement(tmp_path, modules):
    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.protocol import Command, Identity, decode

    base, caller, _ = modules

    def hook_a(*_):
        pass

    def hook_b(*_):
        pass

    def hook_c(*_):
        pass

    caller.near.pre_run_hooks.extend([hook_a, hook_b])
    assert caller.kernel.run(2) == 3

    def resolve(name):
        mod = {base.__name__: base, caller.__name__: caller}[name]
        return ManagedModule.inspect(tmp_path, mod, discover_targets(tmp_path, mod))

    identity = Identity("inst-user-hook", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, State(), module_resolver=resolve, auto_bind_modules=True
    )

    def send(op, payload):
        cmd = Command(op, f"op-{op}-{endpoint.identity.generation}", f"tx-{op}", monotonic() + 5,
                      endpoint.identity, payload)
        return decode(endpoint.handle(cmd.wire()))

    patch = PatchSpec(
        patch_id="p-hook",
        module=base.__name__,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=source_hash(SOURCE),
        targets=(),
        source=SOURCE.replace("value + delta", "value + delta + 4"),
    )
    assert send("install", patch.payload())["code"] == "ok"
    managed = endpoint.log.modules[base.__name__]
    managed.verify(quiescent=True)

    saved = list(caller.near.pre_run_hooks)
    caller.near.pre_run_hooks = [hook_c if item is hook_a else item for item in saved]
    with pytest.raises(BoxError) as swapped:
        managed.verify(quiescent=True)
    assert swapped.value.code == "binding_mismatch"

    caller.near.pre_run_hooks = [
        hook_b,
        hook_a,
        *[item for item in saved if item not in (hook_a, hook_b)],
    ]
    with pytest.raises(BoxError) as reordered:
        managed.verify(quiescent=True)
    assert reordered.value.code == "binding_mismatch"

    caller.near.pre_run_hooks = saved
    managed.deactivate()
    managed.verify(quiescent=True)
    managed.activate()
    managed.verify(quiescent=True)
    assert send("uninstall", {"patch_id": "p-hook"})["code"] == "ok"


def test_jit_reconcile_scope_avoids_hashing_or_comparing_callables_and_tuners(
    tmp_path, monkeypatch
):
    import ast

    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.patch import CompoundPatchSpec
    from inferrsi.box.protocol import Command, Identity, decode

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "vllm_common"))
    from fake_jit import FakeJit, FakeTuner

    events = {"hash": 0, "eq": 0}

    class SideEffectHashJit(FakeJit):
        def __hash__(self):
            events["hash"] += 1
            if self.hash is None:
                self.hash = f"lazy:{self.fn.__name__}"
                self.used_global_vals = {**self.used_global_vals, "hashed": True}
                for node in ast.walk(self.parse()):
                    if isinstance(node, ast.Name):
                        callee = self.fn.__globals__.get(node.id)
                        if isinstance(callee, SideEffectHashTuner):
                            callee = callee.fn
                        if isinstance(callee, SideEffectHashJit) and callee is not self:
                            hash(callee)
            return hash(self.hash)

        def __eq__(self, other):
            events["eq"] += 1
            return self is other

    class SideEffectHashTuner(FakeTuner):
        def __hash__(self):
            events["hash"] += 1
            return hash(self.fn)

        def __eq__(self, other):
            events["eq"] += 1
            return self is other

    helper_source = """\
from lazy_jit_defs import SideEffectHashJit

@SideEffectHashJit
def helper(value):
    return value * 2
"""
    base_source = """\
from lazy_jit_defs import SideEffectHashJit
from lazy_jit_helper import helper

@SideEffectHashJit
def kernel(value, delta: int = 1):
    return helper(value) + delta
"""
    caller_source = """\
from lazy_jit_defs import SideEffectHashJit, SideEffectHashTuner
from lazy_jit_base import kernel as imported

@SideEffectHashJit
def near(value, function=imported):
    alias = function
    return alias(value)

@SideEffectHashTuner
@SideEffectHashJit
def outer(value):
    return near(value)
"""
    defs_mod = type(sys)("lazy_jit_defs")
    defs_mod.SideEffectHashJit = SideEffectHashJit
    defs_mod.SideEffectHashTuner = SideEffectHashTuner
    monkeypatch.setitem(sys.modules, "lazy_jit_defs", defs_mod)

    def load(name, source):
        path = tmp_path / f"{name}.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    helper_mod = load("lazy_jit_helper", helper_source)
    base = load("lazy_jit_base", base_source)
    caller = load("lazy_jit_caller", caller_source)
    assert helper_mod.helper.hash is None
    assert helper_mod.helper.used_global_vals == {}

    def resolve(name):
        mod = {base.__name__: base, caller.__name__: caller}[name]
        return ManagedModule.inspect(tmp_path, mod, discover_targets(tmp_path, mod))

    identity = Identity("inst-lazy-hash-jit", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, State(), module_resolver=resolve, auto_bind_modules=True
    )

    def send(op, payload):
        cmd = Command(
            op,
            f"op-{op}-{endpoint.identity.generation}",
            f"tx-{op}",
            monotonic() + 5,
            endpoint.identity,
            payload,
        )
        return decode(endpoint.handle(cmd.wire()))

    layer1_source = base_source.replace("helper(value) + delta", "helper(value) + delta + 4")
    layer1 = PatchSpec(
        patch_id="lazy-l1",
        module=base.__name__,
        instance_id=identity.instance_id,
        generation=identity.generation,
        base_hash=source_hash(base_source),
        targets=(),
        source=layer1_source,
    )
    res_l1 = send("install", layer1.payload())
    assert res_l1["code"] == "ok", res_l1
    assert events == {"hash": 0, "eq": 0}
    assert helper_mod.helper.hash is None
    assert helper_mod.helper.used_global_vals == {}
    assert caller.outer.run(3) == 11

    layer2 = CompoundPatchSpec(
        "lazy-l2",
        (
            PatchSpec(
                patch_id="lazy-l2-base",
                module=base.__name__,
                instance_id=endpoint.identity.instance_id,
                generation=endpoint.identity.generation,
                base_hash=source_hash(layer1_source),
                targets=(),
                source=base_source.replace("helper(value) + delta", "helper(value) + delta + 9"),
            ),
            PatchSpec(
                patch_id="lazy-l2-caller",
                module=caller.__name__,
                instance_id=endpoint.identity.instance_id,
                generation=endpoint.identity.generation,
                base_hash=source_hash(caller_source),
                targets=(),
                source=caller_source.replace("return alias(value)", "return value + 100"),
            ),
        ),
    )
    res_l2 = send("install", layer2.payload())
    assert res_l2["code"] == "ok", res_l2
    assert events == {"hash": 0, "eq": 0}
    assert helper_mod.helper.hash is None
    assert helper_mod.helper.used_global_vals == {}
    assert caller.outer.run(3) == 103

    undo_l2 = send("uninstall", {"patch_id": "lazy-l2"})
    assert undo_l2["code"] == "ok", undo_l2
    undo_l1 = send("uninstall", {"patch_id": "lazy-l1"})
    assert undo_l1["code"] == "ok", undo_l1
    assert events == {"hash": 0, "eq": 0}
    assert helper_mod.helper.hash is None
    assert helper_mod.helper.used_global_vals == {}
    assert caller.outer.run(3) == 7
