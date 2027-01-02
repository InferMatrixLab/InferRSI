"""Dedicated tests for AST first-line witness counting and dynamic module resolution."""

from __future__ import annotations

import dis
import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from types import ModuleType
from uuid import uuid4

import pytest

from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import ManagedModule, _code_hash, discover_targets
from inferrsi.box.kernel.witness import (
    HIT_HOOK,
    WitnessWindow,
    capture_scope,
    observe,
    record_hit,
    request_witness_scope,
)
from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
from inferrsi.box.protocol import BoxError, Command, Identity, decode, source_hash


class _DummyState:
    reset_items = ("requests",)

    def __init__(self) -> None:
        self.count = 0

    def snapshot(self) -> int:
        return self.count

    def reset(self) -> tuple[str, ...]:
        self.count = 0
        return self.reset_items

    def restore(self, snapshot: object) -> None:
        assert isinstance(snapshot, int)
        self.count = snapshot


def _load_temp_module(root: Path, name: str, source: str) -> ModuleType:
    path = root / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _hit_hook_count(code) -> int:
    return sum(
        1
        for instr in dis.get_instructions(code)
        if instr.opname in {"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"}
        and instr.argval == HIT_HOOK
    )


def _send(endpoint: Endpoint, operation: str, payload: dict, *, deadline: float = 1e18) -> dict:
    command = Command(operation, uuid4().hex, uuid4().hex, deadline, endpoint.identity, payload)
    return decode(endpoint.handle(command.wire()))


def test_ast_witness_preserves_docstrings_and_canonical_code_hash(tmp_path, monkeypatch):
    source = '''\
def with_doc(x):
    """Keep this docstring intact."""
    return x + 1


def only_doc():
    """Docstring-only function."""


def plain(x):
    return x * 2


class Helper:
    @staticmethod
    def scale(x):
        """Static helper."""
        return x * 3

    @classmethod
    def label(cls, x):
        return f"{cls.__name__}:{x}"
'''
    mod_name = f"ast_witness_doc_{uuid4().hex[:8]}"
    module = _load_temp_module(tmp_path, mod_name, source)
    monkeypatch.setitem(sys.modules, mod_name, module)

    expected_hashes = {
        "with_doc": _code_hash(module.with_doc.__code__),
        "only_doc": _code_hash(module.only_doc.__code__),
        "plain": _code_hash(module.plain.__code__),
        "Helper.scale": _code_hash(module.Helper.scale.__code__),
        "Helper.label": _code_hash(module.Helper.label.__func__.__code__),
    }

    targets = discover_targets(tmp_path, module)
    assert set(targets) == set(expected_hashes)
    managed = ManagedModule(tmp_path, module, targets)

    assert module.with_doc.__doc__ == "Keep this docstring intact."
    assert module.only_doc.__doc__ == "Docstring-only function."
    assert module.Helper.scale.__doc__ == "Static helper."
    assert HIT_HOOK not in vars(module)

    for name, expected_hash in expected_hashes.items():
        binding = managed.bindings[name]
        assert binding.describe()["code_hash"] == expected_hash
        assert binding.function.__code__ is binding.live_code
        assert binding.live_code != binding.canonical_code
        assert _hit_hook_count(binding.live_code) == 1
        assert _hit_hook_count(binding.canonical_code) == 0

    def workload(_):
        assert sys.getprofile() is None
        return (
            module.with_doc(4),
            module.only_doc(),
            module.plain(5),
            module.Helper.scale(2),
            module.Helper.label(9),
        )

    observed = observe(
        workload,
        None,
        {f"{mod_name}:{name}": binding for name, binding in managed.bindings.items()},
    )
    assert observed["output"] == (5, None, 10, 6, "Helper:9")
    for name in expected_hashes:
        assert observed["witnesses"][f"{mod_name}:{name}"] == {"hit": True, "calls": 1}


def test_ast_witness_multithreaded_accuracy_without_setprofile(tmp_path, monkeypatch):
    source = "def compute(x):\n    return x + 7\n"
    mod_name = f"ast_witness_mt_{uuid4().hex[:8]}"
    module = _load_temp_module(tmp_path, mod_name, source)
    monkeypatch.setitem(sys.modules, mod_name, module)
    managed = ManagedModule(tmp_path, module, {"compute": ()})
    key = f"{mod_name}:compute"

    def run_threads(_):
        def worker_task(n):
            assert sys.getprofile() is None
            total = 0
            for i in range(n):
                total += module.compute(i)
            return total

        with ThreadPoolExecutor(max_workers=8) as pool:
            return sum(pool.map(worker_task, [50] * 8))

    window = WitnessWindow([key])
    result = run_threads(None)
    _, witnesses = window.finish()
    assert result > 0
    assert witnesses[key] == {"hit": True, "calls": 400}

    observed = observe(run_threads, None, {key: managed.bindings["compute"]})
    assert observed["witnesses"][key] == {"hit": True, "calls": 400}


def test_request_witness_scope_isolates_concurrent_worker_threads(tmp_path, monkeypatch):
    name = f"request_witness_{uuid4().hex[:8]}"
    monkeypatch.setitem(sys.modules, name, None)
    source = "def first():\n    pass\n\ndef second():\n    pass\n"
    module = _load_temp_module(tmp_path, name, source)
    ManagedModule(tmp_path, module, {"first": (), "second": ()})
    barrier = Barrier(2, timeout=5)

    def run_request(function):
        with request_witness_scope() as hits:
            barrier.wait()
            function()
            barrier.wait()
        return hits

    first, second = f"{name}:first", f"{name}:second"
    window = WitnessWindow([first, second])
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run_request, (module.first, module.second))) == [
            {first: 1}, {second: 1},
        ]
    assert window.finish()[1] == {key: {"calls": 1, "hit": True} for key in (first, second)}


def test_request_witness_scope_propagation_and_restoration():
    with request_witness_scope() as parent, ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(record_hit, "unscoped-child").result()
        pool.submit(copy_context().run, record_hit, "copied-child").result()
        with pytest.raises(RuntimeError, match="abort"), request_witness_scope() as nested:
            record_hit("nested")
            raise RuntimeError("abort")
        with capture_scope():
            record_hit("capture")
        record_hit("parent")
    record_hit("after-exit")
    assert parent == {"copied-child": 1, "parent": 1}
    assert nested == {"nested": 1}


def test_copied_context_stops_counting_when_request_exits():
    window = WitnessWindow(["target"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        with request_witness_scope() as hits:
            child = copy_context()
            pool.submit(child.run, record_hit, "target").result()
        pool.submit(child.run, record_hit, "target").result()
    assert hits == {"target": 1}
    assert window.finish()[1]["target"] == {"hit": True, "calls": 2}


def test_ast_witness_rejects_live_code_tampering_and_hook_spoofing(tmp_path, monkeypatch):
    source = "def target(x):\n    return x + 1\n"
    mod_name = f"ast_witness_sec_{uuid4().hex[:8]}"
    module = _load_temp_module(tmp_path, mod_name, source)
    monkeypatch.setitem(sys.modules, mod_name, module)
    managed = ManagedModule(tmp_path, module, {"target": ()})

    spoofed = f'def target(x):\n    {HIT_HOOK}("{mod_name}:target")\n    return x + 2\n'
    patch = PatchSpec(
        "spoof",
        mod_name,
        "inst",
        0,
        source_hash(source),
        ("target",),
        spoofed,
    )
    with pytest.raises(BoxError) as exc_info:
        managed.prepare(patch)
    assert exc_info.value.code == "restart_required"

    # Replacing live_code back with uninstrumented canonical_code must fail verification.
    binding = managed.bindings["target"]
    binding.function.__code__ = binding.canonical_code
    with pytest.raises(BoxError) as exc_info:
        managed.verify()
    assert exc_info.value.code == "binding_mismatch"
    binding.function.__code__ = binding.live_code
    managed.verify()

    # Shadowing __inferrsi_box_hit__ inside module globals must fail verification.
    setattr(module, HIT_HOOK, lambda _key: None)
    with pytest.raises(BoxError) as exc_info:
        managed.verify()
    assert exc_info.value.code == "binding_mismatch"
    delattr(module, HIT_HOOK)
    managed.verify()


def test_ast_witness_repeated_install_uninstall_cycles_no_double_instrumentation(
    tmp_path, monkeypatch
):
    base_source = 'def score(x):\n    """Score input."""\n    return x + 1\n'
    mod_name = f"ast_witness_cycles_{uuid4().hex[:8]}"
    module = _load_temp_module(tmp_path, mod_name, base_source)
    monkeypatch.setitem(sys.modules, mod_name, module)
    managed = ManagedModule(tmp_path, module, {"score": ()})
    identity = Identity(uuid4().hex, "lease-1", "cpu-0", 0, uuid4().hex)
    endpoint = Endpoint(
        identity,
        {mod_name: managed},
        {"eval": lambda x: module.score(x)},
        _DummyState(),
    )

    initial_src = _send(endpoint, "source", {"module": mod_name})["details"]
    base_code_hash = initial_src["bindings"]["score"]["code_hash"]
    base_hash = initial_src["source_hash"]

    for round_idx in range(1, 13):
        updated_source = base_source.replace("x + 1", f"x + {round_idx + 1}")
        patch = PatchSpec(
            f"round-{round_idx}",
            mod_name,
            endpoint.identity.instance_id,
            endpoint.identity.generation,
            base_hash,
            ("score",),
            updated_source,
        )
        installed = _send(endpoint, "install", patch.payload())
        assert installed["code"] == "ok"
        assert _hit_hook_count(managed.bindings["score"].live_code) == 1
        assert _hit_hook_count(managed.bindings["score"].canonical_code) == 0

        checked = _send(endpoint, "check", {"workload": "eval", "input": 10})
        assert checked["code"] == "ok"
        assert checked["details"]["output"] == 10 + round_idx + 1
        assert checked["details"]["witnesses"][f"{mod_name}:score"] == {"hit": True, "calls": 1}

        removed = _send(endpoint, "uninstall", {"patch_id": None})
        assert removed["code"] == "ok"
        assert _hit_hook_count(managed.bindings["score"].live_code) == 1
        after = _send(endpoint, "source", {"module": mod_name})["details"]
        assert after["source_hash"] == base_hash
        assert after["bindings"]["score"]["code_hash"] == base_code_hash
        restored_check = _send(endpoint, "check", {"workload": "eval", "input": 10})
        assert restored_check["details"]["output"] == 11
        assert restored_check["details"]["witnesses"][f"{mod_name}:score"] == {
            "hit": True,
            "calls": 1,
        }


def test_dynamic_module_resolver_on_demand_and_cpu_compatibility(tmp_path, monkeypatch):
    src_a = "def alpha(x):\n    return x + 1\n"
    src_b = "class Beta:\n    def run(self, x):\n        return x * 2\n"
    name_a = f"dyn_mod_a_{uuid4().hex[:8]}"
    name_b = f"dyn_mod_b_{uuid4().hex[:8]}"
    mod_a = _load_temp_module(tmp_path, name_a, src_a)
    mod_b = _load_temp_module(tmp_path, name_b, src_b)
    monkeypatch.setitem(sys.modules, name_a, mod_a)
    monkeypatch.setitem(sys.modules, name_b, mod_b)

    orig_alpha_code = mod_a.alpha.__code__
    orig_beta_code = mod_b.Beta.run.__code__
    allowed = {name_a, name_b}

    def resolver(name: str) -> ManagedModule:
        if name not in allowed:
            raise BoxError("restart_required", f"module {name!r} is disallowed")
        mod = sys.modules[name]
        return ManagedModule.inspect(tmp_path, mod, discover_targets(tmp_path, mod))

    identity = Identity(uuid4().hex, "lease-dyn", "cpu-0", 0, uuid4().hex)

    # Without module_resolver, empty modules must still fail closed (backward compatible).
    with pytest.raises(BoxError) as exc_info:
        Endpoint(identity, {}, {"run": lambda x: x}, _DummyState())
    assert exc_info.value.code == "restart_required"

    beta = mod_b.Beta()
    endpoint = Endpoint(
        identity,
        {},
        {"run": lambda x: [mod_a.alpha(x), beta.run(x)]},
        _DummyState(),
        module_resolver=resolver,
    )

    # Disallowed/unknown module fails cleanly without mutating registration cache.
    denied = _send(endpoint, "source", {"module": "disallowed_mod"})
    assert denied["code"] == "restart_required"
    assert denied["phase"] == "rejected"
    assert endpoint.log.modules == {}

    # First and repeated source() on unregistered module A must be strictly read-only:
    # no registration cache entry and no __code__ mutation, with stable binding_id/code_hash.
    info_a1 = _send(endpoint, "source", {"module": name_a})
    assert info_a1["code"] == "ok"
    assert info_a1["details"]["registered"] is False
    assert "alpha" in info_a1["details"]["bindings"]
    assert name_a not in endpoint.log.modules
    assert mod_a.alpha.__code__ is orig_alpha_code

    info_a2 = _send(endpoint, "source", {"module": name_a})
    assert info_a2["code"] == "ok"
    assert info_a2["details"]["bindings"] == info_a1["details"]["bindings"]
    assert name_a not in endpoint.log.modules
    assert mod_a.alpha.__code__ is orig_alpha_code

    # Rejected preflight (stale base_hash, forbidden AST, unknown module) has zero side effects.
    stale_a = PatchSpec(
        "stale-a",
        name_a,
        endpoint.identity.instance_id,
        endpoint.identity.generation,
        "0" * 64,
        ("alpha",),
        src_a.replace("x + 1", "x + 2"),
    )
    assert _send(endpoint, "install", stale_a.payload())["code"] == "base_mismatch"
    assert name_a not in endpoint.log.modules
    assert mod_a.alpha.__code__ is orig_alpha_code

    bad_ast_a = PatchSpec(
        "bad-ast-a",
        name_a,
        endpoint.identity.instance_id,
        endpoint.identity.generation,
        source_hash(src_a),
        ("alpha",),
        src_a.replace("return x + 1", "import os\n    return x + 1"),
    )
    assert _send(endpoint, "install", bad_ast_a.payload())["code"] == "restart_required"
    assert name_a not in endpoint.log.modules
    assert mod_a.alpha.__code__ is orig_alpha_code

    # preflight_mutation on valid patch for unregistered module B also must not mutate __code__
    # or register module B before execution.
    patch_b = PatchSpec(
        "patch-b",
        name_b,
        endpoint.identity.instance_id,
        endpoint.identity.generation,
        source_hash(src_b),
        ("Beta.run",),
        src_b.replace("x * 2", "x * 5"),
    )
    preflight_cmd = Command.parse(
        Command(
            "install", uuid4().hex, uuid4().hex, 1e18, endpoint.identity, patch_b.payload()
        ).wire()
    )
    endpoint.preflight_mutation(preflight_cmd)
    assert name_b not in endpoint.log.modules
    assert mod_b.Beta.run.__code__ is orig_beta_code

    # Accepted install registers & instruments module B only; module A stays untouched.
    res_b = _send(endpoint, "install", patch_b.payload())
    assert res_b["code"] == "ok"
    assert set(endpoint.log.modules) == {name_b}
    assert mod_b.Beta.run.__code__ is not orig_beta_code
    assert name_a not in endpoint.log.modules
    assert mod_a.alpha.__code__ is orig_alpha_code

    checked = _send(endpoint, "check", {"workload": "run", "input": 4})
    assert checked["code"] == "ok"
    assert checked["details"]["output"] == [5, 20]
    assert f"{name_a}:alpha" not in checked["details"]["witnesses"]
    assert checked["details"]["witnesses"][f"{name_b}:Beta.run"] == {"hit": True, "calls": 1}

    # Known module B: source and rejected/stale install keep exact live __code__ object.
    live_beta_code = mod_b.Beta.run.__code__
    src_b_known = _send(endpoint, "source", {"module": name_b})
    assert src_b_known["code"] == "ok"
    assert src_b_known["details"]["registered"] is True
    assert mod_b.Beta.run.__code__ is live_beta_code

    stale_b = replace(patch_b, patch_id="stale-b", generation=0)
    assert _send(endpoint, "install", stale_b.payload())["code"] == "base_mismatch"
    assert mod_b.Beta.run.__code__ is live_beta_code

    # Installing module A now registers it with the exact binding_id reported by earlier source().
    patch_a = PatchSpec(
        "patch-a",
        name_a,
        endpoint.identity.instance_id,
        endpoint.identity.generation,
        source_hash(src_a),
        ("alpha",),
        src_a.replace("x + 1", "x + 9"),
    )
    res_a = _send(endpoint, "install", patch_a.payload())
    assert res_a["code"] == "ok"
    assert res_a["details"]["bindings"][name_a]["alpha"]["binding_id"] == (
        info_a1["details"]["bindings"]["alpha"]["binding_id"]
    )
    assert mod_a.alpha.__code__ is not orig_alpha_code
    checked_both = _send(endpoint, "check", {"workload": "run", "input": 4})
    assert checked_both["details"]["output"] == [13, 20]
    assert checked_both["details"]["witnesses"][f"{name_a}:alpha"] == {"hit": True, "calls": 1}
    assert checked_both["details"]["witnesses"][f"{name_b}:Beta.run"] == {"hit": True, "calls": 1}


def test_first_time_activation_failure_isolates_without_reactivating_unregistered_module(
    tmp_path, monkeypatch
):
    """First-time activation failure must not re-activate during undo and must isolate endpoint."""
    src = "def first(x):\n    return x + 1\n\ndef second(x):\n    return x * 2\n"
    mod_name = f"dyn_fail_once_{uuid4().hex[:8]}"
    module = _load_temp_module(tmp_path, mod_name, src)
    monkeypatch.setitem(sys.modules, mod_name, module)
    orig_first = module.first.__code__
    orig_second = module.second.__code__

    created: list[ManagedModule] = []

    class _FailOncePartialActivateModule(ManagedModule):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.activate_calls = 0

        def activate(self) -> None:
            self.activate_calls += 1
            if self.activate_calls == 1:
                # Simulate writing one binding's live __code__ before failing mid-activation.
                first_binding = self.bindings["first"]
                first_binding.function.__code__ = first_binding.live_code
                raise RuntimeError("injected partial activation failure")
            super().activate()

    def resolver(name: str) -> ManagedModule:
        assert name == mod_name
        mod = sys.modules[name]
        managed = _FailOncePartialActivateModule(
            tmp_path, mod, discover_targets(tmp_path, mod), instrument=False
        )
        created.append(managed)
        return managed

    identity = Identity(uuid4().hex, "lease-fail-act", "cpu-0", 0, uuid4().hex)
    endpoint = Endpoint(
        identity,
        {},
        {"run": lambda x: [module.first(x), module.second(x)]},
        _DummyState(),
        module_resolver=resolver,
    )

    patch = PatchSpec(
        "fail-first-reg",
        mod_name,
        identity.instance_id,
        identity.generation,
        source_hash(src),
        ("first",),
        src.replace("x + 1", "x + 99"),
    )
    reply = _send(endpoint, "install", patch.payload())

    # Worker/Endpoint itself must return in_doubt and isolate without re-activating.
    assert reply["code"] == "in_doubt"
    assert reply["phase"] == "in_doubt"
    assert endpoint._isolated is True
    assert mod_name not in endpoint.log.modules
    assert len(created) == 1
    assert created[0].activate_calls == 1
    assert created[0].instrumented is False
    # Partial code write on `first` must be restored to canonical uninstrumented code.
    assert module.first.__code__ is orig_first
    assert module.second.__code__ is orig_second

    # Subsequent commands on the isolated endpoint must be rejected with in_doubt.
    follow_up = _send(endpoint, "source", {"module": mod_name})
    assert follow_up["code"] == "in_doubt"
    assert follow_up["phase"] == "in_doubt"

    # Contrast: normal rollback on an already-registered module preserves rolled_back semantics.
    ok_name = f"dyn_normal_rb_{uuid4().hex[:8]}"
    ok_mod = _load_temp_module(tmp_path, ok_name, src)
    monkeypatch.setitem(sys.modules, ok_name, ok_mod)

    class _RollbackState(_DummyState):
        fail_reset = False

        def reset(self) -> tuple[str, ...]:
            if self.fail_reset:
                self.fail_reset = False
                raise RuntimeError("injected reset failure")
            return super().reset()

    rb_state = _RollbackState()
    rb_managed = ManagedModule(tmp_path, ok_mod, discover_targets(tmp_path, ok_mod))
    rb_identity = Identity(uuid4().hex, "lease-rb", "cpu-0", 0, uuid4().hex)
    rb_endpoint = Endpoint(
        rb_identity,
        {ok_name: rb_managed},
        {"run": lambda x: ok_mod.first(x)},
        rb_state,
    )
    rb_state.fail_reset = True
    rb_patch = PatchSpec(
        "rb-patch",
        ok_name,
        rb_identity.instance_id,
        rb_identity.generation,
        source_hash(src),
        ("first",),
        src.replace("x + 1", "x + 50"),
    )
    rb_reply = _send(rb_endpoint, "install", rb_patch.payload())
    assert rb_reply["code"] == "rolled_back"
    assert rb_reply["phase"] == "rolled_back"
    assert rb_endpoint._isolated is False
    assert ok_name in rb_endpoint.log.modules
    assert rb_reply["details"]["source_hashes"][ok_name] == source_hash(src)
    assert "first" in rb_reply["details"]["bindings"][ok_name]
    assert _send(rb_endpoint, "check", {"workload": "run", "input": 3})["details"]["output"] == 4



def test_runtime_module_and_targets_are_reversible_together(tmp_path, monkeypatch):
    source = "def left(value):\n    return value\n\ndef right(value):\n    return value\n"
    modules = {}
    baselines = {}
    for name in ("auto_left", "auto_right"):
        monkeypatch.setitem(sys.modules, name, None)
        module = _load_temp_module(tmp_path, name, source)
        modules[name] = module
        baselines[name] = (module.left.__code__, module.right.__code__)

    def inspect(name):
        module = modules[name]
        return ManagedModule.inspect(tmp_path, module, discover_targets(tmp_path, module))

    identity = Identity("instance", "lease", "fixture", 0, "activation")
    endpoint = Endpoint(
        identity, {}, {}, _DummyState(), module_resolver=inspect, auto_bind_modules=True,
    )
    patches = tuple(
        PatchSpec(
            "dynamic", name, identity.instance_id, identity.generation, source_hash(source), (),
            source.replace("return value", f"return value + {index}"),
        ) for index, name in enumerate(modules, 1)
    )
    installed = _send(endpoint, "install", CompoundPatchSpec("dynamic", patches).payload())
    assert installed["code"] == "ok", installed
    assert installed["details"]["first_bindings"] == sorted(modules)
    assert installed["details"]["runtime_targets"] == {
        name: ["left", "right"] for name in modules
    }
    assert [module.left(0) + module.right(0) for module in modules.values()] == [2, 4]
    assert all(_hit_hook_count(module.left.__code__) == 1 for module in modules.values())

    uninstalled = _send(endpoint, "uninstall", {"patch_id": "dynamic"})
    assert uninstalled["code"] == "ok", uninstalled
    assert not uninstalled["details"]["source_hashes"]
    assert not endpoint.log.modules
    for name, module in modules.items():
        assert module.left.__code__ is baselines[name][0]
        assert module.right.__code__ is baselines[name][1]
        assert module.left(1) == module.right(1) == 1


def test_runtime_binding_widens_only_for_changed_functions(tmp_path, monkeypatch):
    name = "runtime_scope_fixture"
    source = (
        "def first(value):\n    return value + 1\n\n"
        "def second(value):\n    def add():\n        return value + 2\n    return add\n\n"
        "def control(entered, resume):\n    entered.set()\n    resume.wait(10)\n"
    )
    monkeypatch.setitem(sys.modules, name, None)
    module = _load_temp_module(tmp_path, name, source)
    original_control = module.control.__code__
    original_second = module.second.__code__
    endpoint = Endpoint(
        Identity("instance", "lease", "fixture", 0, "activation"), {}, {}, _DummyState(),
        module_resolver=lambda _: ManagedModule.inspect(
            tmp_path, module, discover_targets(tmp_path, module),
        ),
        auto_bind_modules=True,
    )

    def install(patch_id, before, after):
        identity = endpoint.identity
        patch = PatchSpec(
            patch_id, name, identity.instance_id, identity.generation, source_hash(before), (),
            after,
        )
        response = _send(endpoint, "install", patch.payload())
        assert response["code"] == "ok", response
        return response["details"]

    first = source.replace("value + 1", "value + 10")
    second = first.replace("value + 2", "value + 20")
    entered, resume = Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(module.control, entered, resume)
        try:
            assert entered.wait(timeout=3)
            details = install("first", source, first)
            assert details["bindings"][name].keys() == {"first"}
            assert module.first(0) == 10
            assert module.control.__code__ is original_control
            assert module.second.__code__ is original_second

            details = install("second", first, second)
            assert details["runtime_targets"] == {name: ["second"]}
            assert details["bindings"][name].keys() == {"first", "second"}
            assert module.second(0)() == 20
            assert _hit_hook_count(module.second.__code__) == 1
            code = module.second(0).__code__
            managed = endpoint.log.modules[name]
            managed.deactivate()
            assert _hit_hook_count(module.second.__code__) == 0
            assert module.second(0).__code__ is code
            managed.activate()

            undo = _send(endpoint, "uninstall", {"patch_id": "second"})
            assert undo["code"] == "ok", undo
            assert undo["details"]["patch_stack"] == ["first"]
            assert undo["details"]["bindings"][name].keys() == {"first"}
            assert module.first(0) == 10
            assert module.second.__code__ is original_second
            assert module.control.__code__ is original_control
        finally:
            resume.set()
            active.result(timeout=3)


def test_first_auto_bind_install_with_reachable_builtins_succeeds(tmp_path, monkeypatch):
    import builtins
    import importlib

    name = "auto_bind_reachable_builtins_fixture"
    source = (
        "class _Holder:\n"
        "    def __init__(self, ns):\n"
        "        self.ns = ns\n\n"
        "HOLDER = _Holder(globals())\n\n"
        "def compute(value):\n"
        "    return value + 1\n"
    )
    (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    module = importlib.import_module(name)
    try:
        assert type(module.__dict__["__builtins__"]) is dict

        def resolve(mod_name):
            assert mod_name == name
            return ManagedModule.inspect(tmp_path, module, discover_targets(tmp_path, module))

        identity = Identity("inst-fresh-builtins", "lease", "worker-0", 0, "act-0")
        endpoint = Endpoint(
            identity, {}, {}, _DummyState(), module_resolver=resolve, auto_bind_modules=True
        )

        monkeypatch.delattr(builtins, HIT_HOOK, raising=False)
        assert not hasattr(builtins, HIT_HOOK)

        patch = PatchSpec(
            "p-fresh",
            name,
            identity.instance_id,
            identity.generation,
            source_hash(source),
            (),
            source.replace("return value + 1", "return value + 10"),
        )
        installed = _send(endpoint, "install", patch.payload())
        assert installed["code"] == "ok", installed
        assert module.compute(1) == 11

        undone = _send(endpoint, "uninstall", {"patch_id": "p-fresh"})
        assert undone["code"] == "ok", undone
        assert not endpoint.log.modules
        assert module.compute(1) == 2
    finally:
        sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_deleted_builtins_hook_still_fails_when_module_is_instrumented(tmp_path, monkeypatch):
    import builtins

    name = "auto_bind_deleted_hook_fixture"
    source = "def compute(value):\n    return value + 1\n"
    monkeypatch.setitem(sys.modules, name, None)
    module = _load_temp_module(tmp_path, name, source)

    def resolve(mod_name):
        assert mod_name == name
        return ManagedModule.inspect(tmp_path, module, discover_targets(tmp_path, module))

    identity = Identity("inst-del-hook", "lease", "worker-0", 0, "act-0")
    endpoint = Endpoint(
        identity, {}, {}, _DummyState(), module_resolver=resolve, auto_bind_modules=True
    )
    first_source = source.replace("return value + 1", "return value + 2")
    p1 = PatchSpec(
        "p1", name, identity.instance_id, identity.generation, source_hash(source), (), first_source
    )
    assert _send(endpoint, "install", p1.payload())["code"] == "ok"

    monkeypatch.delattr(builtins, HIT_HOOK, raising=False)
    second_source = first_source.replace("return value + 2", "return value + 3")
    p2 = PatchSpec(
        "p2",
        name,
        endpoint.identity.instance_id,
        endpoint.identity.generation,
        source_hash(first_source),
        (),
        second_source,
    )
    rejected = _send(endpoint, "install", p2.payload())
    assert rejected["code"] == "binding_mismatch", rejected


@pytest.mark.parametrize("exposes_builtins", [False, True])
def test_replaced_builtins_hook_rejected_after_uninstall_to_empty(
    tmp_path, monkeypatch, exposes_builtins
):
    import builtins
    import importlib

    kind = "builtins" if exposes_builtins else "plain"
    name = f"auto_bind_replaced_hook_{kind}_{uuid4().hex[:8]}"
    prefix = (
        "class _Holder:\n"
        "    def __init__(self, ns):\n"
        "        self.ns = ns\n\n"
        "HOLDER = _Holder(globals())\n\n"
        if exposes_builtins
        else ""
    )
    source = f"{prefix}def compute(value):\n    return value + 1\n"
    (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    module = importlib.import_module(name)
    try:
        def resolve(mod_name):
            assert mod_name == name
            return ManagedModule.inspect(tmp_path, module, discover_targets(tmp_path, module))

        identity = Identity(f"inst-repl-{exposes_builtins}", "lease", "worker-0", 0, "act-0")
        endpoint = Endpoint(
            identity, {}, {}, _DummyState(), module_resolver=resolve, auto_bind_modules=True
        )
        p1 = PatchSpec(
            "p1",
            name,
            identity.instance_id,
            identity.generation,
            source_hash(source),
            (),
            source.replace("return value + 1", "return value + 10"),
        )
        assert _send(endpoint, "install", p1.payload())["code"] == "ok"
        assert module.compute(1) == 11
        assert _send(endpoint, "uninstall", {"patch_id": "p1"})["code"] == "ok"
        assert not endpoint.log.modules
        assert module.compute(1) == 2

        def foreign_hook(_key):
            return None

        monkeypatch.setattr(builtins, HIT_HOOK, foreign_hook, raising=False)
        p2 = PatchSpec(
            "p2",
            name,
            endpoint.identity.instance_id,
            endpoint.identity.generation,
            source_hash(source),
            (),
            source.replace("return value + 1", "return value + 20"),
        )
        rejected = _send(endpoint, "install", p2.payload())
        assert rejected["code"] == "binding_mismatch", rejected
        assert getattr(builtins, HIT_HOOK) is foreign_hook
        assert module.compute(1) == 2
        assert not endpoint.log.modules
    finally:
        sys.modules.pop(name, None)
        importlib.invalidate_caches()
