"""Dedicated tests for AST first-line witness counting and dynamic module resolution."""

from __future__ import annotations

import dis
import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from uuid import uuid4

import pytest

from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import ManagedModule, _code_hash, discover_targets
from inferrsi.box.kernel.witness import HIT_HOOK, WitnessWindow, observe
from inferrsi.box.patch import PatchSpec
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

    allowed = {name_a, name_b}

    def resolver(name: str) -> ManagedModule:
        if name not in allowed:
            raise BoxError("restart_required", f"module {name!r} is disallowed")
        mod = sys.modules[name]
        return ManagedModule(tmp_path, mod, discover_targets(tmp_path, mod))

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

    # Disallowed module fails cleanly without isolating.
    denied = _send(endpoint, "source", {"module": "disallowed_mod"})
    assert denied["code"] == "restart_required"
    assert denied["phase"] == "rejected"

    # Resolve module A on demand via source.
    info_a = _send(endpoint, "source", {"module": name_a})
    assert info_a["code"] == "ok"
    assert "alpha" in info_a["details"]["bindings"]

    # Resolve module B on demand directly via install (without prior source call).
    patch_b = PatchSpec(
        "patch-b",
        name_b,
        endpoint.identity.instance_id,
        endpoint.identity.generation,
        source_hash(src_b),
        ("Beta.run",),
        src_b.replace("x * 2", "x * 5"),
    )
    res_b = _send(endpoint, "install", patch_b.payload())
    assert res_b["code"] == "ok"

    checked = _send(endpoint, "check", {"workload": "run", "input": 4})
    assert checked["code"] == "ok"
    assert checked["details"]["output"] == [5, 20]
    assert checked["details"]["witnesses"][f"{name_a}:alpha"] == {"hit": True, "calls": 1}
    assert checked["details"]["witnesses"][f"{name_b}:Beta.run"] == {"hit": True, "calls": 1}

    # Stale generation patch rejected cleanly.
    stale = replace(patch_b, patch_id="stale", generation=0)
    assert _send(endpoint, "install", stale.payload())["code"] == "base_mismatch"
