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
