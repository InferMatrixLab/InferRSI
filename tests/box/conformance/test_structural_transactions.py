"""CPU contracts for structural planning, one live namespace, and reversible settlement."""

import builtins
import importlib
import linecache
import os
import subprocess
import sys
import zipfile
from contextlib import closing
from pathlib import Path
from time import monotonic
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.jit import JitSnapshot, record_registrations
from inferrsi.box.kernel.journal import Journal
from inferrsi.box.kernel.swap import CompiledCode, ManagedModule, discover_targets
from inferrsi.box.kernel.syntax import check_unstarted_edit
from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
from inferrsi.box.protocol import BoxError, Command, Identity, decode, source_hash
from tests.box.vllm_common.fake_jit import FakeJit, FakeTuner


class State:
    reset_items = ("requests",)
    fail = False
    requests = 5

    def snapshot(self):
        return self.requests

    def reset(self):
        self.requests = 0
        if self.fail:
            self.fail = False
            raise ValueError("injected reset failure")
        return self.reset_items

    def restore(self, value):
        self.requests = value


class LocalLab:
    reset_items = State.reset_items

    def __init__(self, endpoint):
        self.endpoint = endpoint

    def start(self, deadline):
        return self.endpoint.identity

    def exchange(self, data, deadline, cancellation):
        return self.endpoint.handle(data)

    def cleanup(self, deadline):
        return True


BASE = '''\
G = 2
PENDING = []

def value(x=1):
    """before"""
    return x + G

class Parent:
    def measure(self):
        return 10

class Model(Parent):
    DEFAULT = 3

    def old(self):
        return 4

    def measure(self, scale=DEFAULT):
        return scale + G
'''


@pytest.fixture
def setup(tmp_path, monkeypatch):
    name = "structural_" + uuid4().hex[:8]
    package = tmp_path / name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "model.py").write_text(BASE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name + ".model")
    state = State()
    managed = ManagedModule(tmp_path, module, discover_targets(tmp_path, module))
    endpoint = Endpoint(
        Identity("cpu", "lease", "local", 0, "start"),
        {module.__name__: managed},
        {"value": module.value},
        state,
        create_module_policy=lambda key: package.joinpath(*key.split(".")[1:]).with_suffix(".py"),
    )
    box = Box(LocalLab(endpoint), timeout=4)
    try:
        yield module, state, endpoint, box
    finally:
        box.close()
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]
        for filename in list(linecache.cache):
            if Path(filename).is_relative_to(package):
                linecache.cache.pop(filename)


def patch(box, module, source, *, name="patch", create=False):
    expected = None if create else box.source(module)["details"]["source_hash"]
    return PatchSpec(
        name,
        module,
        box.identity.instance_id,
        box.identity.generation,
        expected,
        (),
        source,
        action="create" if create else "edit",
    )


def command(box, operation, payload):
    return Command(operation, uuid4().hex, uuid4().hex, monotonic() + 4, box.identity, payload)


def test_stacked_globals_and_exact_reverse(setup):
    module, state, endpoint, box = setup
    baseline = box.source(module.__name__)["details"]
    original = module.value
    defaults = original.__defaults__
    code = original.__code__
    namespace = dict(vars(module))
    source_a = BASE + "\ndef helper():\n    return G\n"
    assert box.install(patch(box, module.__name__, source_a, name="A"))["code"] == "ok"
    helper = module.helper
    assert helper.__globals__ is vars(module) and helper() == 2
    source_b = source_a.replace("G = 2", "G = 19")
    assert box.install(patch(box, module.__name__, source_b, name="B"))["code"] == "ok"
    assert helper() == 19 and module.helper is helper
    assert box.uninstall("B")["code"] == "ok"
    assert helper() == 2 and module.helper is helper
    state.fail = True
    state.requests = 9
    assert box.install(patch(box, module.__name__, source_b, name="B"))["code"] == "rolled_back"
    assert state.requests == 9 and module.helper is helper and helper() == 2
    failed = patch(box, module.__name__, source_b + "\nBROKEN = 1 / 0\n", name="B")
    assert box.install(failed)["code"] == "rolled_back"
    assert module.helper is helper and helper() == 2 and "BROKEN" not in vars(module)
    assert box.install(patch(box, module.__name__, source_b, name="B"))["code"] == "ok"
    assert box.uninstall("A")["details"]["removed_patch_ids"] == ["B", "A"]
    assert box.source(module.__name__)["details"]["structure_hash"] == baseline["structure_hash"]
    assert module.value is original and original.__code__ is code
    assert original.__defaults__ is defaults
    assert vars(module).keys() == namespace.keys()
    assert all(vars(module)[key] is item for key, item in namespace.items())
    assert str(module.__file__) not in linecache.cache


def test_signature_docstring_and_super_use_live_class(setup):
    module, _, endpoint, box = setup
    live = module.Model()
    original = module.Model.measure
    original_state = original.__defaults__, original.__kwdefaults__, original.__doc__
    updated = BASE.replace(
        'def value(x=1):\n    """before"""\n    return x + G',
        'def value(x=2, *extra, bias=G, **kw):\n    """after"""\n'
        "    buf = [0]\n    buf[0] = sum(extra)\n"
        "    return (lambda data: data[0])(buf) + x + bias",
    )
    updated = updated.replace(
        "def measure(self, scale=DEFAULT):",
        "def measure(self, scale=DEFAULT, *items, bias=DEFAULT, **more):",
    )
    updated += (
        "\n    def inherited(self, bonus=DEFAULT):\n        return super().measure() + bonus\n"
    )
    updated += "\nclass Helper:\n    X = 8\n    def read(self, y=X):\n        return y\n"
    updated = "from math import sqrt\n" + updated.replace("    return 4\n", "    return 4\n", 1)
    old_class = dict(vars(module.Model))
    candidate = patch(box, module.__name__, updated)
    wire = command(box, "install", candidate.payload())
    endpoint.preflight_mutation(wire)
    assert vars(module.Model) == old_class and "sqrt" not in vars(module)
    assert box.install(candidate)["code"] == "ok"
    assert module.Model.measure is original
    assert original.__kwdefaults__ == {"bias": 3}
    assert module.value.__doc__ == "after" and module.value(2, 3, bias=5) == 10
    assert live.inherited() == 13 and module.Helper().read() == 8 and module.sqrt(9) == 3
    assert box.uninstall()["code"] == "ok"
    assert not hasattr(live, "inherited") and not hasattr(module, "Helper")
    assert all(
        getattr(original, name) is item
        for name, item in zip(
            ("__defaults__", "__kwdefaults__", "__doc__"), original_state, strict=True
        )
    )


@pytest.mark.parametrize(
    "source",
    [
        BASE + "\nPENDING.append('leak')\n",
        BASE + "\nif G:\n    PENDING.append('leak')\n",
        BASE + "\nfrom math import *\n",
        BASE.replace("DEFAULT = 3", "DEFAULT = 5"),
        BASE.replace("def old(self):", "def __init__(self):"),
        BASE.replace("return x + G", "global G\n    G = x\n    return G"),
        BASE.replace("return x + G", "yield x + G"),
    ],
)
def test_preflight_rejects_without_touching_live_state(setup, source):
    module, _, endpoint, box = setup
    candidate = patch(box, module.__name__, source)
    snapshot, modules = dict(vars(module)), dict(sys.modules)
    with pytest.raises(BoxError) as exc:
        endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert exc.value.code == "restart_required"
    assert vars(module).keys() == snapshot.keys()
    assert all(vars(module)[k] is v for k, v in snapshot.items())
    assert (
        all(sys.modules[k] is v for k, v in modules.items())
        and modules.keys() == sys.modules.keys()
    )
    assert module.PENDING == [] and module.value() == 3


def test_remove_method_checks_aliases_and_restores_descriptor(setup, monkeypatch):
    module, _, _, box = setup
    introduced = BASE.replace("    def old(self):\n        return 4\n\n", "")
    old = vars(module.Model)["old"]
    monkeypatch.setattr(module, "escaped", old, raising=False)
    assert box.install(patch(box, module.__name__, introduced))["code"] == "restart_required"
    monkeypatch.delattr(module, "escaped")
    assert box.install(patch(box, module.__name__, introduced))["code"] == "ok"
    assert "old" not in vars(module.Model)
    assert box.uninstall()["code"] == "ok"
    assert vars(module.Model)["old"] is old


def test_compound_module_creation_and_reverse_successful_uninstall(setup):
    module, _, endpoint, box = setup
    root = module.__package__
    leaf, upstream = root + ".leaf", root + ".upstream"
    create_leaf = patch(
        box,
        leaf,
        "from __future__ import annotations\nfrom .upstream import C\n"
        "\nclass Helper:\n    def offset(self) -> int:\n        return C\n"
        "\ndef helper():\n    return Helper().offset()\n",
        create=True,
    )
    create_upstream = patch(box, upstream, "C = 37\n", create=True)
    use = "from .leaf import helper\n" + BASE.replace("return x + G", "return helper() + x")
    edit = patch(box, module.__name__, use)
    compound = CompoundPatchSpec("cross", (edit, create_leaf, create_upstream))
    definition = command(box, "install", compound.payload())
    endpoint.preflight_mutation(definition)
    package = sys.modules[root]
    assert leaf not in sys.modules and upstream not in sys.modules
    assert "leaf" not in vars(package) and "helper" not in vars(module)
    assert box.install(compound)["code"] == "ok"
    assert module.value() == 38
    live_module = sys.modules[leaf]
    helper = live_module.helper
    helper_class = live_module.Helper
    assert helper_class.offset.__annotations__ == {"return": "int"}
    filename = live_module.__file__
    old_linecache = linecache.cache[filename]
    assert not Path(filename).exists()

    removal = command(box, "uninstall", {"patch_id": "cross"})
    plan = endpoint.preflight_mutation(removal)
    checkpoint = endpoint.log.checkpoint(plan[0])
    reply = decode(endpoint.apply_prepared(removal, plan, checkpoint=checkpoint))
    assert reply["code"] == "ok"
    assert module.value() == 3
    assert (
        leaf not in sys.modules and "leaf" not in vars(package) and filename not in linecache.cache
    )
    proof = endpoint.log.reverse(checkpoint)
    assert proof["patch_stack"] == ["cross"] and proof["restored_request_state"] is True
    assert sys.modules[leaf] is live_module and module.helper is helper and module.value() == 38
    assert live_module.Helper is helper_class
    assert linecache.cache[filename] is old_linecache


def test_cycle_refusal_and_commit_failure_do_not_publish_modules(setup):
    module, state, _, box = setup
    root = module.__package__
    a, b = root + ".a", root + ".b"

    def build(target, source):
        return patch(box, target, source, create=True)

    circle = CompoundPatchSpec(
        "circle",
        (
            build(a, "from .b import f\ndef t():\n    return f()\n"),
            build(b, "from .a import t\ndef f():\n    return t()\n"),
        ),
    )
    assert box.install(circle)["code"] == "invalid_request"
    state.fail = True
    create = CompoundPatchSpec("create", (build(a, "def g():\n    return 9\n"),))
    assert box.install(create)["code"] == "rolled_back"
    assert a not in sys.modules and "a" not in vars(sys.modules[root])
    assert box.source(module.__name__)["details"]["patch_stack"] == []


def test_added_python_and_native_witness_and_undo(setup, monkeypatch):
    module, _, _, box = setup
    triton = ModuleType("triton")
    triton.jit = FakeJit
    monkeypatch.setitem(sys.modules, "triton", triton)
    candidate = """\
from triton import jit

class KernelOwner:
    @staticmethod
    @jit
    def kernel_new(x):
        return x + 12

@jit
def idle(x):
    return x - 2

def never(x):
    return x - 1

""" + BASE.replace("return x + G", "return KernelOwner.kernel_new.run(x)")
    assert box.install(patch(box, module.__name__, candidate))["code"] == "ok"
    kernel = module.KernelOwner.kernel_new
    assert kernel.fn.__globals__ is vars(module)
    assert "def kernel_new(x)" in "".join(kernel.raw_src)
    assert kernel.starting_line_number == 4
    result = box.check("value", 3)["details"]
    assert result["output"] == 15
    prefix = module.__name__ + ":"
    assert result["witnesses"][prefix + "never"] == {"hit": False, "calls": 0}
    native = result["witnesses"][prefix + "KernelOwner.kernel_new"]
    assert native["triton_launches"] == 1 and native["compiled_cache_entries"] == 1
    idle = result["witnesses"][prefix + "idle"]
    assert not idle["hit"] and idle["calls"] == idle["compiled_cache_entries"] == 0

    wrong = candidate.replace("def kernel_new(x):", "def kernel_new(x, block: int = 4):")
    assert (
        box.install(patch(box, module.__name__, wrong, name="wrong"))["code"] == "restart_required"
    )
    renamed = candidate + "\n@jit\ndef kernel_v2(x, block: int = 4):\n    return x + block\n"
    renamed = renamed.replace("KernelOwner.kernel_new.run(x)", "kernel_v2.run(x)")
    assert box.install(patch(box, module.__name__, renamed, name="rename"))["code"] == "ok"
    replacement = module.kernel_v2
    result = box.check("value", 3)["details"]
    assert result["output"] == 7
    assert result["witnesses"][prefix + "kernel_v2"]["triton_launches"] == 1
    assert result["witnesses"][prefix + "KernelOwner.kernel_new"]["triton_launches"] == 0

    assert box.uninstall("patch")["code"] == "ok"
    assert "KernelOwner" not in vars(module) and "kernel_v2" not in vars(module)
    for native in (kernel, replacement):
        assert not native.pre_run_hooks and not native.device_caches


@pytest.mark.parametrize("drift", ["hooks", "cache"])
def test_native_undo_requires_hook_and_cache_proof(setup, monkeypatch, drift):
    module, _, _, box = setup
    triton = ModuleType("triton")
    triton.jit = FakeJit
    monkeypatch.setitem(sys.modules, "triton", triton)
    candidate = BASE + "\nfrom triton import jit\n\n@jit\ndef new_kernel(x):\n    return x\n"
    assert box.install(patch(box, module.__name__, candidate))["code"] == "ok"
    kernel = module.new_kernel
    if drift == "hooks":
        kernel.pre_run_hooks.append(lambda *args: None)
    else:
        original = FakeJit.__setattr__

        def ignore_cache(self, name, value):
            if self is not kernel or name != "device_caches":
                original(self, name, value)

        monkeypatch.setattr(FakeJit, "__setattr__", ignore_cache)
    assert box.uninstall()["code"] == "in_doubt"
    assert box.source(module.__name__)["code"] == "in_doubt"


def test_drift_before_uninstall_permanently_isolates(setup):
    module, _, _, box = setup
    assert box.install(patch(box, module.__name__, BASE.replace("G = 2", "G = 12")))["code"] == "ok"
    module.G = 99
    assert box.uninstall()["code"] == "in_doubt"
    assert box.source(module.__name__)["code"] == "in_doubt"


def test_missing_legacy_binding_in_success_receipt_is_not_accepted(setup, monkeypatch):
    module, _, _, box = setup
    candidate = patch(box, module.__name__, BASE.replace("return x + G", "return x + G + 1"))
    candidate = PatchSpec(
        candidate.patch_id,
        candidate.module,
        candidate.instance_id,
        candidate.generation,
        candidate.base_hash,
        ("value",),
        candidate.source,
    )
    exchange = box._lab.exchange

    def wrong(data, deadline, cancellation):
        from inferrsi.box.protocol import encode

        receipt = decode(exchange(data, deadline, cancellation))
        del receipt["details"]["bindings"][module.__name__]["Model.old"]
        return encode(receipt)

    monkeypatch.setattr(box._lab, "exchange", wrong)
    assert box.install(candidate)["code"] == "in_doubt"


def test_proof_failure_reverses_the_applied_change(setup, monkeypatch):
    module, _, endpoint, box = setup
    managed = endpoint.log.modules[module.__name__]
    candidate = patch(box, module.__name__, BASE.replace("G = 2", "G = 9"))
    fingerprint = managed.fingerprint

    def fail_after_apply():
        if module.G == 9:
            raise RuntimeError("injected proof error")
        return fingerprint()

    monkeypatch.setattr(managed, "fingerprint", fail_after_apply)
    assert box.install(candidate)["code"] == "rolled_back"
    assert module.G == 2 and endpoint.log.stack == []
    assert box.source(module.__name__)["code"] == "ok"


def test_cyclic_frozen_defaults_have_a_finite_fingerprint(tmp_path, monkeypatch):
    source = """\
cycle = []
cycle.append(cycle)

def value(item=cycle):
    return len(item)
"""
    path = tmp_path / "cyclic_default.py"
    path.write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("cyclic_default")
    try:
        managed = ManagedModule(tmp_path, module, {"value": ()})
        before = managed.fingerprint()
        endpoint = Endpoint(
            Identity("cpu", "lease", "local", 0, "start"),
            {module.__name__: managed},
            {"value": lambda _: module.value()},
            State(),
        )
        with closing(Box(LocalLab(endpoint))) as box:
            candidate = patch(box, module.__name__, source.replace("len(item)", "len(item) + 1"))
            assert box.install(candidate)["code"] == "ok"
            assert box.check("value", None)["details"]["output"] == 2
            assert box.uninstall()["code"] == "ok"
            assert managed.fingerprint() == before
    finally:
        del sys.modules["cyclic_default"]


def test_created_module_cascades_after_a_later_export_removal(setup):
    module, _, _, box = setup
    new = module.__package__ + ".helpers"
    create = patch(box, new, "def f():\n    return 2\n", name="create", create=True)
    assert box.install(create)["code"] == "ok"
    assert box.install(patch(box, new, "LIMIT: int = 4\n", name="change"))["code"] == "ok"
    assert not hasattr(sys.modules[new], "f")
    assert sys.modules[new].__annotations__ == {"LIMIT": int}
    assert box.uninstall("create")["details"]["removed_patch_ids"] == ["change", "create"]
    assert new not in sys.modules


def test_created_class_escape_invalidates_uninstall(setup):
    module, _, _, box = setup
    new = module.__package__ + ".helpers"
    create = patch(box, new, "class Helper:\n    pass\n", name="create", create=True)
    assert box.install(create)["code"] == "ok"
    escaped = module.escaped = sys.modules[new].Helper
    assert box.uninstall("create")["code"] == "in_doubt"
    assert sys.modules[new].Helper is escaped and box.isolated


def test_prepare_rejects_shadowing_an_unloaded_real_package(setup):
    module, _, endpoint, box = setup
    existing = Path(module.__file__).parent / "on_disk"
    existing.mkdir()
    (existing / "__init__.py").write_text("raise RuntimeError('never loaded')\n", encoding="utf-8")
    new = module.__package__ + ".on_disk"
    candidate = patch(box, new, "LIMIT = 4\n", create=True)
    with pytest.raises(BoxError) as exc:
        endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert exc.value.code == "restart_required"
    assert new not in sys.modules and "on_disk" not in vars(sys.modules[module.__package__])


def test_class_annotation_target_cannot_write_external_state(setup):
    module, _, endpoint, box = setup
    invalid = BASE + "\nclass Helper:\n    PENDING[0]: int = 9\n"
    candidate = patch(box, module.__name__, invalid)
    with pytest.raises(BoxError) as exc:
        endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert exc.value.code == "restart_required"
    assert module.PENDING == [] and not hasattr(module, "Helper")


def test_regrouped_declarations_preserve_the_live_bindings(setup):
    module, _, _, box = setup
    before = BASE.replace("G = 2", "G: int = 2")
    assert box.install(patch(box, module.__name__, before, name="annotate"))["code"] == "ok"
    annotations = module.__annotations__
    assert annotations["G"] is int
    after = before.replace("G: int = 2", "G = OTHER = 11")
    assert box.install(patch(box, module.__name__, after, name="group"))["code"] == "ok"
    assert module.G == module.OTHER == 11 and annotations == {}
    assert box.uninstall("group")["code"] == "ok"
    assert module.G == 2 and not hasattr(module, "OTHER")
    assert module.__annotations__ is annotations and annotations["G"] is int
    assert box.uninstall("annotate")["code"] == "ok"
    assert "__annotations__" not in vars(module)


def test_native_import_calls_module_descriptor_only_at_commit(setup, monkeypatch):
    module, _, endpoint, box = setup
    calls = []

    class Watched(ModuleType):
        def __getattribute__(self, name):
            if name in ("__dict__", "VALUE"):
                calls.append(name)
            return super().__getattribute__(name)

    package = Watched("static_lookup")
    package.VALUE = 4
    monkeypatch.setitem(sys.modules, package.__name__, package)
    candidate = patch(box, module.__name__, "from static_lookup import VALUE\n" + BASE)
    endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert calls == [] and "VALUE" not in vars(module)
    assert box.install(candidate)["code"] == "ok"
    assert module.VALUE == 4 and calls == ["VALUE"]
    assert box.uninstall()["code"] == "ok"


def test_structural_preflight_detects_active_original_frame(setup):
    module, _, _, box = setup
    source = BASE + "\ndef active(callback):\n    return callback()\n"
    assert box.install(patch(box, module.__name__, source, name="add"))["code"] == "ok"
    code = module.active.__code__
    probes = []
    module.probe = lambda: probes.append("exec")
    changed = source.replace("callback()", "(callback(),)") + "\nPROBED = probe()\n"
    candidate = patch(box, module.__name__, changed, name="B")
    outcome = module.active(lambda: box.install(candidate))
    assert outcome["code"] == "unsafe_point"
    assert probes == [] and "PROBED" not in vars(module)
    assert module.active.__code__ is code
    assert box.uninstall()["code"] == "ok"


def test_prepare_refuses_moving_a_declaration_across_an_existing_effect(tmp_path, monkeypatch):
    source = "SETTING = []\nSETTING.append(5)\n\ndef query():\n    return SETTING\n"
    path = tmp_path / "ordered.py"
    path.write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("ordered")
    try:
        managed = ManagedModule(tmp_path, module, {"query": ()})
        endpoint = Endpoint(
            Identity("cpu", "lease", "local", 0, "start"),
            {"ordered": managed},
            {},
            State(),
        )
        with closing(Box(LocalLab(endpoint))) as box:
            candidate = patch(
                box,
                "ordered",
                "SETTING.append(5)\nSETTING = []\n\ndef query():\n    return len(SETTING)\n",
            )
            assert box.install(candidate)["code"] == "restart_required"
            assert module.query() is module.SETTING and module.SETTING == [5]
    finally:
        del sys.modules["ordered"]


def test_live_nested_function_default_changes_are_refused_until_recreated(setup):
    module, _, _, box = setup
    candidate = (
        BASE + "\ndef factory(base):\n    def inner(scale=2):\n"
        "        return base * scale\n    return inner\n"
    )
    assert box.install(patch(box, module.__name__, candidate))["code"] == "ok"
    retained = module.factory(3)
    changed_body = candidate.replace("base * scale", "base * scale + 1")
    assert box.install(patch(box, module.__name__, changed_body, name="body"))["code"] == "ok"
    assert retained() == 7
    changed_default = changed_body.replace("inner(scale=2)", "inner(scale=3)")
    assert box.install(patch(box, module.__name__, changed_default, name="signature"))["code"] == (
        "restart_required"
    )
    assert retained() == 7
    assert box.uninstall("body")["code"] == "ok"
    assert retained() == 6
    assert box.uninstall("patch")["code"] == "in_doubt"
    assert box.isolated


def test_enrolled_cold_module_with_effects_is_not_imported(setup):
    module, _, endpoint, box = setup
    package = Path(module.__file__).parent
    root = module.__package__
    (package / "cold.py").write_text(
        "from .model import PENDING\nPENDING.append('leak')\nOFFSET = 4\n", encoding="utf-8"
    )
    candidate = patch(box, module.__name__, BASE + "\nfrom .cold import OFFSET\n")
    # Default mode never imports during preflight, and commit isolates on live-container mutation.
    endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert module.PENDING == [] and root + ".cold" not in sys.modules

    # An explicit opt-in import policy still blocks disallowed cold imports at preflight.
    endpoint.log.allowed_import = lambda _: False
    with pytest.raises(BoxError, match="already loaded or staged") as refused:
        endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert refused.value.code == "restart_required"
    assert module.PENDING == [] and root + ".cold" not in sys.modules

    # Under default rsipod-style admission, top-level mutation of a live container fails closed.
    endpoint.log.allowed_import = None
    result = box.install(candidate)
    assert result["code"] == "in_doubt" and box.isolated
    sys.modules.pop(root + ".cold", None)
    vars(sys.modules[root]).pop("cold", None)


def test_structural_mutation_requires_a_structure_proof(setup, monkeypatch):
    from inferrsi.box.protocol import encode

    module, _, _, box = setup
    candidate = patch(box, module.__name__, BASE.replace("G = 2", "G = 9"))
    exchange = box._lab.exchange

    def omit_proof(data, deadline, cancellation):
        result = decode(exchange(data, deadline, cancellation))
        result["details"].pop("structure_hashes")
        return encode(result)

    monkeypatch.setattr(box._lab, "exchange", omit_proof)
    assert box.install(candidate)["code"] == "in_doubt"


def test_existing_class_docstring_is_journaled(setup):
    module, _, endpoint, box = setup
    owner = module.Model
    before, method = owner.__doc__, owner.measure
    source = BASE.replace("class Model(Parent):", 'class Model(Parent):\n    """new class doc"""')
    candidate = patch(box, module.__name__, source)
    endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert owner.__doc__ is before
    assert box.install(candidate)["code"] == "ok"
    assert module.Model is owner and owner.__doc__ == "new class doc" and owner.measure is method
    assert box.uninstall()["code"] == "ok"
    assert owner.__doc__ is before and owner.measure is method


def test_explicit_targets_reject_preexisting_builtin_namespace_alias(tmp_path, monkeypatch):
    source = "namespace = vars\ndef value(obj):\n    return len(namespace(obj)) + 1\n"
    name = "legacy_namespace_alias"
    (tmp_path / (name + ".py")).write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    try:
        endpoint = Endpoint(
            Identity("cpu", "lease", "local", 0, "start"),
            {name: ManagedModule(tmp_path, module, {"value": ()})},
            {"value": module.value},
            State(),
        )
        with closing(Box(LocalLab(endpoint))) as box:
            original = module.value.__code__
            candidate = patch(box, name, source.replace("+ 1", "+ 2"))
            candidate = PatchSpec.parse({**candidate.payload(), "targets": ["value"]})
            assert box.install(candidate)["code"] == "restart_required"
            assert module.value.__code__ is original
    finally:
        sys.modules.pop(name)


def test_removal_requires_rewriting_surviving_global_dependencies(setup):
    module, _, _, box = setup
    helper_source = "\ndef helper():\n    return 17\n"
    caller = BASE.replace("return x + G", "return x + helper()")
    assert box.install(patch(box, module.__name__, caller + helper_source))["code"] == "ok"
    helper = module.helper
    before = box.source(module.__name__)["details"]
    assert box.check("value", 1)["details"]["output"] == 18

    assert box.install(patch(box, module.__name__, caller, name="remove"))["code"] == (
        "restart_required"
    )
    after = box.source(module.__name__)["details"]
    for key in ("source_hash", "structure_hash", "bindings", "patch_stack"):
        assert after[key] == before[key]
    assert module.helper is helper and box.check("value", 1)["details"]["output"] == 18

    assert box.install(patch(box, module.__name__, BASE, name="rewrite"))["code"] == "ok"
    assert "helper" not in vars(module) and box.check("value", 1)["details"]["output"] == 3
    assert box.uninstall("rewrite")["code"] == "ok"
    assert module.helper is helper and box.check("value", 1)["details"]["output"] == 18
    assert box.uninstall()["code"] == "ok" and "helper" not in vars(module)


@pytest.mark.parametrize("definition", ["function", "class", "method"])
def test_undo_an_edit_cannot_leave_a_live_definition_alias(setup, monkeypatch, definition):
    module, _, _, box = setup
    if definition == "function":
        declaration = "\ndef added():\n    return 17\n"
    elif definition == "class":
        declaration = "\nclass Added:\n    pass\n"
    else:
        declaration = "\n    def added(self):\n        return 17\n"
    assert box.install(patch(box, module.__name__, BASE + declaration))["code"] == "ok"

    if definition == "function":
        owner, alias = module, module.added
    elif definition == "class":
        owner, alias = module.Model, module.Added
    else:
        owner, alias = module, module.Model().added
    monkeypatch.setattr(owner, "retained", alias, raising=False)
    assert box.uninstall()["code"] == "in_doubt"
    assert vars(owner)["retained"] is alias and box.isolated
    assert box.check("value", None)["code"] == "in_doubt"


@pytest.mark.parametrize(
    ("signature", "call"),
    [
        ("    def caller(self):", "self.old()"),
        ("    @classmethod\n    def caller(cls):", "cls.old(cls())"),
        ("    def caller(self):", "Model.old(self)"),
    ],
)
def test_remove_method_checks_only_known_receivers(setup, signature, call):
    module, _, _, box = setup
    candidate = (
        f"{BASE}\n{signature}\n        return {call}\n"
        "\n    @staticmethod\n    def unrelated(self):\n        return self.old()\n"
    )
    assert box.install(patch(box, module.__name__, candidate))["code"] == "ok"
    old = module.Model.old
    instance = module.Model()
    assert instance.caller() == 4

    removed = candidate.replace("    def old(self):\n        return 4\n\n", "")
    assert box.install(patch(box, module.__name__, removed, name="remove"))["code"] == (
        "restart_required"
    )
    assert module.Model.old is old and instance.caller() == 4

    updated = removed.replace(f"return {call}", "return 36", 1)
    assert box.install(patch(box, module.__name__, updated, name="rewrite"))["code"] == "ok"
    assert instance.caller() == 36 and "old" not in vars(module.Model)
    other = type("Other", (), {"old": lambda _: 9})()
    assert instance.unrelated(other) == 9
    assert box.uninstall("rewrite")["code"] == "ok"
    assert module.Model.old is old and instance.caller() == 4


@pytest.mark.parametrize("call", ["self.score()", "super().score()", "SavedClass.score(self)"])
def test_removal_checks_inherited_method_resolution(setup, monkeypatch, call):
    module, _, _, box = setup
    monkeypatch.setattr(module, "SavedClass", module.Model, raising=False)
    parent_method = "    def score(self):\n        return 17\n\n"
    original = BASE.replace("class Model(Parent):", parent_method + "class Model(Parent):")
    original += f"\n    def report(self):\n        return {call}\n"
    assert box.install(patch(box, module.__name__, original))["code"] == "ok"
    model = module.Model()
    previous = module.Parent.score
    assert model.report() == 17

    removed = original.replace(parent_method, "")
    assert box.install(patch(box, module.__name__, removed, name="remove"))["code"] == (
        "restart_required"
    )
    assert module.Parent.score is previous and model.report() == 17

    replacement = "super().measure() + 17" if call.startswith("super()") else "27"
    repaired = removed.replace(f"return {call}", f"return {replacement}")
    assert box.install(patch(box, module.__name__, repaired, name="rewrite"))["code"] == "ok"
    assert "score" not in vars(module.Parent) and model.report() == 27
    assert box.uninstall("rewrite")["code"] == "ok"
    assert module.Parent.score is previous and model.report() == 17


@pytest.mark.parametrize("owner", ["Parent", "Model"])
def test_method_removal_preserves_an_override_or_an_inherited_fallback(setup, owner):
    module, _, _, box = setup
    original = BASE.replace(
        "class Model(Parent):", "    def kept(self):\n        return 9\n\nclass Model(Parent):"
    )
    original += "\n    def report(self):\n        return self.measure()\n"
    assert box.install(patch(box, module.__name__, original))["code"] == "ok"
    model = module.Model()
    previous = vars(getattr(module, owner))["measure"]
    assert model.report() == 5
    removed = original.replace(
        "    def measure(self):\n        return 10\n"
        if owner == "Parent"
        else "    def measure(self, scale=DEFAULT):\n        return scale + G\n",
        "",
    )
    assert box.install(patch(box, module.__name__, removed, name="remove"))["code"] == "ok"
    assert model.report() == (5 if owner == "Parent" else 10)
    assert box.uninstall("remove")["code"] == "ok"
    assert vars(getattr(module, owner))["measure"] is previous and model.report() == 5


@pytest.mark.parametrize("class_namespace", [False, True])
def test_method_removal_refuses_a_saved_bound_alias_until_released(
    setup, monkeypatch, class_namespace
):
    module, _, _, box = setup
    owner = module.Parent if class_namespace else module
    model = module.Model()
    previous = module.Model.old
    monkeypatch.setattr(owner, "saved_handler", model.old, raising=False)
    removed = BASE.replace("    def old(self):\n        return 4\n\n", "")
    assert box.install(patch(box, module.__name__, removed))["code"] == "restart_required"
    assert vars(owner)["saved_handler"]() == 4 and module.Model.old is previous
    monkeypatch.delattr(owner, "saved_handler")
    assert box.install(patch(box, module.__name__, removed))["code"] == "ok"
    assert "old" not in vars(module.Model)
    assert box.uninstall()["code"] == "ok" and module.Model.old is previous


def test_compound_edit_can_rewrite_an_enrolled_subclass_in_another_module(setup):
    module, _, _, box = setup
    parent = module.__name__
    child = module.__package__ + ".consumer"
    child_source = (
        "from .model import Model\n\n"
        "class Child(Model):\n    def report(self):\n        return self.old()\n"
    )
    assert box.install(patch(box, child, child_source, create=True))["code"] == "ok"
    instance = sys.modules[child].Child()
    previous = module.Model.old
    removed = BASE.replace("    def old(self):\n        return 4\n\n", "")
    assert box.install(patch(box, parent, removed, name="remove"))["code"] == "restart_required"
    assert module.Model.old is previous and instance.report() == 4

    repaired = CompoundPatchSpec(
        "repair",
        (
            patch(box, parent, removed),
            patch(box, child, child_source.replace("return self.old()", "return 12")),
        ),
    )
    assert box.install(repaired)["code"] == "ok"
    assert "old" not in vars(module.Model) and instance.report() == 12
    assert box.uninstall("repair")["code"] == "ok"
    assert module.Model.old is previous and instance.report() == 4


def test_shadowed_super_does_not_resolve_through_the_managed_mro(setup, monkeypatch):
    module, _, _, box = setup
    other = type("Other", (), {"score": lambda _: 9})()
    monkeypatch.setattr(module, "super", lambda: other, raising=False)
    score = "    def score(self):\n        return 17\n\n"
    source = BASE.replace("class Model(Parent):", score + "class Model(Parent):")
    source += "\n    def report(self):\n        return super().score()\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    assert instance.report() == 9
    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="remove"))["code"] == "ok"
    assert "score" not in vars(module.Parent) and instance.report() == 9


@pytest.mark.parametrize("cross_module", [False, True])
@pytest.mark.parametrize("call", ["self.score()", "super().score()", "(lambda: self.score())()"])
def test_cooperative_lookup_uses_the_enrolled_receivers_mro(setup, cross_module, call):
    module, _, _, box = setup
    name = module.__name__
    score = "    def score(self):\n        return 17\n\n"
    source = (
        BASE + f"\nclass Caller:\n    def report(self):\n        return {call}\n"
        "\nclass Provider:\n" + score + "    def fallback(self):\n        return 29\n"
        "\nclass Backup:\n    def score(self):\n        return 41\n"
    )
    assert box.install(patch(box, name, source, name="cooperative"))["code"] == "ok"
    leaf = (
        "\nclass WithFallback(Caller, Provider, Backup):\n    pass\n"
        "\nclass Leaf(Caller, Provider):\n    pass\n"
    )
    if cross_module:
        child = module.__package__ + ".child"
        child_source = "from .model import Backup, Caller, Provider\n" + leaf
        assert (
            box.install(patch(box, child, child_source, name="leaf", create=True))["code"] == "ok"
        )
        instance = sys.modules[child].Leaf()
    else:
        source += leaf
        assert box.install(patch(box, name, source, name="leaf"))["code"] == "ok"
        instance = module.Leaf()
    before = module.Provider.score
    assert instance.report() == 17

    removed = source.replace(score, "")
    assert box.install(patch(box, name, removed, name="remove"))["code"] == "restart_required"
    assert module.Provider.score is before and instance.report() == 17

    repaired = removed.replace(call, call.replace("score", "fallback"))
    assert box.install(patch(box, name, repaired, name="rewrite"))["code"] == "ok"
    assert "score" not in vars(module.Provider) and instance.report() == 29
    assert box.uninstall("rewrite")["code"] == "ok"
    assert module.Provider.score is before and instance.report() == 17


@pytest.mark.parametrize("receiver", ["self", "super()"])
@pytest.mark.parametrize("inherited", [True, False])
def test_removal_checks_a_new_class_and_its_declared_receiver(setup, receiver, inherited):
    module, _, _, box = setup
    name = module.__name__
    score = "    def score(self):\n        return 17\n\n"
    method = f"    def report(self):\n        return {receiver}.score()\n"
    source = (
        BASE + "\nclass Provider:\n" + score + "    def fallback(self):\n        return 29\n"
        "\nclass Backup:\n    def score(self):\n        return 41\n"
        "\nclass Caller:\n" + (method if inherited else "    pass\n")
    )
    assert box.install(patch(box, name, source, name="providers"))["code"] == "ok"
    old = module.Provider.score
    candidate = source.replace(score, "") + "\nclass Leaf(Caller, Provider):\n"
    candidate += "    pass\n" if inherited else method
    assert box.install(patch(box, name, candidate, name="invalid"))["code"] == "restart_required"
    assert "Leaf" not in vars(module) and module.Provider.score is old

    fallback = candidate.replace("Leaf(Caller, Provider)", "Leaf(Caller, Provider, Backup)")
    assert box.install(patch(box, name, fallback, name="fallback"))["code"] == "ok"
    assert module.Leaf().report() == 41
    assert box.uninstall("fallback")["code"] == "ok"
    assert "Leaf" not in vars(module) and module.Provider.score is old

    repaired = candidate.replace(f"{receiver}.score()", f"{receiver}.fallback()")
    assert box.install(patch(box, name, repaired, name="rewrite"))["code"] == "ok"
    assert module.Leaf().report() == 29 and "score" not in vars(module.Provider)
    assert box.uninstall("rewrite")["code"] == "ok"
    assert "Leaf" not in vars(module) and module.Provider.score is old


@pytest.mark.parametrize(
    ("body", "before", "after"),
    [
        ("return other, self.score()", (7, 17), (7, 29)),
        ("tmp = other; return self.score()", 17, 29),
        ("left, right = self, other\n        return self.score()", 17, 29),
    ],
)
def test_method_removal_checks_paired_local_loads(setup, monkeypatch, body, before, after):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", lambda self, item: item, raising=False)
    score = "\n    def score(self):\n        return 17\n"
    source = BASE + score + f"\n    def report(self, other):\n        {body}\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    old = module.Model.score
    assert instance.report(7) == before

    removed = source.replace(score, "")
    result = box.install(patch(box, module.__name__, removed, name="invalid"))
    assert result["code"] == "restart_required"
    assert module.Model.score is old and instance.report(7) == before

    monkeypatch.setattr(module.Parent, "score", lambda self, item=29: item)
    assert box.install(patch(box, module.__name__, removed, name="fallback"))["code"] == "ok"
    assert instance.report(7) == after
    assert box.uninstall("fallback")["code"] == "ok"
    assert module.Model.score is old and instance.report(7) == before


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("return (self, other.score(2, 3))[1]", 5),
        ("self = other; return self.score(2, 3)", 5),
        ("self = other; return other.score(2, 3), self.score(2, 3)", (5, 5)),
        ("self, tmp = other, other\n        return self.score(2, 3)", 5),
        ("tmp, self = other, other\n        return self.score(2, 3)", 5),
    ],
)
def test_method_removal_respects_paired_local_rebinding(setup, monkeypatch, body, expected):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", lambda self, item: item, raising=False)
    score = "\n    def score(self):\n        return 17\n"
    source = BASE + score + f"\n    def report(self, other):\n        {body}\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    other = type("Other", (), {"score": lambda self, left, right: left + right})()
    old = module.Model.score
    assert instance.report(other) == expected

    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="remove"))["code"] == "ok"
    assert "score" not in vars(module.Model) and instance.report(other) == expected
    assert box.uninstall("remove")["code"] == "ok"
    assert module.Model.score is old and instance.report(other) == expected


def test_nested_receiver_rebinding_does_not_resolve_a_managed_method(setup):
    module, _, _, box = setup
    source = BASE + (
        "\n    def report(self, other):\n"
        "        def invoke():\n"
        "            nonlocal self\n"
        "            self = other\n"
        "            return self.old()\n"
        "        return invoke()\n"
    )
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    other = type("Other", (), {"old": lambda _: 9})()
    instance = module.Model()
    assert instance.report(other) == 9
    removed = source.replace("    def old(self):\n        return 4\n\n", "")
    assert box.install(patch(box, module.__name__, removed, name="remove"))["code"] == "ok"
    assert "old" not in vars(module.Model) and instance.report(other) == 9


@pytest.mark.parametrize(
    "expression", ["", "bump=0", "bump=self.bump", "*args", "**{'bump': 0}", "**self.options", None]
)
@pytest.mark.parametrize("receiver", ["self", "super()"])
def test_retained_method_reads_require_a_callable_fallback(
    setup, monkeypatch, expression, receiver
):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", 4, raising=False)
    monkeypatch.setattr(module.Model, "bump", 0, raising=False)
    monkeypatch.setattr(module.Model, "options", {"bump": 0}, raising=False)
    score = "\n    def score(self, bump=0):\n        return 17 + bump\n"
    source = BASE + score
    assert box.install(patch(box, module.__name__, source, name="score"))["code"] == "ok"
    if receiver == "super()":
        source += "\nclass Child(Model):\n"
    member = f"{receiver}.score"
    result = member if expression is None else f"{member}({expression})"
    source += f"\n    def report(self, args=(0,)):\n        return {result}\n"
    assert box.install(patch(box, module.__name__, source, name="caller"))["code"] == "ok"
    instance = (module.Model if receiver == "self" else module.Child)()
    old = module.Model.score
    removed = source.replace(score, "")
    if expression is None:
        assert instance.report().__func__ is old and instance.report()() == 17
    else:
        assert instance.report() == 17
    assert box.install(patch(box, module.__name__, removed, name="invalid"))["code"] == (
        "restart_required"
    )
    assert module.Model.score is old
    if expression is None:
        assert instance.report().__func__ is old and instance.report()() == 17
    else:
        assert instance.report() == 17
    monkeypatch.setattr(module.Parent, "score", lambda self, bump=0: 29 + bump)
    assert box.install(patch(box, module.__name__, removed, name="remove"))["code"] == "ok"
    assert (instance.report()() if expression is None else instance.report()) == 29
    assert box.uninstall("remove")["code"] == "ok"
    assert module.Model.score is old


def test_nested_explicit_class_method_does_not_need_a_receiver_capture(setup):
    module, _, _, box = setup
    score = "\n    @staticmethod\n    def score():\n        return 17\n"
    source = BASE + score + "\n    def report(self):\n        return (lambda: Model.score())()\n"
    assert box.install(patch(box, module.__name__, source, name="caller"))["code"] == "ok"
    instance = module.Model()
    old = module.Model.score
    assert instance.report() == 17
    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="invalid"))["code"] == (
        "restart_required"
    )
    assert module.Model.score is old and instance.report() == 17

    repaired = removed.replace("(lambda: Model.score())()", "(lambda: 29)()")
    assert box.install(patch(box, module.__name__, repaired, name="rewrite"))["code"] == "ok"
    assert "score" not in vars(module.Model) and instance.report() == 29
    assert box.uninstall("rewrite")["code"] == "ok"
    assert module.Model.score is old and instance.report() == 17


@pytest.mark.parametrize(
    ("body", "result", "verdict"),
    [
        ("return [1 for self in []], self.score()", ([], 17), "restart_required"),
        ("return self.score(), {1 for self in [other]}", (17, {1}), "restart_required"),
        (
            "return {0: 1 for self, _ in [(other, 1)]}, (lambda: self.score())()",
            ({0: 1}, 17),
            "restart_required",
        ),
        ("return [x for x in [self.score()] for self in [other]]", [17], "restart_required"),
        (
            "try:\n            [1 // 0 for self in [other]]\n"
            "        except ZeroDivisionError:\n            return self.score()",
            17,
            "restart_required",
        ),
        (
            "value = [(lambda: self.score(2, 3))() for self in [other]][0]\n"
            "        return value, self.score(31)",
            (5, 31),
            "ok",
        ),
        (
            "self = other\n        return [1 for self in []], self.score(2, 3)",
            ([], 5),
            "ok",
        ),
        (
            "[(self := x) for x in [other]]\n"
            "        return [1 for self in []], self.score(2, 3)",
            ([], 5),
            "ok",
        ),
    ],
)
def test_comprehension_receiver_scope_during_method_removal(
    setup, monkeypatch, body, result, verdict
):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", lambda self, item: item, raising=False)
    score = "\n    def score(self, item=17):\n        return item\n"
    source = BASE + score + f"\n    def report(self, other):\n        {body}\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    other = SimpleNamespace(score=lambda left, right: left + right)
    old = module.Model.score
    report = module.Model.report.__code__
    assert instance.report(other) == result

    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="drop"))["code"] == verdict
    assert module.Model.report.__code__ is report
    assert instance.report(other) == result
    if verdict == "ok":
        assert "score" not in vars(module.Model)
        assert box.uninstall("drop")["code"] == "ok"
    assert module.Model.score is old and instance.report(other) == result
    assert module.Model.report.__code__ is report


def test_removed_method_can_be_replaced_by_data_after_the_read_is_rewritten(setup, monkeypatch):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", 4, raising=False)
    score = "\n    def score(self):\n        return 17\n"
    source = BASE + score + "\n    def report(self):\n        return self.score\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    assert instance.report()() == 17
    candidate = source.replace(score, "").replace("return self.score", "return Parent.score")
    assert box.install(patch(box, module.__name__, candidate, name="rewrite"))["code"] == "ok"
    assert instance.report() == 4
    assert box.uninstall("rewrite")["code"] == "ok" and instance.report()() == 17


@pytest.mark.parametrize("decorator", ["property", "cached_property", "opaque"])
def test_new_descriptor_is_not_a_callable_fallback_for_a_removed_method(setup, decorator):
    from functools import cached_property

    module, _, _, box = setup
    module.cached_property = cached_property
    module.opaque = lambda function: property(function)
    score = "\n    def score(self):\n        return 17\n"
    source = BASE + score + "\n    def report(self):\n        return self.score()\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    old = module.Model.score
    candidate = source.replace(score, "").replace(
        "class Model(Parent):",
        f"    @{decorator}\n    def score(self):\n        return 29\n\nclass Model(Parent):",
    )
    assert box.install(patch(box, module.__name__, candidate, name="invalid"))["code"] == (
        "restart_required"
    )
    assert "score" not in vars(module.Parent) and module.Model.score is old
    assert instance.report() == 17
    safe = candidate.replace(f"    @{decorator}\n", "")
    assert box.install(patch(box, module.__name__, safe, name="valid"))["code"] == "ok"
    assert instance.report() == 29


@pytest.mark.parametrize(
    ("call", "updated"),
    [
        ("self.score()", "self.score(31)"),
        ("self.score(bump=0)", "self.score(item=31)"),
        ("(self\n            .score())", "(self\n            .score(31))"),
        ("(self\n            .score(bump=0))", "(self\n            .score(item=31))"),
    ],
)
def test_known_direct_call_checks_live_fallback_signature(setup, monkeypatch, call, updated):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", lambda self, item: item, raising=False)
    score = "\n    def score(self, bump=0):\n        return 17\n"
    source = BASE + score + f"\n    def report(self):\n        return {call}\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    old = module.Model.score
    assert instance.report() == 17
    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="invalid"))["code"] == (
        "restart_required"
    )
    assert module.Model.score is old and instance.report() == 17

    repaired = removed.replace(call, updated)
    assert box.install(patch(box, module.__name__, repaired, name="rewrite"))["code"] == "ok"
    assert instance.report() == 31
    assert box.uninstall("rewrite")["code"] == "ok" and module.Model.score is old

    monkeypatch.setattr(module.Parent, "score", lambda self, item=29, bump=0: item + bump)
    assert box.install(patch(box, module.__name__, removed, name="fallback"))["code"] == "ok"
    assert instance.report() == 29
    assert box.uninstall("fallback")["code"] == "ok" and instance.report() == 17


@pytest.mark.parametrize(
    "second_call",
    ["self.score(31)", "self.score(item=31)", "[self.score(item) for item in (31,)][0]"],
)
@pytest.mark.parametrize(
    "other_call", ["other.score(2, 3)", "(lambda self: self.score(2, 3))(other)"]
)
def test_same_line_direct_calls_check_each_fallback_signature(
    setup, monkeypatch, second_call, other_call
):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", lambda self, item: item, raising=False)
    score = "\n    def score(self, item=17):\n        return item\n"
    source = (
        BASE + score + "\n    def report(self, other):\n"
        f"        return self.score(), {second_call}, {other_call}\n"
    )
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    other = type("Other", (), {"score": lambda self, left, right: left + right})()
    original_binding = id(module.Model.score)
    assert instance.report(other) == (17, 31, 5)

    removed = source.replace(score, "")
    result = box.install(patch(box, module.__name__, removed, name="invalid"))
    assert result["code"] == "restart_required"
    assert id(module.Model.score) == original_binding and instance.report(other) == (17, 31, 5)

    monkeypatch.setattr(module.Parent, "score", lambda self, item=29: item)
    assert box.install(patch(box, module.__name__, removed, name="fallback"))["code"] == "ok"
    assert instance.report(other) == (29, 31, 5)
    assert box.uninstall("fallback")["code"] == "ok"
    assert id(module.Model.score) == original_binding and instance.report(other) == (17, 31, 5)


def test_same_line_unpacked_calls_allow_callable_fallback(setup, monkeypatch):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", lambda self, item: item, raising=False)
    score = "\n    def score(self, item):\n        return item + 1\n"
    source = BASE + score + "\n    def report(self, *args, **kw):\n" + (
        "        return self.score(*args), self.score(**kw)\n"
    )
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    original = module.Model.score
    assert instance.report(17, item=19) == (18, 20)

    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="fallback"))["code"] == "ok"
    assert instance.report(17, item=19) == (17, 19)
    assert box.uninstall("fallback")["code"] == "ok"
    assert module.Model.score is original and instance.report(17, item=19) == (18, 20)


def test_same_line_read_does_not_hide_direct_call(setup, monkeypatch):
    module, _, _, box = setup
    monkeypatch.setattr(
        module.Parent, "score", lambda self, left, right: left + right, raising=False
    )
    score = "\n    def score(self, item):\n        return item + 1\n"
    source = BASE + score + "\n    def report(self):\n        return self.score, self.score(31)\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    original = module.Model.score

    removed = source.replace(score, "")
    result = box.install(patch(box, module.__name__, removed, name="invalid"))
    assert result["code"] == "restart_required" and module.Model.score is original
    call, value = instance.report()
    assert (call(17), value) == (18, 32)

    monkeypatch.setattr(module.Parent, "score", lambda self, item: item)
    assert box.install(patch(box, module.__name__, removed, name="fallback"))["code"] == "ok"
    call, value = instance.report()
    assert (call(17), value) == (17, 31)
    assert box.uninstall("fallback")["code"] == "ok"
    assert module.Model.score is original and instance.report()[1] == 32


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Debug ranges were added in Python 3.11")
def test_same_line_fallbacks_without_debug_ranges(tmp_path):
    # Run the real compiler without columns and reuse the ordinary CPU conformance cases.
    test_path = Path(__file__).resolve()
    result = subprocess.run(
        [
            sys.executable, "-B", "-X", "no_debug_ranges", "-m", "pytest", "-q",
            "-p", "no:cacheprovider", "--tb=short", "--basetemp", str(tmp_path / "pytest"),
            f"{test_path}::test_known_direct_call_checks_live_fallback_signature",
            f"{test_path}::test_same_line_direct_calls_check_each_fallback_signature",
            f"{test_path}::test_same_line_unpacked_calls_allow_callable_fallback",
            f"{test_path}::test_same_line_read_does_not_hide_direct_call",
            f"{test_path}::test_same_line_finally_does_not_use_a_shadowed_receivers_signature",
            f"{test_path}::test_same_line_non_call_read_does_not_inherit_an_unrelated_call_shape",
        ],
        cwd=test_path.parents[3],
        env={**os.environ, "PYTEST_ADDOPTS": "", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_same_line_finally_does_not_use_a_shadowed_receivers_signature(setup, monkeypatch):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", lambda self, item: item, raising=False)
    score = "\n    def score(self, item=17):\n        return item\n"
    source = BASE + score + "\n    def report(self, other):\n" + (
        "        try:\n"
        "            return 5\n"
        "        finally:\n"
        "            self.score(31); (lambda self: self.score())(other)\n"
    )
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    other = type("Other", (), {"score": lambda self: 97})()
    original_binding = id(module.Model.score)
    assert instance.report(other) == 5

    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="fallback"))["code"] == "ok"
    assert instance.report(other) == 5
    assert box.uninstall("fallback")["code"] == "ok"
    assert id(module.Model.score) == original_binding

    # Recompile the caller in the same transaction. Both frames must point to the
    # final source line, even when validation gives the two attribute loads distinct lines.
    updated = removed.replace("return 5", "return 7")
    assert box.install(patch(box, module.__name__, updated, name="rewrite"))["code"] == "ok"
    assert instance.report(other) == 7
    with pytest.raises(AttributeError) as error:
        instance.report(None)
    caller = error.value.__traceback__.tb_next
    assert caller.tb_frame.f_code is module.Model.report.__code__
    assert caller.tb_lineno == caller.tb_next.tb_lineno == len(updated.splitlines())
    assert box.uninstall("rewrite")["code"] == "ok"
    assert id(module.Model.score) == original_binding and instance.report(other) == 5


def test_direct_call_checks_prospective_fallback_signature(setup):
    module, _, _, box = setup
    score = "\n    def score(self):\n        return 17\n"
    source = BASE + score + "\n    def report(self):\n        return self.score()\n"
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    old = module.Model.score
    removed = source.replace(score, "").replace(
        "class Model(Parent):",
        "    def score(self, *, item):\n        return item\n\nclass Model(Parent):",
    )
    assert box.install(patch(box, module.__name__, removed, name="invalid"))["code"] == (
        "restart_required"
    )
    assert "score" not in vars(module.Parent) and module.Model.score is old
    defaulted = removed.replace("*, item)", "*, item=29)")
    assert box.install(patch(box, module.__name__, defaulted, name="fallback"))["code"] == "ok"
    assert instance.report() == 29
    assert box.uninstall("fallback")["code"] == "ok" and instance.report() == 17


def test_explicit_super_checks_the_named_anchor_on_the_receiver_mro(setup):
    module, _, _, box = setup
    score = "    def score(self):\n        return 17\n\n"
    source = BASE.replace("class Model(Parent):", score + "class Model(Parent):")
    source += "\n    def score(self):\n        return 91\n"
    assert box.install(patch(box, module.__name__, source, name="providers"))["code"] == "ok"
    source += (
        "\nclass Child(Model):\n    def report(self):\n        return super(Model, self).score()\n"
    )
    assert box.install(patch(box, module.__name__, source, name="caller"))["code"] == "ok"
    instance = module.Child()
    old = module.Parent.score
    assert instance.report() == 17
    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="invalid"))["code"] == (
        "restart_required"
    )
    assert module.Parent.score is old and instance.report() == 17
    rewritten = removed.replace("super(Model, self).score()", "super(Child, self).score()")
    assert box.install(patch(box, module.__name__, rewritten, name="rewrite"))["code"] == "ok"
    assert instance.report() == 91
    assert box.uninstall("rewrite")["code"] == "ok" and instance.report() == 17

    farther = source.replace("super(Model, self).score()", "super(Child, self).score()")
    assert box.install(patch(box, module.__name__, farther, name="nearer"))["code"] == "ok"
    no_nearer = farther.replace("\n    def score(self):\n        return 91\n", "")
    assert box.install(patch(box, module.__name__, no_nearer, name="fallback"))["code"] == "ok"
    assert instance.report() == 17
    assert box.uninstall("fallback")["code"] == "ok" and instance.report() == 91


def test_unrelated_removal_preserves_an_explicitly_enrolled_nested_class(tmp_path, monkeypatch):
    name = "nested_enrollment_" + uuid4().hex[:8]
    source = (
        BASE
        + "\nclass Outer:\n    class Inner:\n        def report(self):\n            return 17\n"
    )
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    try:
        targets = {**discover_targets(tmp_path, module), "Outer.Inner.report": ()}
        instance = module.Outer.Inner()
        endpoint = Endpoint(
            Identity("cpu", "lease", "local", 0, "start"),
            {name: ManagedModule(tmp_path, module, targets)},
            {"value": lambda _: instance.report()},
            State(),
        )
        with closing(Box(LocalLab(endpoint))) as box:
            report = module.Outer.Inner.report
            before = box.source(name)["details"]
            candidate = source.replace("    def old(self):\n        return 4\n\n", "")
            assert box.install(patch(box, name, candidate))["code"] == "ok"
            assert "old" not in vars(module.Model)
            after = box.source(name)["details"]
            assert after["source"] == candidate
            assert (
                after["bindings"]["Outer.Inner.report"] == before["bindings"]["Outer.Inner.report"]
            )
            received = box.check("value", None)["details"]
            assert received["output"] == 17
            assert received["witnesses"][f"{name}:Outer.Inner.report"]["calls"] == 1
            assert box.uninstall()["code"] == "ok"
            assert module.Outer.Inner.report is report and instance.report() == 17
            assert box.source(name)["details"]["structure_hash"] == before["structure_hash"]
            assert path.read_text(encoding="utf-8") == source
    finally:
        sys.modules.pop(name)


def test_same_line_non_call_read_does_not_inherit_an_unrelated_call_shape(setup, monkeypatch):
    module, _, _, box = setup
    monkeypatch.setattr(module.Parent, "score", lambda self, item: item, raising=False)
    score = "\n    def score(self, item):\n        return item + 1\n"
    source = (
        BASE + score + "\n    def report(self, other):\n        return self.score, other.score()\n"
    )
    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    instance = module.Model()
    other = type("Other", (), {"score": lambda _: 9})()
    before, value = instance.report(other)
    assert before(17) == 18 and value == 9
    removed = source.replace(score, "")
    assert box.install(patch(box, module.__name__, removed, name="remove"))["code"] == "ok"
    after, value = instance.report(other)
    assert after(29) == 29 and value == 9
    assert box.uninstall("remove")["code"] == "ok" and instance.report(other)[0](17) == 18


@pytest.mark.parametrize("create", [False, True])
def test_native_dataclass_annotations_and_constants(setup, create):
    module, _, endpoint, box = setup
    source = """\
from dataclasses import dataclass, field
from typing import Optional
import math

ROWS = tuple(range(8))
ALIGNMENT = len(ROWS) // math.gcd(4, 6)

@dataclass
class Helper:
    counts: dict[str, list[int]] | None = field(default_factory=dict)
    entries: list[int] = field(default_factory=list)

    def length(self, value: Optional[int] = None) -> int | None:
        return value or ALIGNMENT

class Values(list):
    def __init__(self):
        super().__init__(ROWS)
"""
    name = module.__package__ + ".helpers" if create else module.__name__
    if not create:
        source += BASE.replace("def value(x=1):", "def value(x: int | None = ALIGNMENT):")
    spec = patch(box, name, source, create=create)
    before = sys.modules.copy(), vars(module).copy()
    endpoint.preflight_mutation(command(box, "install", spec.payload()))
    assert before == (sys.modules, vars(module))
    assert box.install(spec)["code"] == "ok"
    active = sys.modules[name]
    first, second = active.Helper(), active.Helper()
    assert first.counts == second.counts == {} and first.counts is not second.counts
    assert first.entries == second.entries == [] and first.entries is not second.entries
    assert first.length() == 4 and active.Values() == list(range(8))
    assert active.Helper.__annotations__["counts"] == dict[str, list[int]] | None
    assert active.Helper.length.__annotations__ == {"value": int | None, "return": int | None}
    if not create:
        assert active.value.__annotations__ == {"x": int | None}
        assert active.value() == 6
    assert box.uninstall()["code"] == "ok"
    assert before == (sys.modules, vars(module))
    assert module.value.__annotations__ == {}


def test_native_wrappers_abc_super_and_witness_only_execute_at_commit(setup):
    module, _, endpoint, box = setup
    source = ("from abc import ABC\n" + BASE).replace(
        "class Model(Parent):", "class Model(Parent, ABC):"
    )
    # This class shape is the already loaded source before the structural method edit.
    peer_name = module.__package__ + ".abstract_model"
    Path(module.__file__).with_name("abstract_model.py").write_text(source, encoding="utf-8")
    peer = importlib.import_module(peer_name)
    endpoint.log.register_module(
        ManagedModule(
            Path(module.__file__).parent, peer, discover_targets(Path(module.__file__).parent, peer)
        )
    )
    calls = []

    def wrap():
        calls.append("constructed")

        def decorate(fn):
            def wrapper(*args, **kwargs):
                return fn(*args, **kwargs)

            return wrapper

        return decorate

    peer.wrap = wrap
    endpoint.workloads["abstract"] = lambda _: peer.Model().with_super() + peer.helper()
    methods = """\

    @wrap()
    def with_super(self, scale=DEFAULT) -> int | None:
        return scale + super().measure()

    @classmethod
    def type_name(cls):
        return cls.__name__

    @staticmethod
    def static():
        return 2

    @property
    def property_value(self):
        return super().measure()
"""
    updated = source + methods + "\n@wrap()\ndef helper():\n    return G\n"
    spec = patch(box, peer_name, updated)
    endpoint.preflight_mutation(command(box, "install", spec.payload()))
    assert calls == [] and "with_super" not in vars(peer.Model)
    assert box.install(spec)["code"] == "ok"
    assert calls == ["constructed", "constructed"]
    model = peer.Model()
    assert (model.type_name(), model.static(), model.property_value) == ("Model", 2, 10)
    result = box.check("abstract")["details"]
    assert result["output"] == 15
    assert result["witnesses"][peer_name + ":Model.with_super"] == {"hit": True, "calls": 1}
    assert result["witnesses"][peer_name + ":helper"] == {"hit": True, "calls": 1}
    assert box.uninstall()["code"] == "ok"
    assert "with_super" not in vars(peer.Model) and "helper" not in vars(peer)


@pytest.mark.parametrize("reverse", [False, True])
def test_compound_native_imports_added_export_from_an_edit(setup, reverse):
    module, _, endpoint, box = setup
    root = module.__package__
    peer_source = "def peer():\n    return 3\n"
    Path(module.__file__).with_name("peer.py").write_text(peer_source, encoding="utf-8")
    peer = importlib.import_module(root + ".peer")
    directory = Path(module.__file__).parent
    endpoint.log.register_module(ManagedModule(directory, peer, discover_targets(directory, peer)))
    edits = (
        patch(box, peer.__name__, peer_source + "\ndef new_export():\n    return 7\n"),
        patch(
            box,
            module.__name__,
            "from .peer import new_export\n"
            + BASE.replace("return x + G", "return new_export() + x"),
        ),
    )
    assert (
        box.install(CompoundPatchSpec("edits", edits[::-1] if reverse else edits))["code"] == "ok"
    )
    assert module.new_export is peer.new_export and module.value() == 8
    assert box.uninstall("edits")["code"] == "ok"
    assert module.value() == 3 and not hasattr(peer, "new_export")
    cycle = (
        patch(box, peer.__name__, "from .model import value\n" + peer_source),
        patch(box, module.__name__, "from .peer import peer\n" + BASE),
    )
    assert box.install(CompoundPatchSpec("cycle", cycle))["code"] == "invalid_request"
    assert "value" not in vars(peer) and "peer" not in vars(module)


def test_local_import_admission_and_cold_import_undo(setup):
    module, _, endpoint, box = setup
    new = module.__package__ + ".helpers"
    candidate = CompoundPatchSpec(
        "imports",
        (
            patch(
                box,
                module.__name__,
                BASE.replace(
                    "return x + G",
                    "from .helpers import EXTRA\n    import math\n"
                    "    import ipaddress\n"
                    "    return EXTRA + math.gcd(x, 6) + ipaddress.IPv4Address(0).version",
                ),
            ),
            patch(box, new, "EXTRA = 9\n", create=True),
        ),
    )
    endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert new not in sys.modules
    assert box.install(candidate)["code"] == "ok" and module.value() == 14
    assert box.uninstall()["code"] == "ok" and new not in sys.modules

    cold_name = module.__package__ + ".cold"
    Path(module.__file__).with_name("cold.py").write_text("OFFSET = 4\n", encoding="utf-8")
    # Explicit opt-in import policy still rejects unlisted cold imports at preflight.
    endpoint.log.allowed_import = {cold_name}.__contains__
    invalid = patch(
        box,
        module.__name__,
        BASE.replace("return x + G", "import denied_cold_import\n    return x + G"),
    )
    assert box.install(invalid)["code"] == "restart_required"
    assert "denied_cold_import" not in sys.modules

    spec = patch(box, module.__name__, "from .cold import OFFSET\n" + BASE)
    assert box.install(spec)["code"] == "ok" and module.OFFSET == 4
    assert box.uninstall()["code"] == "ok"
    assert "OFFSET" not in vars(module) and cold_name in sys.modules


@pytest.mark.parametrize("pollution", [None, "module", "binding", "registry"])
def test_native_exec_exception_settles_only_if_reversal_is_clean(setup, monkeypatch, pollution):
    module, _, endpoint, box = setup
    probes = []
    registry = {}
    runtime = ModuleType("triton.runtime.jit")
    runtime._triton_jit_function_registry = registry
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    leaked_name = module.__package__ + ".residue"

    def fail():
        probes.append("exec")
        if pollution == "module":
            sys.modules[leaked_name] = ModuleType(leaked_name)
        elif pollution == "binding":
            module.LEAK = True
        elif pollution == "registry":
            registry["stray"] = object()
        raise RuntimeError("constructor failed")

    module.fail = fail
    source = BASE + "\nTRANSIENT = tuple(range(8))\n\n@fail()\ndef added():\n    return 1\n"
    rejected = source.replace("def old(self):", "def __init__(self):")
    assert box.install(patch(box, module.__name__, rejected))["code"] == "restart_required"
    spec = patch(box, module.__name__, source)
    endpoint.preflight_mutation(command(box, "install", spec.payload()))
    assert probes == [] and "TRANSIENT" not in vars(module)
    result = box.install(spec)
    assert probes == ["exec"] and "TRANSIENT" not in vars(module) and "added" not in vars(module)
    if pollution:
        assert result["code"] == "in_doubt" and box.isolated
        assert box.source(module.__name__)["code"] == "in_doubt"
    else:
        assert result["code"] == "rolled_back" and not box.isolated
        assert (
            box.install(patch(box, module.__name__, BASE.replace("G = 2", "G = 5")))["code"] == "ok"
        )


@pytest.mark.parametrize("fallback", [False, True])
def test_undo_checks_nested_functions_created_during_the_patch(setup, fallback):
    module, _, _, box = setup
    baseline = (
        BASE + "\ndef factory(base):\n    def inner():\n        return base\n    return inner\n"
    )
    assert box.install(patch(box, module.__name__, baseline, name="baseline"))["code"] == "ok"
    body = "inner" if fallback else "replacement"
    candidate = baseline.replace("inner", body).replace("return base", "return 2 * base")
    assert box.install(patch(box, module.__name__, candidate, name="candidate"))["code"] == "ok"
    escaped = module.factory(7)
    assert escaped() == 14
    result = box.uninstall("candidate")
    if fallback:
        assert result["code"] == "ok" and escaped() == 7
    else:
        assert result["code"] == "in_doubt" and box.isolated


def test_native_parameterized_jit_registration_deletion_and_restore(setup, monkeypatch):
    module, _, _, box = setup
    registry = {}
    runtime = ModuleType("triton.runtime.jit")
    runtime._triton_jit_function_registry = registry
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)

    def construct(*, debug):
        assert debug

        def decorator(fn):
            assert "__inferrsi_box_hit__" not in fn.__code__.co_names
            kernel = FakeJit(fn)
            registry[f"{fn.__module__}:{fn.__qualname__}"] = kernel
            return FakeTuner(kernel)

        return decorator

    def abort(_):
        raise RuntimeError("outer decorator failed")

    module.construct = construct
    module.abort = abort
    definition = "\n@construct(debug=True)\ndef fast(x):\n    return x + 10\n"
    caller = BASE.replace("return x + G", "return fast.run(x)")
    partial = definition.replace("@construct", "@abort\n@construct")
    assert box.install(patch(box, module.__name__, caller + partial))["code"] == "rolled_back"
    assert not registry and "fast" not in vars(module)
    failed = patch(box, module.__name__, caller + definition + "\nBROKEN = 1 / 0\n")
    assert box.install(failed)["code"] == "rolled_back"
    assert not registry and "fast" not in vars(module)
    assert box.install(patch(box, module.__name__, caller + definition))["code"] == "ok"
    wrapped = module.fast
    key = f"{module.__name__}:fast"
    assert registry[key] is wrapped.fn
    proof = box.check("value", 4)["details"]
    assert proof["output"] == 14 and proof["witnesses"][key]["triton_launches"] == 1
    assert proof["witnesses"][key]["compiled_cache_entries"] == 1

    assert (
        box.install(patch(box, module.__name__, caller, name="live"))["code"] == "restart_required"
    )
    module.alias = wrapped
    assert (
        box.install(patch(box, module.__name__, BASE, name="alias"))["code"] == "restart_required"
    )
    del module.alias
    assert box.install(patch(box, module.__name__, BASE, name="delete"))["code"] == "ok"
    assert key not in registry and not wrapped.fn.pre_run_hooks and not wrapped.cache
    assert not wrapped.fn.device_caches
    assert box.uninstall("delete")["code"] == "ok"
    assert module.fast is wrapped and registry[key] is wrapped.fn
    assert box.check("value", 4)["details"]["output"] == 14
    assert box.uninstall()["code"] == "ok"
    assert not registry and not wrapped.fn.pre_run_hooks and not wrapped.cache


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_construction_with_an_in_place_global_change_requires_respawn(setup, raises, nested):
    module, _, endpoint, box = setup
    pending = module.PENDING
    target = [] if nested else pending
    if nested:
        pending.append({"target": target, "cycle": pending})

    def mutate():
        target.append("side effect")
        if raises:
            raise RuntimeError("construction failed")
        return None

    module.mutate = mutate
    candidate = patch(box, module.__name__, BASE + "\nCANDIDATE = mutate()\n")
    endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert target == [] and "CANDIDATE" not in vars(module)
    assert box.install(candidate)["code"] == "in_doubt"
    assert module.PENDING is pending and target == ["side effect"] and box.isolated
    assert box.uninstall()["code"] == "in_doubt"


@pytest.mark.parametrize("presorted", [False, True])
def test_failed_construction_that_reorders_a_live_dict_requires_respawn(setup, presorted):
    module, _, _, box = setup
    columns = {"height": 2, "width": 1} if presorted else {"width": 1, "height": 2}
    module.COLUMNS = columns
    before = list(columns)

    def sort_then_fail():
        ordered = dict(sorted(columns.items()))
        columns.clear()
        columns.update(ordered)
        return 1 // 0

    module.sort_then_fail = sort_then_fail
    result = box.install(patch(box, module.__name__, BASE + "\nCANDIDATE = sort_then_fail()\n"))
    assert module.COLUMNS is columns and "CANDIDATE" not in vars(module)
    if presorted:
        assert result["code"] == "rolled_back" and not box.isolated and list(columns) == before
    else:
        assert result["code"] == "in_doubt" and box.isolated
        assert list(columns) == ["height", "width"]


@pytest.mark.parametrize("held", ["global", "container", "attribute"])
def test_failed_construction_that_mutates_a_live_object_requires_respawn(setup, held):
    module, _, _, box = setup

    class Opaque:
        def __init__(self):
            self.value = 0

    opaque = Opaque()
    if held == "global":
        module.opaque = opaque
    elif held == "container":
        module.HOLDERS = {"opaque": [opaque]}
    else:
        module.holder = Opaque()
        module.holder.inner = opaque

    def mutate_then_fail():
        opaque.value = 42
        raise RuntimeError("construction failed")

    module.mutate_then_fail = mutate_then_fail
    result = box.install(patch(box, module.__name__, BASE + "\nCANDIDATE = mutate_then_fail()\n"))
    assert result["code"] == "in_doubt" and box.isolated and opaque.value == 42


def test_failed_construction_that_replaces_a_live_object_dict_requires_respawn(setup):
    module, _, _, box = setup

    class Opaque:
        def __init__(self):
            self.value = 0

    module.opaque = opaque = Opaque()

    def replace_then_fail():
        opaque.__dict__ = {"value": 0}
        raise RuntimeError("construction failed")

    module.replace_then_fail = replace_then_fail
    result = box.install(patch(box, module.__name__, BASE + "\nCANDIDATE = replace_then_fail()\n"))
    assert result["code"] == "in_doubt" and box.isolated and opaque.value == 0


def test_checkpoint_sampling_runs_no_metaclass_hooks(setup):
    module, _, _, box = setup
    reads = []

    class Recording(type):
        def __getattribute__(cls, name):
            if name in ("__mro__", "__dict__"):
                reads.append(name)
            return super().__getattribute__(name)

        def __eq__(cls, other):
            reads.append("__eq__")
            return super().__eq__(other)

        def __hash__(cls):
            reads.append("__hash__")
            return super().__hash__()

    class Config(metaclass=Recording):
        def __init__(self):
            self.size = 1

    module.CONFIG = Config()
    reads.clear()
    result = box.install(patch(box, module.__name__, BASE + "\nUNRELATED = 7\n"))
    assert result["code"] == "ok" and module.UNRELATED == 7 and reads == []


def test_successful_construction_that_changes_a_live_object_requires_respawn(setup):
    module, _, _, box = setup

    class Opaque:
        def __init__(self):
            self.value = 0

    module.opaque = opaque = Opaque()

    def mutate():
        opaque.value = 42
        return 1

    module.mutate = mutate
    result = box.install(patch(box, module.__name__, BASE + "\nCANDIDATE = mutate()\n"))
    assert result["code"] == "in_doubt" and box.isolated


@pytest.mark.parametrize("conflict", [None, "before", "after", "replaced_dict", "reordered"])
def test_commit_verifies_journaled_live_bindings(setup, monkeypatch, conflict):
    module, _, _, box = setup

    class Opaque:
        pass

    module.opaque = opaque = Opaque()
    first, intermediate, final = [], [], []
    opaque.value = first
    opaque.tail = None
    original_apply = ManagedModule.apply

    def apply(self, plan, source, journal, run):
        original_apply(self, plan, source, journal, run)
        if conflict == "before":
            opaque.value = []
        journal.attr(opaque, "value", intermediate)
        journal.mapping(vars(opaque), "value", final)
        if conflict == "after":
            opaque.value = []  # Equal by value, but not the journal's final object.
        if conflict == "replaced_dict":
            opaque.__dict__ = vars(opaque).copy()
        if conflict == "reordered":
            opaque.value = vars(opaque).pop("value")

    monkeypatch.setattr(ManagedModule, "apply", apply)
    result = box.install(patch(box, module.__name__, BASE + "\nCANDIDATE = 1\n"))
    if conflict is None:
        assert result["code"] == "ok" and not box.isolated and opaque.value is final
    else:
        assert result["code"] == "in_doubt" and box.isolated


def test_verify_live_retains_the_jit_snapshot_exemption():
    class Opaque:
        pass

    owned, ordinary = Opaque(), Opaque()
    owned.value = ordinary.value = 0
    instances = [(obj, vars(obj), vars(obj).copy()) for obj in (owned, ordinary)]
    snapshot = JitSnapshot(owned, None, (), ((owned, vars(owned).copy()),), ())
    journal = Journal()
    journal.change(lambda: snapshot, lambda _: None, lambda: setattr(owned, "value", 1))
    journal.verify_live((), instances, JitSnapshot)

    ordinary.value = 1
    with pytest.raises(BoxError, match="live object attributes"):
        journal.verify_live((), instances, JitSnapshot)


def test_failed_construction_that_leaves_a_live_object_unchanged_rolls_back(setup):
    module, _, _, box = setup

    class Opaque:
        def __init__(self):
            self.value = 0

    module.opaque = opaque = Opaque()

    def touch_then_fail():
        opaque.value = 42
        opaque.value = 0
        raise RuntimeError("construction failed")

    module.touch_then_fail = touch_then_fail
    result = box.install(patch(box, module.__name__, BASE + "\nCANDIDATE = touch_then_fail()\n"))
    assert result["code"] == "rolled_back" and not box.isolated and opaque.value == 0
    assert box.install(patch(box, module.__name__, BASE.replace("G = 2", "G = 5")))["code"] == "ok"


def test_failed_cold_import_reverses_loaded_parent_package(setup):
    module, _, endpoint, box = setup
    package = Path(module.__file__).parent / "cold_package"
    package.mkdir()
    (package / "__init__.py").write_text("LOADED = True\n", encoding="utf-8")
    expected = module.__package__ + ".cold_package"
    endpoint.log.allowed_import = {expected + ".absent"}.__contains__

    candidate = patch(box, module.__name__, "from .cold_package.absent import VALUE\n" + BASE)
    endpoint.preflight_mutation(command(box, "install", candidate.payload()))
    assert expected not in sys.modules
    assert box.install(candidate)["code"] == "rolled_back"
    assert expected not in sys.modules and "cold_package" not in vars(
        sys.modules[module.__package__]
    )


def test_native_declarations_see_earlier_function_updates(setup):
    module, _, _, box = setup
    original = module.value
    original_code = original.__code__
    original_method_defaults = module.Model.measure.__defaults__
    source = BASE.replace("return x + G", "return x + G + 10").replace(
        "scale=DEFAULT", "scale=value()"
    )
    source += (
        "\nSNAPSHOT = value()\nMETHOD_SNAPSHOT = Model().measure()\n"
        "\ndef snapshot(x=value()):\n    return x\n"
    )
    cold = {}
    exec(compile(source, "<cold candidate>", "exec"), cold)

    failed = patch(box, module.__name__, source + "\nBROKEN = 1 / 0\n")
    assert box.install(failed)["code"] == "rolled_back"
    assert original() == 3 and original.__code__ is original_code
    assert module.Model.measure.__defaults__ is original_method_defaults
    assert {"SNAPSHOT", "METHOD_SNAPSHOT", "snapshot"}.isdisjoint(vars(module))

    assert box.install(patch(box, module.__name__, source))["code"] == "ok"
    assert module.value is original and module.value() == cold["value"]() == 13
    assert module.SNAPSHOT == cold["SNAPSHOT"] == 13
    assert module.snapshot() == cold["snapshot"]() == 13
    assert module.Model().measure() == module.METHOD_SNAPSHOT == cold["METHOD_SNAPSHOT"] == 15
    assert module.Model.measure.__doc__ is cold["Model"].measure.__doc__ is None

    assert box.uninstall()["code"] == "ok"
    assert original() == 3 and original.__code__ is original_code
    assert module.Model.measure.__defaults__ is original_method_defaults
    assert {"SNAPSHOT", "METHOD_SNAPSHOT", "snapshot"}.isdisjoint(vars(module))


@pytest.mark.parametrize(("fallback", "escape"), [(True, True), (False, False), (False, True)])
@pytest.mark.parametrize("binding", ["constant", "default"])
def test_undo_checks_nested_functions_created_by_declarations(setup, fallback, escape, binding):
    module, _, _, box = setup
    baseline = (
        BASE + "\ndef factory(base):\n    def inner():\n        return base\n    return inner\n"
    )
    assert box.install(patch(box, module.__name__, baseline, name="baseline"))["code"] == "ok"
    declaration = (
        "CALLBACK = factory(7)\n"
        if binding == "constant"
        else "def CALLBACK(callback=factory(7)):\n    return callback()\n"
    )
    candidate = baseline.replace("return base", "return 2 * base") + "\n" + declaration
    if not fallback:
        candidate = candidate.replace("inner", "replacement")
    failed = patch(box, module.__name__, candidate + "\nBROKEN = 1 / 0\n")
    assert box.install(failed)["code"] == "rolled_back"
    assert "CALLBACK" not in vars(module)
    assert box.install(patch(box, module.__name__, candidate, name="candidate"))["code"] == "ok"
    assert module.CALLBACK() == 14
    escaped = None
    if escape:
        escaped = module.CALLBACK if binding == "constant" else module.CALLBACK.__defaults__

    result = box.uninstall("candidate")
    if escape and not fallback:
        assert result["code"] == "in_doubt" and box.isolated
    else:
        assert result["code"] == "ok" and "CALLBACK" not in vars(module)
        if escaped is not None:
            callback = escaped if binding == "constant" else escaped[0]
            assert callback() == 7


@pytest.mark.parametrize("later", ["delete", "rebind", "alias", "wrap", "migrate"])
@pytest.mark.parametrize("escape", [False, True])
def test_stacked_uninstall_checks_declaration_callback_escape(setup, later, escape):
    module, _, _, box = setup
    baseline = (
        BASE + "\ndef factory(base):\n    def inner():\n        return base\n    return inner\n"
    )
    assert box.install(patch(box, module.__name__, baseline, name="baseline"))["code"] == "ok"
    candidate = baseline.replace("inner", "replacement") + "\nCALLBACK = factory(7)\n"
    assert box.install(patch(box, module.__name__, candidate, name="candidate"))["code"] == "ok"

    class Holder:
        pass

    retained = Holder()
    if escape and later != "wrap":
        retained.callback = module.CALLBACK
    if later == "delete":
        updated = candidate.replace("CALLBACK = factory(7)\n", "")
    elif later == "rebind":
        updated = candidate.replace("CALLBACK = factory(7)", "CALLBACK = 42")
    elif later == "alias":
        updated = candidate + "ALIAS = CALLBACK\n"
    elif later == "wrap":
        updated = candidate + "ALIAS = ((CALLBACK,),)\n"
    else:
        updated = candidate.replace("return base", "return 2 * base")
    assert box.install(patch(box, module.__name__, updated, name="later"))["code"] == "ok"

    if escape and later == "wrap":
        retained.callback = module.ALIAS
    result = box.uninstall("candidate")
    if escape:
        assert retained.callback is not None and result["code"] == "in_doubt" and box.isolated
    else:
        assert result["code"] == "ok"
        assert "CALLBACK" not in vars(module) and "ALIAS" not in vars(module)
        assert module.factory(7)() == 7


def test_failed_construction_requires_verified_profile_state_restore(setup):
    module, state, _, box = setup
    state.restore = lambda _: None

    def mutate():
        state.requests = 37
        raise RuntimeError("construction failed")

    module.mutate = mutate
    candidate = patch(box, module.__name__, BASE + "\nCANDIDATE = mutate()\n")
    assert box.install(candidate)["code"] == "in_doubt"
    assert state.requests == 37 and "CANDIDATE" not in vars(module) and box.isolated


def test_uninstall_isolates_on_an_in_place_mutation_after_a_successful_install(setup):
    module, _, _, box = setup
    nested = []
    container = module.PENDING
    container.append({"nested": nested})

    class Watched(type):
        def __delattr__(cls, name):
            if name == "added":
                nested.append("untracked teardown effect")
            super().__delattr__(name)

    module.Watched = Watched
    baseline = BASE + "\nclass Target(metaclass=Watched):\n    pass\n"
    assert box.install(patch(box, module.__name__, baseline, name="baseline"))["code"] == "ok"
    source = baseline + "\n    def added(self):\n        return 7\n"
    assert box.install(patch(box, module.__name__, source, name="candidate"))["code"] == "ok"
    assert module.Target().added() == 7 and nested == []

    assert box.uninstall("candidate")["code"] == "in_doubt"
    assert module.PENDING is container and nested == ["untracked teardown effect"]
    assert box.isolated


@pytest.mark.parametrize(("fallback", "escape"), [(True, True), (False, False), (False, True)])
def test_uninstall_checks_closure_held_through_a_declaration_container(setup, fallback, escape):
    module, _, _, box = setup
    baseline = (
        BASE + "\ndef factory(base):\n    def inner():\n        return base\n    return inner\n"
    )
    assert box.install(patch(box, module.__name__, baseline, name="baseline"))["code"] == "ok"
    candidate = baseline.replace("return base", "return 2 * base")
    candidate += "\nCALLBACKS = (factory(7),)\n\ndef call_snapshot():\n    return CALLBACKS[0]()\n"
    if not fallback:
        candidate = candidate.replace("inner", "replacement")
    assert box.install(patch(box, module.__name__, candidate, name="candidate"))["code"] == "ok"
    assert module.call_snapshot() == 14
    kept = module.CALLBACKS if escape else None

    result = box.uninstall("candidate")
    if escape and not fallback:
        assert result["code"] == "in_doubt" and box.isolated
    else:
        assert result["code"] == "ok" and "CALLBACKS" not in vars(module)
        if kept is not None:
            assert kept[0]() == 7


@pytest.mark.parametrize("action", ["edit", "create"])
def test_construction_time_closures_migrate_validate_and_isolate_on_escape(setup, action):
    module, _, _, box = setup
    creating = action == "create"
    target_name = f"{module.__package__}.created_closures" if creating else module.__name__
    prefix = "" if creating else BASE + "\n"
    p1_src = (
        prefix
        + "def factory(base):\n"
        + "    def inner(scale=2):\n"
        + "        return base * scale\n"
        + "    return inner\n\n"
        + "def outer(a):\n"
        + "    def mid(b):\n"
        + "        def leaf(c=1):\n"
        + "            return a + b + c\n"
        + "        return leaf\n"
        + "    return mid\n\n"
        + "CALLBACK = factory(3)\n"
        + "HANDLERS = [factory(4)]\n"
        + "def run_default(cb=factory(5)):\n"
        + "    return cb()\n"
        + "MID = outer(10)\n"
        + "LEAF = MID(20)\n"
    )
    assert box.install(patch(box, target_name, p1_src, name="p1", create=creating))["code"] == "ok"

    p2_src = p1_src.replace("return base * scale", "return base * scale + 1").replace(
        "return a + b + c", "return a + b + c + 1000"
    )
    assert box.install(patch(box, target_name, p2_src, name="p2"))["code"] == "ok"

    target_mod = sys.modules[target_name]
    assert target_mod.CALLBACK() == 7 and target_mod.factory(3)() == 7
    assert target_mod.HANDLERS[0]() == 9 and target_mod.run_default() == 11
    assert target_mod.LEAF() == 1031 and target_mod.MID(20)() == 1031

    bad_inner = p2_src.replace("inner(scale=2)", "inner(scale=3)")
    assert box.install(patch(box, target_name, bad_inner, name="bad-inner"))["code"] == (
        "restart_required"
    )
    bad_leaf = p2_src.replace("leaf(c=1)", "leaf(c=2)")
    assert box.install(patch(box, target_name, bad_leaf, name="bad-leaf"))["code"] == (
        "restart_required"
    )

    del target_mod
    assert box.uninstall("p1")["code"] == "ok" and not box.isolated
    if creating:
        assert target_name not in sys.modules
    else:
        assert {"CALLBACK", "HANDLERS", "LEAF"}.isdisjoint(vars(module))

    assert (
        box.install(patch(box, target_name, p1_src, name="p1-esc", create=creating))["code"] == "ok"
    )
    escaped = sys.modules[target_name].CALLBACK
    assert box.uninstall("p1-esc")["code"] == "in_doubt" and box.isolated
    assert escaped() == 6


@pytest.mark.parametrize("action", ["edit", "create"])
def test_construction_time_closures_partial_uninstall_restores_previous_patch(setup, action):
    module, _, _, box = setup
    creating = action == "create"
    target_name = f"{module.__package__}.partial_closures" if creating else module.__name__
    prefix = "" if creating else BASE + "\n"
    p1_src = (
        prefix
        + "def factory(base):\n"
        + "    def inner(scale=2):\n"
        + "        return base * scale\n"
        + "    return inner\n\n"
        + "def outer(a):\n"
        + "    def mid(b):\n"
        + "        def leaf(c=1):\n"
        + "            return a + b + c\n"
        + "        return leaf\n"
        + "    return mid\n\n"
        + "CALLBACK = factory(3)\n"
        + "HANDLERS = [factory(4)]\n"
        + "def run_default(cb=factory(5)):\n"
        + "    return cb()\n"
        + "MID = outer(10)\n"
        + "LEAF = MID(20)\n"
    )
    assert box.install(patch(box, target_name, p1_src, name="p1", create=creating))["code"] == "ok"
    target_mod = sys.modules[target_name]
    cb_id = id(target_mod.CALLBACK)
    handler_id = id(target_mod.HANDLERS[0])
    leaf_id = id(target_mod.LEAF)
    assert target_mod.CALLBACK() == 6 and target_mod.HANDLERS[0]() == 8
    assert target_mod.run_default() == 10 and target_mod.LEAF() == 31

    p2_src = p1_src.replace("return base * scale", "return base * scale + 1").replace(
        "return a + b + c", "return a + b + c + 1000"
    )
    assert box.install(patch(box, target_name, p2_src, name="p2"))["code"] == "ok"
    assert target_mod.CALLBACK() == 7 and target_mod.HANDLERS[0]() == 9
    assert target_mod.run_default() == 11 and target_mod.LEAF() == 1031

    partial = box.uninstall("p2")
    assert partial["code"] == "ok" and partial["details"]["patch_stack"] == ["p1"]
    assert not box.isolated
    assert id(target_mod.CALLBACK) == cb_id and target_mod.CALLBACK() == 6
    assert id(target_mod.HANDLERS[0]) == handler_id and target_mod.HANDLERS[0]() == 8
    assert target_mod.run_default() == 10
    assert id(target_mod.LEAF) == leaf_id and target_mod.LEAF() == 31
    assert target_mod.factory(3)() == 6 and target_mod.factory(5)() == 10
    assert target_mod.MID(20)() == 31 and target_mod.outer(10)(20)() == 31

    del target_mod
    assert box.uninstall("p1")["code"] == "ok" and not box.isolated
    if creating:
        assert target_name not in sys.modules
    else:
        assert {"CALLBACK", "HANDLERS", "LEAF"}.isdisjoint(vars(module))


@pytest.mark.parametrize("action", ["edit", "create"])
def test_failed_construction_leaking_new_closure_isolates(setup, action):
    module, _, _, box = setup
    creating = action == "create"
    target_name = f"{module.__package__}.failing_closures" if creating else module.__name__
    leaked = []
    module.sink = leaked.append

    header = "from .model import sink\n" if creating else BASE + "\n"
    body = (
        header
        + "def factory(base):\n"
        + "    def inner(scale=2):\n"
        + "        return base * scale\n"
        + "    return inner\n\n"
        + "CALLBACK = factory(3)\n"
    )
    clean_fail = patch(
        box, target_name, body + "BOOM = 1 / 0\n", name="clean-fail", create=creating
    )
    assert box.install(clean_fail)["code"] == "rolled_back" and not box.isolated
    if creating:
        assert target_name not in sys.modules
    else:
        assert "CALLBACK" not in vars(module)

    leak_fail = patch(
        box,
        target_name,
        body + "LEAKED = sink(CALLBACK)\nBOOM = 1 / 0\n",
        name="leak-fail",
        create=creating,
    )
    assert box.install(leak_fail)["code"] == "in_doubt" and box.isolated and len(leaked) == 1


def test_unloaded_package_from_import_enforces_allowed_import_policy(setup, tmp_path, monkeypatch):
    module, _, endpoint, box = setup
    suffix = uuid4().hex[:8]
    pkg = f"allowed_pkg_{suffix}"
    ns_pkg = f"ns_pkg_{suffix}"
    zip_pkg = f"zip_pkg_{suffix}"
    rel_pkg = f"{module.__package__}.rel_sub"
    marker = tmp_path / "import_executed.txt"
    touch_marker = (
        f"from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('executed', encoding='utf-8')\n"
    )

    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(touch_marker + "PUBLIC = 7\n", encoding="utf-8")
    (pkg_dir / "forbidden.py").write_text(touch_marker + "SECRET = 99\n", encoding="utf-8")
    sub_dir = pkg_dir / "sub"
    sub_dir.mkdir()
    (sub_dir / "__init__.py").write_text(touch_marker + "SUB_PUBLIC = 11\n", encoding="utf-8")
    (sub_dir / "forbidden.py").write_text(touch_marker + "SUB_SECRET = 88\n", encoding="utf-8")
    ns_sub_dir = pkg_dir / "ns_sub"
    ns_sub_dir.mkdir()
    (ns_sub_dir / "forbidden.py").write_text(
        touch_marker + "NS_SUB_SECRET = 77\n", encoding="utf-8"
    )

    ns_dir = tmp_path / ns_pkg
    ns_dir.mkdir()
    (ns_dir / "forbidden.py").write_text(touch_marker + "NS_SECRET = 66\n", encoding="utf-8")
    (ns_dir / "allowed_mod.py").write_text("NS_PUBLIC = 17\n", encoding="utf-8")

    archive = tmp_path / f"{zip_pkg}.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(f"{zip_pkg}/__init__.py", touch_marker + "ZIP_PUBLIC = 19\n")
        bundle.writestr(f"{zip_pkg}/forbidden.py", touch_marker + "ZIP_SECRET = 44\n")

    rel_dir = Path(module.__file__).parent / "rel_sub"
    rel_dir.mkdir()
    (rel_dir / "__init__.py").write_text(touch_marker + "REL_PUBLIC = 13\n", encoding="utf-8")
    (rel_dir / "forbidden.py").write_text(touch_marker + "REL_SECRET = 55\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(archive))
    monkeypatch.syspath_prepend(str(tmp_path))
    endpoint.log.allowed_import = {
        pkg,
        f"{pkg}.sub",
        f"{pkg}.ns_sub",
        ns_pkg,
        f"{ns_pkg}.allowed_mod",
        zip_pkg,
        rel_pkg,
    }.__contains__

    try:
        before_cache = dict(sys.path_importer_cache)
        denied_cases = [
            (f"from {pkg} import forbidden\n", (pkg, f"{pkg}.forbidden")),
            (f"from {pkg}.sub import forbidden\n", (pkg, f"{pkg}.sub", f"{pkg}.sub.forbidden")),
            (
                f"from {pkg}.ns_sub import forbidden\n",
                (pkg, f"{pkg}.ns_sub", f"{pkg}.ns_sub.forbidden"),
            ),
            (f"from {ns_pkg} import forbidden\n", (ns_pkg, f"{ns_pkg}.forbidden")),
            (f"from {zip_pkg} import forbidden\n", (zip_pkg, f"{zip_pkg}.forbidden")),
            ("from .rel_sub import forbidden\n", (rel_pkg, f"{rel_pkg}.forbidden")),
        ]
        for index, (stmt, unloaded) in enumerate(denied_cases):
            candidate = patch(box, module.__name__, stmt + BASE, name=f"deny-{index}")
            assert box.install(candidate)["code"] == "restart_required"
            assert all(mod_name not in sys.modules for mod_name in unloaded)
            assert not marker.exists()
        assert sys.path_importer_cache == before_cache

        ok_top = patch(
            box,
            module.__name__,
            f"from {pkg} import PUBLIC\n" + BASE.replace("return x + G", "return x + PUBLIC"),
            name="allow-top",
        )
        assert box.install(ok_top)["code"] == "ok" and module.value(1) == 8
        assert marker.exists()
        assert (
            box.uninstall()["code"] == "ok"
            and "PUBLIC" not in vars(module)
            and module.value(1) == 3
            and pkg in sys.modules
        )

        ok_sub = patch(
            box,
            module.__name__,
            f"from {pkg}.sub import SUB_PUBLIC\n"
            + BASE.replace("return x + G", "return x + SUB_PUBLIC"),
            name="allow-sub",
        )
        assert box.install(ok_sub)["code"] == "ok" and module.value(1) == 12
        assert (
            box.uninstall()["code"] == "ok"
            and "SUB_PUBLIC" not in vars(module)
            and module.value(1) == 3
            and f"{pkg}.sub" in sys.modules
        )

        ok_ns = patch(
            box,
            module.__name__,
            f"from {ns_pkg} import allowed_mod\n"
            + BASE.replace("return x + G", "return x + allowed_mod.NS_PUBLIC"),
            name="allow-ns",
        )
        assert box.install(ok_ns)["code"] == "ok" and module.value(1) == 18
        assert (
            box.uninstall()["code"] == "ok"
            and "allowed_mod" not in vars(module)
            and module.value(1) == 3
            and f"{ns_pkg}.allowed_mod" in sys.modules
        )

        ok_zip = patch(
            box,
            module.__name__,
            f"from {zip_pkg} import ZIP_PUBLIC\n"
            + BASE.replace("return x + G", "return x + ZIP_PUBLIC"),
            name="allow-zip",
        )
        assert box.install(ok_zip)["code"] == "ok" and module.value(1) == 20
        assert (
            box.uninstall()["code"] == "ok"
            and "ZIP_PUBLIC" not in vars(module)
            and module.value(1) == 3
            and zip_pkg in sys.modules
        )

        std_pkg, std_sub = next(
            pair
            for pair in (("wsgiref", "headers"), ("xmlrpc", "client"), ("pydoc_data", "topics"))
            if pair[0] not in sys.modules
        )
        ok_std = patch(
            box,
            module.__name__,
            f"from {std_pkg} import {std_sub}\n"
            + BASE.replace("return x + G", f"return x + int({std_sub} is not None)"),
            name="allow-stdlib",
        )
        assert box.install(ok_std)["code"] == "ok" and module.value(1) == 2
        assert (
            box.uninstall()["code"] == "ok"
            and std_sub not in vars(module)
            and module.value(1) == 3
            and f"{std_pkg}.{std_sub}" in sys.modules
        )
    finally:
        for key in list(sys.modules):
            if (
                key == pkg
                or key.startswith(f"{pkg}.")
                or key == ns_pkg
                or key.startswith(f"{ns_pkg}.")
                or key == zip_pkg
                or key.startswith(f"{zip_pkg}.")
                or key == rel_pkg
                or key.startswith(f"{rel_pkg}.")
            ):
                sys.modules.pop(key, None)
        sys.path_importer_cache.pop(str(archive), None)
        sys.path_importer_cache.pop(str(tmp_path), None)
        importlib.invalidate_caches()


def _make_imported_module_box(tmp_path, monkeypatch, source):
    name = "structural_import_" + uuid4().hex[:8]
    package = tmp_path / name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "model.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name + ".model")
    state = State()
    managed = ManagedModule(tmp_path, module, discover_targets(tmp_path, module))
    endpoint = Endpoint(
        Identity("cpu", "lease", "local", 0, "start"),
        {module.__name__: managed},
        {"value": module.value},
        state,
        create_module_policy=lambda key: package.joinpath(*key.split(".")[1:]).with_suffix(".py"),
    )
    box = Box(LocalLab(endpoint), timeout=4)

    def cleanup():
        box.close()
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]
        for filename in list(linecache.cache):
            if Path(filename).is_relative_to(package):
                linecache.cache.pop(filename)

    return module, managed, box, cleanup


_JIT_IMPORT = "from triton.fixture_exports import jit\n"
_MIXED_IMPORT = "from triton.fixture_exports import jit, language as tl\n"
_EARLY_JIT_READ = (
    "EARLY = (alias := jit)\n"
    "def helper():\n    return (jit := None)\n"
    "class Local:\n    value = (jit := None)\n"
)


@pytest.mark.parametrize(
    ("before", "after", "decorator", "source_drift"),
    [
        pytest.param(_JIT_IMPORT * 2, _JIT_IMPORT, "jit", False, id="deduplicate"),
        pytest.param(_JIT_IMPORT, _JIT_IMPORT * 2, "jit", False, id="repeat"),
        pytest.param(
            _MIXED_IMPORT + _EARLY_JIT_READ + _JIT_IMPORT,
            _MIXED_IMPORT + _EARLY_JIT_READ,
            "jit",
            False,
            id="deduplicate-overlap",
        ),
        pytest.param(
            _MIXED_IMPORT, _MIXED_IMPORT + _JIT_IMPORT, "jit", False, id="overlap"
        ),
        pytest.param(
            "import triton as tr\nimport math as ops\n",
            "import triton as tr, math as ops\n",
            "tr.jit",
            False,
            id="merge",
        ),
        pytest.param(
            "import triton.fixture_exports as tr, math as ops\n",
            "import triton.fixture_exports as tr\nimport math as ops\n",
            "tr.jit",
            False,
            id="split",
        ),
        pytest.param(_JIT_IMPORT * 2, _JIT_IMPORT, "jit", True, id="source-drift-repeat"),
        pytest.param(
            _MIXED_IMPORT + _JIT_IMPORT, _MIXED_IMPORT, "jit", True, id="source-drift-overlap"
        ),
    ],
)
def test_equivalent_imports_keep_live_bindings_and_kernel(
    tmp_path, monkeypatch, before, after, decorator, source_drift
):
    triton = ModuleType("triton")
    triton.jit = FakeJit
    triton.__path__ = []
    triton.fixture_exports = exports = ModuleType("triton.fixture_exports")
    exports.jit = FakeJit
    exports.language = object()
    monkeypatch.setitem(sys.modules, triton.__name__, triton)
    monkeypatch.setitem(sys.modules, exports.__name__, exports)
    base = before + BASE
    candidate = after + BASE.replace("return x + G", "return kernel_new.run(x)")
    candidate += f"\n@{decorator}\ndef kernel_new(x):\n    return x + 12\n"
    check_unstarted_edit(base, candidate)

    module, _, box, cleanup = _make_imported_module_box(tmp_path, monkeypatch, base)
    try:
        source = box.source(module.__name__)["details"]
        original = module.value
        namespace = vars(module)
        bindings = {name: namespace[name] for name in namespace.keys() & {"jit", "tl", "tr", "ops"}}
        candidate_patch = patch(box, module.__name__, candidate)
        imports, writes = [], []

        def trace_import(importer):
            def traced(name, *args, **kwargs):
                if name in ("triton", exports.__name__, "math"):
                    imports.append(name)
                return importer(name, *args, **kwargs)

            return traced

        write_mapping = Journal.mapping

        def trace_write(journal, mapping, name, value):
            if mapping is namespace and name in bindings:
                writes.append(name)
            return write_mapping(journal, mapping, name, value)

        monkeypatch.setattr(builtins, "__import__", trace_import(builtins.__import__))
        monkeypatch.setattr(importlib, "import_module", trace_import(importlib.import_module))
        monkeypatch.setattr(Journal, "mapping", trace_write)
        if source_drift:
            monkeypatch.setattr(exports, "jit", object())

        installed = box.install(candidate_patch)
        assert not imports and not writes
        assert all(namespace[name] is value for name, value in bindings.items())
        if source_drift:
            assert installed["code"] == "restart_required", installed
        else:
            assert installed["code"] == "ok", installed
            assert box.source(module.__name__)["details"]["source"] == candidate
            kernel = module.kernel_new
            assert kernel.starting_line_number == candidate.splitlines().index(f"@{decorator}") + 1
            result = box.check("value", 3)["details"]
            assert result["output"] == 15
            witness = result["witnesses"][f"{module.__name__}:kernel_new"]
            assert witness["triton_launches"] == witness["compiled_cache_entries"] == 1
            assert box.uninstall()["code"] == "ok"
            assert not kernel.pre_run_hooks and not kernel.device_caches
        restored = box.source(module.__name__)["details"]
        assert restored["source"] == base and restored["structure_hash"] == source["structure_hash"]
        assert not restored["patch_stack"]
        assert "kernel_new" not in namespace and module.value is original and original(3) == 5
        assert all(namespace[name] is value for name, value in bindings.items())
        assert not imports and not writes
    finally:
        cleanup()


@pytest.mark.parametrize(
    "middle",
    [
        pytest.param("bound = object()\n", id="constant"),
        pytest.param("def bound():\n    pass\n", id="function"),
        pytest.param("class bound:\n    pass\n", id="class"),
        pytest.param("from math import ceil as bound\n", id="import"),
        pytest.param("len(())\n", id="effect"),
    ],
)
def test_equivalent_imports_cannot_drop_an_effective_rebinding(tmp_path, monkeypatch, middle):
    first = "from math import sqrt as bound, floor\n"
    before = first + middle + "from math import sqrt as bound\n"
    _assert_import_edit_requires_restart(tmp_path, monkeypatch, before, first + middle)


@pytest.mark.parametrize(
    "middle",
    [
        pytest.param("default_transform = (transform := abs)\n", id="assignment"),
        pytest.param("default_transform: (transform := abs) = 0\n", id="annotation"),
        pytest.param("def helper(default=(transform := abs)):\n    pass\n", id="default"),
        pytest.param("class Example((transform := object)):\n    pass\n", id="base"),
        pytest.param(
            "class Example:\n    global transform\n    default = (transform := abs)\n",
            id="class-global",
        ),
    ],
)
def test_equivalent_imports_cannot_drop_a_named_expression_write(tmp_path, monkeypatch, middle):
    statement = "from math import sqrt as transform\n"
    before = statement + middle + statement
    _assert_import_edit_requires_restart(
        tmp_path, monkeypatch, before, statement + middle, return_expr="transform(x)"
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            "import sys, math\n",
            "import math\nimport sys\n",
            id="load-order",
        ),
        pytest.param(
            "from math import sqrt as bound\nEARLY = bound\nfrom math import sqrt as bound\n",
            "EARLY = bound\nfrom math import sqrt as bound\n",
            id="early-reader",
        ),
        pytest.param(
            "import math, sys\nlen(())\n",
            "import math\nlen(())\nimport sys\n",
            id="across-effect",
        ),
    ],
)
def test_equivalent_imports_preserve_first_binding_position(tmp_path, monkeypatch, before, after):
    _assert_import_edit_requires_restart(tmp_path, monkeypatch, before, after)


def _assert_import_edit_requires_restart(
    tmp_path, monkeypatch, before, after, *, return_expr="x + G + 1"
):
    base = before + BASE
    candidate = after + BASE.replace("return x + G", f"return {return_expr}")
    with pytest.raises(BoxError) as exc:
        check_unstarted_edit(base, candidate)
    assert exc.value.code == "restart_required"
    module, _, box, cleanup = _make_imported_module_box(tmp_path, monkeypatch, base)
    try:
        result = box.install(patch(box, module.__name__, candidate))
        assert result["code"] == "restart_required", result
        assert box.source(module.__name__)["details"]["source"] == base
        assert module.value(3) == 5
    finally:
        cleanup()


def test_equivalent_imports_leave_a_different_source_on_the_real_import_path(tmp_path, monkeypatch):
    cmath = importlib.import_module("cmath")
    unchanged = "import sys as retained\n"
    base = unchanged * 2 + "from math import sqrt as bound\n" + BASE
    candidate = unchanged + "from cmath import sqrt as bound\n" + BASE
    check_unstarted_edit(base, candidate)
    module, _, box, cleanup = _make_imported_module_box(tmp_path, monkeypatch, base)
    try:
        previous = module.bound
        assert box.install(patch(box, module.__name__, candidate))["code"] == "ok"
        assert module.bound is cmath.sqrt and module.retained is sys
        assert box.uninstall()["code"] == "ok"
        assert module.bound is previous and module.retained is sys
    finally:
        cleanup()


def test_unproved_import_regrouping_uses_the_original_import_plan(tmp_path, monkeypatch):
    base = "import math as bound\nimport sys\n" + BASE
    candidate = "import math as bound, sys\n" + BASE
    check_unstarted_edit(base, candidate)
    module, _, box, cleanup = _make_imported_module_box(tmp_path, monkeypatch, base)
    try:
        module.bound = previous = object()
        assert box.install(patch(box, module.__name__, candidate))["code"] == "ok"
        assert module.bound is sys.modules["math"]
        assert box.uninstall()["code"] == "ok"
        assert module.bound is previous
    finally:
        cleanup()


@pytest.mark.parametrize("slot", ["member", "source"])
def test_prepared_equivalent_imports_recheck_live_identity(setup, monkeypatch, slot):
    module, _, endpoint, box = setup
    dependency = ModuleType("proof_dependency")
    dependency.member = value = object()
    monkeypatch.setitem(sys.modules, dependency.__name__, dependency)
    statement = "from proof_dependency import member\n"
    assert box.install(patch(box, module.__name__, statement + BASE))["code"] == "ok"
    candidate = statement * 2 + BASE.replace("return x + G", "return x + G + 1")
    wire = command(box, "install", patch(box, module.__name__, candidate, name="next").payload())
    plan = endpoint.preflight_mutation(wire)
    if slot == "member":
        monkeypatch.setattr(dependency, "member", object())
    else:
        replacement = ModuleType(dependency.__name__)
        replacement.member = value
        monkeypatch.setitem(sys.modules, dependency.__name__, replacement)
    result = decode(endpoint.apply_prepared(wire, plan))
    assert result["code"] == "binding_mismatch", result
    assert result["phase"] == "rejected"
    assert module.member is value and module.value(3) == 5


def test_added_definitions_calling_imported_module_attrs_enroll_and_rollback(
    tmp_path, monkeypatch
):
    base = """\
from functools import wraps
import math


def preserve(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs) + 1.0

    return wrapper


def drop(_fn):
    def replacement(*_args, **_kwargs):
        return -1.0

    return replacement


def value(x=9.0):
    return math.sqrt(x)


class Model:
    def measure(self, x):
        return math.sqrt(x)
"""
    module, managed, box, cleanup = _make_imported_module_box(tmp_path, monkeypatch, base)
    try:
        baseline = box.source(module.__name__)["details"]
        assert module.value(9.0) == 3.0

        added = (
            base.replace(
                "    return math.sqrt(x)\n\n\nclass Model:",
                "    return (\n"
                "        scaled_root(x)\n"
                "        + wrapped_root(x)\n"
                "        + Model().norm_root((x, 4.0))\n"
                "        + NewHelper().eval(x)\n"
                "    )\n\n\n"
                "def scaled_root(x):\n"
                "    return math.sqrt(x) * 2.0\n\n\n"
                "@preserve\n"
                "def wrapped_root(x):\n"
                "    return math.sqrt(x)\n\n\n"
                "class NewHelper:\n"
                "    def eval(self, x):\n"
                "        return math.sqrt(x) + 0.5\n\n\n"
                "class Model:",
            )
            + "\n    def norm_root(self, xs):\n"
            "        if all(math.isfinite(v) for v in xs):\n"
            "            return math.sqrt(xs[0]) + math.sqrt(xs[1])\n"
            "        return 0.0\n"
        )
        assert box.install(patch(box, module.__name__, added, name="add-all"))["code"] == "ok"
        proof = box.check("value", 9.0)["details"]
        # scaled_root(9)=6, wrapped_root(9)=4, norm_root((9,4))=5, NewHelper().eval(9)=3.5
        assert proof["output"] == 18.5
        witnesses = proof["witnesses"]
        for target in ("value", "scaled_root", "wrapped_root", "Model.norm_root", "NewHelper.eval"):
            assert witnesses[f"{module.__name__}:{target}"]["calls"] >= 1

        # Follow-up edit on newly added top-level function and class method
        edited = added.replace("return math.sqrt(x) * 2.0", "return math.sqrt(x) * 3.0").replace(
            "return math.sqrt(xs[0]) + math.sqrt(xs[1])",
            "return math.sqrt(xs[0]) + math.sqrt(xs[1]) + 1.0",
        )
        assert box.install(patch(box, module.__name__, edited, name="edit-added"))["code"] == "ok"
        assert box.check("value", 9.0)["details"]["output"] == 22.5

        # A decorator that drops its source function must still fail closed.
        dropped = edited + "\n@drop\ndef broken_drop(x):\n    return math.sqrt(x)\n"
        rejected = box.install(patch(box, module.__name__, dropped, name="drop-fail"))
        assert rejected["code"] == "rolled_back"
        assert not box.isolated and "broken_drop" not in vars(module)
        assert box.check("value", 9.0)["details"]["output"] == 22.5

        assert box.uninstall("add-all")["code"] == "ok"
        assert (
            box.source(module.__name__)["details"]["structure_hash"] == baseline["structure_hash"]
        )
        assert "scaled_root" not in vars(module)
        assert "wrapped_root" not in vars(module)
        assert "NewHelper" not in vars(module)
        assert "norm_root" not in vars(module.Model)
        assert module.value(9.0) == 3.0
        assert "scaled_root" not in managed.bindings
    finally:
        cleanup()


def test_added_jit_kernel_calling_imported_module_attr_records_and_restores_registry(
    tmp_path, monkeypatch
):
    base = """\
import math


def value(x=9.0):
    return math.sqrt(x)
"""
    module, _, box, cleanup = _make_imported_module_box(tmp_path, monkeypatch, base)
    try:
        registry = {}
        runtime = ModuleType("triton.runtime.jit")
        runtime._triton_jit_function_registry = registry
        monkeypatch.setitem(sys.modules, runtime.__name__, runtime)

        def construct(*, debug):
            assert debug

            def decorator(fn):
                assert "__inferrsi_box_hit__" not in fn.__code__.co_names
                kernel = FakeJit(fn)
                registry[f"{fn.__module__}:{fn.__qualname__}"] = kernel
                return FakeTuner(kernel)

            return decorator

        def abort(_):
            raise RuntimeError("outer decorator failed")

        module.construct = construct
        module.abort = abort

        definition = "\n@construct(debug=True)\ndef fast_root(x):\n    return math.sqrt(x) + 1.0\n"
        caller = base.replace("return math.sqrt(x)", "return fast_root.run(x)")
        partial = definition.replace("@construct", "@abort\n@construct")
        assert box.install(patch(box, module.__name__, caller + partial))["code"] == "rolled_back"
        assert not box.isolated and not registry and "fast_root" not in vars(module)

        failed = patch(box, module.__name__, caller + definition + "\nBROKEN = 1 / 0\n")
        assert box.install(failed)["code"] == "rolled_back"
        assert not box.isolated and not registry and "fast_root" not in vars(module)

        assert box.install(patch(box, module.__name__, caller + definition))["code"] == "ok"
        key = f"{module.__name__}:fast_root"
        assert registry[key] is module.fast_root.fn
        proof = box.check("value", 9.0)["details"]
        assert proof["output"] == 4.0 and proof["witnesses"][key]["triton_launches"] == 1

        assert box.uninstall()["code"] == "ok"
        assert not registry and "fast_root" not in vars(module) and module.value(9.0) == 3.0
    finally:
        cleanup()


def test_enroll_and_jit_record_registrations_use_constructed_code_over_canonical(
    tmp_path, monkeypatch
):
    """Version-independent check (Python 3.10/3.11/3.12) that constructed != canonical works."""
    base = """\
import math


def value(x=9.0):
    return math.sqrt(x)
"""
    module, managed, _, cleanup = _make_imported_module_box(tmp_path, monkeypatch, base)
    try:
        added_src = (
            base.replace("return math.sqrt(x)", "return added(x)")
            + "\ndef added(x):\n    return math.sqrt(x) + 2.0\n"
        )
        spec = PatchSpec(
            "check-constructed",
            module.__name__,
            "cpu",
            0,
            source_hash(base),
            (),
            added_src,
        )
        plan = managed.prepare(spec)
        assert plan.codes["value"].constructed is None
        assert plan.additions["added"].constructed is not None

        # Synthetic divergence where constructed != canonical on every Python version.
        namespace = vars(module)
        exec("def synth(x):\n    return x + 1\n", namespace)
        exec("def other(x):\n    return x + 2\n", namespace)
        exec("def live_fn(x):\n    return x + 3\n", namespace)
        synth_fn = namespace["synth"]
        other_code = namespace["other"].__code__
        live_code = namespace["live_fn"].__code__
        actual_code = synth_fn.__code__
        assert actual_code != other_code

        compiled = CompiledCode(
            canonical=other_code,
            live=live_code,
            constructed=actual_code,
        )
        journal = Journal()
        managed._enroll("synth", compiled, journal)
        assert synth_fn.__code__ is live_code
        assert managed.bindings["synth"].canonical_code is other_code
        assert managed.bindings["synth"].live_code is live_code
        journal.undo_to(0)
        assert synth_fn.__code__ is actual_code
        assert "synth" not in managed.bindings

        # Mismatched code still fails closed with restart_required.
        namespace["unrelated"] = namespace["other"]
        with pytest.raises(BoxError) as exc_info:
            managed._enroll("unrelated", compiled, Journal())
        assert exc_info.value.code == "restart_required"
        assert "decorator did not retain its source function" in str(exc_info.value)

        # jit.record_registrations journals rollback entries matching constructed != canonical.
        kernel = SimpleNamespace(fn=synth_fn)
        stray_kernel = SimpleNamespace(fn=namespace["other"])
        key = f"{module.__name__}:synth"
        stray_key = f"{module.__name__}:unrelated"
        registry = {key: kernel, stray_key: stray_kernel}
        jit_journal = Journal()
        record_registrations(
            jit_journal,
            registry,
            {},
            namespace,
            {"synth": compiled, "unrelated": compiled},
        )
        jit_journal.undo_to(0)
        assert key not in registry
        assert registry[stray_key] is stray_kernel
    finally:
        cleanup()


def test_default_external_runtime_imports_match_rsipod(setup, tmp_path, monkeypatch):
    """Default TransactionLog permits external runtime imports without unloading on uninstall."""
    module, _, endpoint, box = setup
    assert endpoint.log.allowed_import is None

    suffix = uuid4().hex[:8]
    local_pkg = f"ext_local_ops_{suffix}"
    local_mod = f"{local_pkg}.ops.attention.lightning_indexer_v2"
    local_dir = tmp_path / local_pkg / "ops" / "attention"
    local_dir.mkdir(parents=True)
    for rel in (tmp_path / local_pkg, tmp_path / local_pkg / "ops", local_dir):
        (rel / "__init__.py").write_text("", encoding="utf-8")
    (local_dir / "lightning_indexer_v2.py").write_text(
        "def lightning_indexer(x):\n    return x * 10 + 1\n", encoding="utf-8"
    )

    once_pkg = f"ext_once_ops_{suffix}"
    once_dir = tmp_path / once_pkg
    once_dir.mkdir()
    counter_file = tmp_path / f"init_count_{suffix}.txt"
    (once_dir / "_lazy.py").write_text("BONUS = 5\n", encoding="utf-8")
    (once_dir / "__init__.py").write_text(
        "import importlib\n"
        "import sys\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        f"_COUNTER = Path({str(counter_file)!r})\n"
        "if _COUNTER.exists():\n"
        "    raise RuntimeError('external extension imported twice')\n"
        "_COUNTER.write_text('1', encoding='utf-8')\n"
        "def _ext_kernel(x):\n"
        "    return x\n"
        "_rt = sys.modules.get('triton.runtime.jit')\n"
        "if _rt is not None:\n"
        "    _rt._triton_jit_function_registry[f'{__name__}:_ext_kernel'] = SimpleNamespace(\n"
        "        fn=_ext_kernel\n"
        "    )\n"
        "def run_op(x):\n"
        "    lazy = importlib.import_module(f'{__name__}._lazy')\n"
        "    return x + lazy.BONUS\n",
        encoding="utf-8",
    )

    registry = {}
    runtime = ModuleType("triton.runtime.jit")
    runtime._triton_jit_function_registry = registry
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        # 1) Function-local import of an unloaded external package (cand-b8 pattern).
        local_src = (
            BASE.replace("return x + G", "return _call_ext(x)")
            + f"\ndef _call_ext(x):\n"
            f"    from {local_mod} import lightning_indexer\n"
            f"    return lightning_indexer(x)\n"
        )
        local_patch = patch(box, module.__name__, local_src, name="local-ext")
        endpoint.preflight_mutation(command(box, "install", local_patch.payload()))
        assert local_pkg not in sys.modules
        assert box.install(local_patch)["code"] == "ok"
        assert local_mod not in sys.modules  # Not imported until called.
        assert module.value(2) == 21
        assert local_mod in sys.modules
        assert box.uninstall()["code"] == "ok"
        assert "_call_ext" not in vars(module) and module.value(2) == 4
        assert local_mod in sys.modules
        reinstall = patch(box, module.__name__, local_src, name="local-ext-2")
        assert box.install(reinstall)["code"] == "ok"
        assert module.value(2) == 21
        assert box.uninstall()["code"] == "ok"

        # 2) Top-level import of an import-once external package with Triton registry + lazy submod.
        top_src = (
            f"from {once_pkg} import run_op\n"
            + BASE.replace("return x + G", "return run_op(x)")
        )
        top_patch = patch(box, module.__name__, top_src, name="top-ext-1")
        endpoint.preflight_mutation(command(box, "install", top_patch.payload()))
        assert not counter_file.exists() and once_pkg not in sys.modules
        assert box.install(top_patch)["code"] == "ok"
        assert counter_file.read_text(encoding="utf-8") == "1"
        assert f"{once_pkg}:_ext_kernel" in registry
        assert module.value(3) == 8  # Triggers lazy submodule import during execution.
        assert f"{once_pkg}._lazy" in sys.modules
        assert box.uninstall()["code"] == "ok"
        assert "run_op" not in vars(module) and module.value(3) == 5
        assert once_pkg in sys.modules and f"{once_pkg}:_ext_kernel" in registry

        # Re-installing a second candidate importing the same external package does NOT re-run init,
        # while a local Triton kernel added in the patched module is still cleaned up on uninstall.
        def register_local(fn):
            registry[f"{module.__name__}:{fn.__name__}"] = SimpleNamespace(fn=fn)
            return fn

        module.register_local = register_local
        top_src_2 = (
            top_src
            + "\n@register_local\ndef local_kernel(x):\n    return x + 1\n"
        )
        assert box.install(patch(box, module.__name__, top_src_2, name="top-ext-2"))["code"] == "ok"
        assert f"{module.__name__}:local_kernel" in registry
        assert module.value(4) == 9
        assert box.uninstall()["code"] == "ok"
        assert f"{module.__name__}:local_kernel" not in registry
        assert f"{once_pkg}:_ext_kernel" in registry
        assert "run_op" not in vars(module) and "local_kernel" not in vars(module)

        # 3) Failed install touching only already-loaded imports still rolls back cleanly.
        loaded_fail = patch(
            box,
            module.__name__,
            f"from {once_pkg} import run_op\n" + BASE + "\nBROKEN = 1 / 0\n",
            name="loaded-import-fail",
        )
        assert box.install(loaded_fail)["code"] == "rolled_back"
        assert not box.isolated and "run_op" not in vars(module)
        followup = patch(box, module.__name__, BASE.replace("G = 2", "G = 6"))
        assert box.install(followup)["code"] == "ok"
        assert module.value(1) == 7
        assert box.uninstall()["code"] == "ok"

        # 4) Out-of-package relative imports still fail preflight under default mode.
        bad_rel = patch(
            box, module.__name__, "from ....nope import missing\n" + BASE, name="bad-rel"
        )
        assert box.install(bad_rel)["code"] == "restart_required"
        assert not box.isolated

        # 5) Failed install attempting an unrestricted cold import fails closed to in_doubt.
        missing_patch = patch(
            box, module.__name__, f"import nonexistent_pkg_{suffix}\n" + BASE, name="missing-ext"
        )
        endpoint.preflight_mutation(command(box, "install", missing_patch.payload()))
        assert box.install(missing_patch)["code"] == "in_doubt"
        assert box.isolated
    finally:
        for key in list(sys.modules):
            if (
                key == local_pkg
                or key.startswith(f"{local_pkg}.")
                or key == once_pkg
                or key.startswith(f"{once_pkg}.")
            ):
                sys.modules.pop(key, None)


def test_pep420_namespace_and_forged_spec_rollback_behavior(setup, tmp_path, monkeypatch):
    """PEP 420 namespaces commit cleanly and roll back under explicit policy; forged specs fail."""
    from importlib.abc import MetaPathFinder
    from importlib.machinery import ModuleSpec

    module, _, endpoint, box = setup
    suffix = uuid4().hex[:8]
    fs_ns = f"fs_ns_{suffix}"
    fs_ns_dir = tmp_path / fs_ns
    fs_ns_dir.mkdir()
    (fs_ns_dir / "present.py").write_text("VAL = 11\n", encoding="utf-8")

    # Custom finder returning a PEP 451 namespace spec with loader=None, origin=None.
    custom_ns = f"loaderless_ns_{suffix}"
    custom_ns_dir = tmp_path / custom_ns
    custom_ns_dir.mkdir()
    (custom_ns_dir / "item.py").write_text("VAL = 5\n", encoding="utf-8")

    class _LoaderlessNamespaceFinder(MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == custom_ns:
                spec = ModuleSpec(fullname, None, is_package=True)
                spec.submodule_search_locations = [str(custom_ns_dir)]
                return spec
            return None

    finder = _LoaderlessNamespaceFinder()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    try:
        # Explicit opt-in allowed_import policy still rolls back failed PEP 420 imports cleanly.
        endpoint.log.allowed_import = lambda name: name == fs_ns or name.startswith(f"{fs_ns}.")
        fs_fail = patch(box, module.__name__, f"from {fs_ns}.absent import X\n" + BASE, name="ns1")
        assert box.install(fs_fail)["code"] == "rolled_back"
        assert not box.isolated and fs_ns not in sys.modules
        endpoint.log.allowed_import = None

        # Successful PEP 420 & loaderless namespace installs commit and remain loaded on uninstall.
        fs_ok = patch(
            box,
            module.__name__,
            f"from {fs_ns} import present\nfrom {custom_ns} import item\n"
            + BASE.replace("return x + G", "return x + present.VAL + item.VAL"),
            name="ns2",
        )
        assert box.install(fs_ok)["code"] == "ok" and module.value(1) == 17
        assert box.uninstall()["code"] == "ok"
        assert "present" not in vars(module) and "item" not in vars(module)
        assert module.value(1) == 3
        assert fs_ns in sys.modules and f"{fs_ns}.present" in sys.modules
        assert custom_ns in sys.modules and f"{custom_ns}.item" in sys.modules

        # Forged sys.modules entry with loader=None and non-None origin isolates even on success.
        forged_name = f"forged_mod_{suffix}"

        def inject_forged():
            mod = ModuleType(forged_name)
            mod.__spec__ = ModuleSpec(forged_name, None, origin="forged.py", is_package=True)
            sys.modules[forged_name] = mod
            return 1

        module.inject_forged = inject_forged
        forged_patch = patch(
            box,
            module.__name__,
            f"from {fs_ns} import present\n" + BASE + "\nOK = inject_forged()\n",
            name="forged",
        )
        assert box.install(forged_patch)["code"] == "in_doubt" and box.isolated
    finally:
        for key in list(sys.modules):
            if (
                key == fs_ns
                or key.startswith(f"{fs_ns}.")
                or key == custom_ns
                or key.startswith(f"{custom_ns}.")
                or key == f"forged_mod_{suffix}"
            ):
                sys.modules.pop(key, None)


def test_native_extension_import_commits_cleanly_and_isolates_on_failed_install(
    setup, monkeypatch
):
    """Committed ExtensionFileLoader imports stay loaded; failed installs after them isolate."""
    from importlib.abc import MetaPathFinder
    from importlib.machinery import ExtensionFileLoader, ModuleSpec

    suffix = uuid4().hex[:8]
    ok_ext = f"fake_ext_ok_{suffix}"
    fail_ext = f"fake_ext_fail_{suffix}"
    loads = {ok_ext: 0, fail_ext: 0}

    class _FakeExtLoader(ExtensionFileLoader):
        def create_module(self, spec):
            return None

        def exec_module(self, mod):
            loads[mod.__name__] += 1
            if loads[mod.__name__] > 1:
                raise RuntimeError("native extension initialized twice")
            mod.OFFSET = 9

    class _FakeExtFinder(MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname in loads:
                return ModuleSpec(fullname, _FakeExtLoader(fullname, f"{fullname}.so"))
            return None

    monkeypatch.setattr(sys, "meta_path", [_FakeExtFinder(), *sys.meta_path])
    meta_path_before = list(sys.meta_path)
    module, _, _, box = setup
    try:
        # 1) Committed install + uninstall + reinstall keeps the native extension in sys.modules
        # and leaves its original ExtensionFileLoader and sys.meta_path intact.
        ok_src = (
            f"import {ok_ext}\n"
            + BASE.replace("return x + G", f"return x + {ok_ext}.OFFSET")
        )
        assert box.install(patch(box, module.__name__, ok_src, name="ext-ok-1"))["code"] == "ok"
        assert loads[ok_ext] == 1 and ok_ext in sys.modules and module.value(2) == 11
        assert type(sys.modules[ok_ext].__spec__.loader) is _FakeExtLoader
        assert type(sys.modules[ok_ext].__loader__) is _FakeExtLoader
        assert sys.meta_path == meta_path_before
        assert box.uninstall()["code"] == "ok"
        assert ok_ext not in vars(module) and ok_ext in sys.modules and module.value(2) == 4
        assert box.install(patch(box, module.__name__, ok_src, name="ext-ok-2"))["code"] == "ok"
        assert loads[ok_ext] == 1 and module.value(2) == 11
        assert box.uninstall()["code"] == "ok"

        # 2) Failed install after loading a new ExtensionFileLoader module fails closed to in_doubt.
        fail_src = f"import {fail_ext}\n" + BASE + "\nBROKEN = 1 / 0\n"
        assert (
            box.install(patch(box, module.__name__, fail_src, name="ext-fail"))["code"]
            == "in_doubt"
        )
        assert loads[fail_ext] == 1 and box.isolated
        assert sys.meta_path == meta_path_before
    finally:
        sys.modules.pop(ok_ext, None)
        sys.modules.pop(fail_ext, None)


@pytest.mark.parametrize("fail_kind", ["create_module", "exec_module", "pure_python_c_side_effect"])
def test_failed_unrestricted_cold_import_isolates_without_import_hooks(
    setup, tmp_path, monkeypatch, fail_kind
):
    """Any failed unrestricted cold import fails closed (evicted .so or C-registry side effect)."""
    from importlib.abc import MetaPathFinder
    from importlib.machinery import ExtensionFileLoader, ModuleSpec

    suffix = uuid4().hex[:8]
    failing_mod = f"cold_fail_{fail_kind}_{suffix}"
    external_c_registry = []

    class _FailingExtLoader(ExtensionFileLoader):
        def create_module(self, spec):
            if spec.name == failing_mod and fail_kind == "create_module":
                external_c_registry.append("partial_c_init")
                raise RuntimeError("native create_module failed after partial registration")
            return None

        def exec_module(self, mod):
            if mod.__name__ == failing_mod and fail_kind == "exec_module":
                external_c_registry.append("partial_op_register")
                raise RuntimeError("native exec_module failed after partial op registration")

    class _FailingExtFinder(MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == failing_mod and fail_kind != "pure_python_c_side_effect":
                return ModuleSpec(fullname, _FailingExtLoader(fullname, f"{fullname}.so"))
            return None

    helper_mod = f"c_reg_helper_{suffix}"
    if fail_kind == "pure_python_c_side_effect":
        helper = ModuleType(helper_mod)
        helper.registry = external_c_registry
        monkeypatch.setitem(sys.modules, helper_mod, helper)
        (tmp_path / f"{failing_mod}.py").write_text(
            f"import {helper_mod}\n"
            f"{helper_mod}.registry.append('torch_library_op')\n"
            "raise RuntimeError('failed after mutating external C registry')\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))

    monkeypatch.setattr(sys, "meta_path", [_FailingExtFinder(), *sys.meta_path])
    meta_path_before = list(sys.meta_path)
    module, _, _, box = setup
    try:
        fail_patch = patch(box, module.__name__, f"import {failing_mod}\n" + BASE, name="cold-fail")
        assert box.install(fail_patch)["code"] == "in_doubt"
        assert box.isolated
        assert failing_mod not in sys.modules
        assert len(external_c_registry) == 1
        assert all(a is b for a, b in zip(sys.meta_path, meta_path_before, strict=True))
    finally:
        sys.modules.pop(failing_mod, None)


def test_unrestricted_imports_leave_import_machinery_untouched(setup, tmp_path, monkeypatch):
    """Box never mutates sys.meta_path or ExtensionFileLoader during imports."""
    from importlib.abc import MetaPathFinder
    from importlib.machinery import ExtensionFileLoader, ModuleSpec

    suffix = uuid4().hex[:8]
    shim_pkg = f"shim_rereg_{suffix}"
    cls_mod = f"cls_ext_{suffix}"
    static_mod = f"static_ext_{suffix}"
    events: list[tuple[str, object]] = []

    class _ClassMethodExtLoader(ExtensionFileLoader):
        @classmethod
        def create_module(cls, spec):
            events.append(("cls_create", cls))
            return ModuleType(spec.name)

        @classmethod
        def exec_module(cls, module):
            events.append(("cls_exec", cls))
            module.VAL = 11

    class _StaticMethodExtLoader(ExtensionFileLoader):
        @staticmethod
        def create_module(spec):
            return ModuleType(spec.name)

        @staticmethod
        def exec_module(module):
            module.VAL = 13

    class _CompatFinder(MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == shim_pkg:
                events.append(("find_spec", fullname))
                return None
            if fullname == cls_mod:
                return ModuleSpec(fullname, _ClassMethodExtLoader)
            if fullname == static_mod:
                return ModuleSpec(fullname, _StaticMethodExtLoader)
            return None

    finder = _CompatFinder()

    def add_shim():
        if finder not in sys.meta_path:
            sys.meta_path.insert(0, finder)

    add_shim()
    finder_idx = sys.meta_path.index(finder)
    orig_create = ExtensionFileLoader.__dict__["create_module"]
    orig_exec = ExtensionFileLoader.__dict__["exec_module"]
    orig_cls_create = _ClassMethodExtLoader.__dict__["create_module"]

    helper_mod = f"shim_helper_{suffix}"
    helper = ModuleType(helper_mod)
    helper.add_shim = add_shim
    helper.finder = finder
    helper.orig_create = orig_create
    helper.orig_exec = orig_exec
    helper.orig_cls_create = orig_cls_create
    helper.cls_loader = _ClassMethodExtLoader
    monkeypatch.setitem(sys.modules, helper_mod, helper)
    (tmp_path / f"{shim_pkg}.py").write_text(
        "import sys\n"
        "from importlib.machinery import ExtensionFileLoader\n"
        f"import {helper_mod}\n"
        f"{helper_mod}.add_shim()\n"
        f"IN_META = any(f is {helper_mod}.finder for f in sys.meta_path)\n"
        f"SAME_DESCRIPTORS = (\n"
        f"    ExtensionFileLoader.__dict__['create_module'] is {helper_mod}.orig_create\n"
        f"    and ExtensionFileLoader.__dict__['exec_module'] is {helper_mod}.orig_exec\n"
        f"    and {helper_mod}.cls_loader.__dict__['create_module']"
        f" is {helper_mod}.orig_cls_create\n"
        ")\n"
        "VAL = 7\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    module, _, _, box = setup
    try:
        ok_patch = patch(
            box,
            module.__name__,
            f"import {shim_pkg}\nimport {cls_mod}\nimport {static_mod}\n"
            + BASE.replace(
                "return x + G", f"return x + {shim_pkg}.VAL + {cls_mod}.VAL + {static_mod}.VAL"
            ),
            name="compat-untouched",
        )
        assert box.install(ok_patch)["code"] == "ok" and module.value(1) == 32
        assert sys.modules[shim_pkg].IN_META is True
        assert sys.modules[shim_pkg].SAME_DESCRIPTORS is True
        assert sum(1 for f in sys.meta_path if f is finder) == 1
        assert sys.meta_path.index(finder) == finder_idx
        assert events.count(("find_spec", shim_pkg)) == 1
        assert ("cls_create", _ClassMethodExtLoader) in events
        assert ("cls_exec", _ClassMethodExtLoader) in events
        assert box.uninstall()["code"] == "ok" and module.value(1) == 3
    finally:
        while finder in sys.meta_path:
            sys.meta_path.remove(finder)
        for name in (shim_pkg, cls_mod, static_mod):
            sys.modules.pop(name, None)


def test_uncalled_lazy_import_rolls_back_while_called_lazy_import_isolates(setup):
    """Uncalled lazy imports roll back cleanly on unrelated failure; called ones isolate."""
    from time import monotonic

    module, _, endpoint, box = setup
    suffix = uuid4().hex[:8]
    unused_cold = f"unloaded_lazy_unused_{suffix}"
    called_cold = f"unloaded_lazy_called_{suffix}"

    # 1) Uncalled function-local lazy import + unrelated failure rolls back without isolation.
    uncalled_fail = patch(
        box,
        module.__name__,
        BASE
        + f"\ndef lazy_helper(x=1):\n    import {unused_cold}\n    return x + 1\n"
        + "\nBROKEN = 1 / 0\n",
        name="uncalled-lazy-fail",
    )
    assert box.install(uncalled_fail)["code"] == "rolled_back"
    assert not box.isolated
    assert "lazy_helper" not in vars(module) and unused_cold not in sys.modules

    # 2) Multi-rank group commit reversal of a patch containing only an uncalled lazy import
    #    reverses cleanly without false in_doubt isolation.
    lazy_only = patch(
        box,
        module.__name__,
        BASE + f"\ndef lazy_helper(x=1):\n    import {unused_cold}\n    return x + 1\n",
        name="uncalled-lazy-group",
    )
    changes, stack, details = endpoint.log.install(lazy_only)
    checkpoint = endpoint.log.checkpoint(changes)
    code, _ = endpoint.log.execute(changes, stack, details, monotonic() + 5, checkpoint=checkpoint)
    assert code == "ok" and "lazy_helper" in vars(module) and unused_cold not in sys.modules
    rev_proof = endpoint.log.reverse(checkpoint)
    assert rev_proof["restored_request_state"] is True
    assert "lazy_helper" not in vars(module) and unused_cold not in sys.modules

    # Follow-up normal install still works cleanly on the non-isolated Box.
    ok_followup = patch(box, module.__name__, BASE.replace("G = 2", "G = 9"), name="ok-after-lazy")
    assert box.install(ok_followup)["code"] == "ok" and module.value(1) == 10
    assert box.uninstall()["code"] == "ok"

    # 3) Actually calling the lazy function during install attempts the cold import and isolates.
    called_fail = patch(
        box,
        module.__name__,
        BASE
        + f"\ndef lazy_boom():\n    import {called_cold}\n    return 1\n"
        + "\nVAL = lazy_boom()\n",
        name="called-lazy-fail",
    )
    assert box.install(called_fail)["code"] == "in_doubt"
    assert box.isolated and "lazy_boom" not in vars(module) and called_cold not in sys.modules


@pytest.mark.parametrize("failure_mode", ["declined", "handshake_error"])
def test_unrestricted_install_refuses_when_audit_hook_cannot_activate(
    setup, monkeypatch, failure_mode
):
    """Failed audit-hook activation refuses before execution and never registers twice."""
    import inferrsi.box.kernel.transaction as tx_mod

    module, _, endpoint, box = setup
    suffix = uuid4().hex[:8]
    executed: list[str] = []
    registrations = 0
    module.record_exec = lambda: executed.append("ran") or 1

    def stub_addaudithook(_hook):
        nonlocal registrations
        registrations += 1

    orig_audit = sys.audit

    def stub_audit(event, *args):
        if failure_mode == "handshake_error" and event == tx_mod._AUDIT_HANDSHAKE_EVENT:
            raise RuntimeError("existing audit hook rejected readiness handshake")
        return orig_audit(event, *args)

    monkeypatch.setattr(tx_mod, "_IMPORT_AUDIT_STATUS", None)
    monkeypatch.setattr(sys, "addaudithook", stub_addaudithook)
    monkeypatch.setattr(sys, "audit", stub_audit)

    candidate = patch(
        box,
        module.__name__,
        f"import nonexistent_guard_{suffix}\n" + BASE + "\nPROBE = record_exec()\n",
        name="audit-declined-1",
    )
    second = patch(
        box,
        module.__name__,
        f"import nonexistent_guard_{suffix}\n" + BASE + "\nPROBE = record_exec()\n",
        name="audit-declined-2",
    )
    assert box.install(candidate)["code"] == "restart_required"
    assert box.install(second)["code"] == "restart_required"
    assert not box.isolated
    assert tx_mod._IMPORT_AUDIT_STATUS == "failed"
    assert registrations == 1
    assert executed == []
    assert "PROBE" not in vars(module)

    # An explicit allowed_import policy does not rely on the unrestricted audit hook.
    endpoint.log.allowed_import = lambda _name: False
    ok_patch = patch(box, module.__name__, BASE.replace("G = 2", "G = 8"), name="explicit-ok")
    assert box.install(ok_patch)["code"] == "ok" and module.value(1) == 9
    assert box.uninstall()["code"] == "ok"
