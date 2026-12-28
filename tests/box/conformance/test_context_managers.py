"""CPU transactions for standard generator context managers."""

import contextlib
import gc
import importlib
import importlib.util
import os
import subprocess
import sys
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from types import FunctionType, SimpleNamespace
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel import context_managers
from inferrsi.box.kernel.context_managers import freeze_owned_heap, heap_covered
from inferrsi.box.kernel.swap import ManagedModule, discover_targets
from inferrsi.box.protocol import BoxError, Identity, decode
from inferrsi.box.repos.vllm_common import VllmConfig
from inferrsi.box.repos.vllm_common.worker_base import WorkerService
from tests.box.conformance.test_structural_transactions import LocalLab, State, command, patch

SOURCE = """\
import contextlib as contexts
from contextlib import contextmanager as managed
from functools import wraps

cleaned = []

@managed
def scope(value):
    "Yield a value and record its cleanup."
    try:
        yield value + 1
    finally:
        cleaned.append(value)

class Owner:
    @contexts.contextmanager
    def method(self, value):
        yield value + 1

    @staticmethod
    @managed
    def static(value):
        yield value + 1

    @classmethod
    @managed
    def class_method(cls, value):
        yield value + 1

    @property
    @managed
    def property_scope(self):
        yield 1

def fake(func):
    @wraps(func)
    def wrapper(*args):
        return managed(func)(*args)
    return wrapper

@fake
def forged(value):
    yield value

def bare(value):
    yield value

def unchanged(value):
    return value
"""


@contextmanager
def _context_worker(tmp_path, monkeypatch, source):
    name = "box_context_managers_" + uuid4().hex
    (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    scope = module.scope
    owner = module.Owner()
    methods = (owner.method, owner.static, owner.class_method)

    def resolve(_name):
        targets = discover_targets(tmp_path, module)
        if "scope" in targets:
            targets["scope"] = (lambda: scope, lambda: scope.__wrapped__)
        return ManagedModule.inspect(tmp_path, module, targets)

    def workload(enter):
        context = scope(3)
        if not enter:
            context.gen.close()
            return 0
        with context as value, methods[0](3) as a, methods[1](3) as b, methods[2](3) as c:
            return [value, a, b, c]

    endpoint = Endpoint(
        Identity("cpu", "lease", "worker", 0, "start"),
        {},
        {"run": workload},
        State(),
        module_resolver=resolve,
        auto_bind_modules=True,
    )
    with closing(Box(LocalLab(endpoint), timeout=10)) as box:
        try:
            yield module, methods, endpoint, box
        finally:
            sys.modules.pop(name, None)


@pytest.fixture
def worker(tmp_path, monkeypatch, request):
    if gc.get_freeze_count():
        pytest.skip("fixture starts with an enumerable heap")
    with _context_worker(tmp_path, monkeypatch, getattr(request, "param", SOURCE)) as running:
        yield running


def install(box, module, offset, tag="candidate"):
    candidate = SOURCE.replace("yield value + 1", f"yield value + {offset}")
    return box.install(patch(box, module.__name__, candidate, name=tag))


def test_dynamic_context_manager_stack_and_witnesses(worker):
    module, methods, endpoint, box = worker
    name = module.__name__
    scope = module.scope
    wrapped = scope.__wrapped__
    code = wrapped.__code__
    doc = wrapped.__doc__
    saved = scope(2)
    saved.gen.close()

    targets = discover_targets(Path(module.__file__).parent, module)
    contexts = {"scope", "Owner.method", "Owner.static", "Owner.class_method"}
    assert contexts <= targets.keys() and "unchanged" in targets
    assert not {"bare", "forged", "Owner.property_scope"} & targets.keys()

    result = install(box, module, 7, "first")
    assert result["code"] == "ok", result
    assert scope.__doc__ is wrapped.__doc__ is doc
    assert set(result["details"]["runtime_targets"][name]) == contexts
    assert result["details"]["first_bindings"] == [name]
    bindings = box.source(name)["details"]["bindings"]
    assert bindings["scope"]["verified_aliases"] == 2
    assert all(bindings[target]["kind"] == "contextmanager" for target in contexts)
    assert box.check("run", False)["details"]["witnesses"][f"{name}:scope"]["calls"] == 0
    check = box.check("run", True)["details"]
    assert check["output"] == [10, 10, 10, 10]
    assert all(check["witnesses"][f"{name}:{target}"]["calls"] == 1 for target in contexts)
    with saved._recreate_cm() as value:
        assert value == 9
    with pytest.raises(ValueError, match="caller error"), scope(5):
        raise ValueError("caller error")
    assert module.cleaned[-1] == 5

    managed = endpoint.log.modules[name]
    live = wrapped.__code__
    managed.deactivate()
    assert wrapped.__code__ is managed.bindings["scope"].canonical_code
    managed.activate()
    assert wrapped.__code__ is live

    assert install(box, module, 9, "second")["code"] == "ok"
    assert box.check("run", True)["details"]["output"] == [12, 12, 12, 12]
    with closing(FunctionType(live, vars(module))(3)):
        refused = box.uninstall("first")
        assert (refused["code"], refused["phase"]) == ("unsafe_point", "rejected"), refused
        assert box.check("run", True)["details"]["output"] == [12, 12, 12, 12]
    result = box.uninstall("first")
    assert result["code"] == "ok", result
    assert result["details"]["removed_patch_ids"] == ["second", "first"]
    assert module.scope is scope and scope.__wrapped__ is wrapped and wrapped.__code__ is code
    with methods[0](3) as a, methods[1](3) as b, methods[2](3) as c:
        assert (a, b, c) == (4, 4, 4)


def test_legacy_worker_defers_context_witness_until_its_first_patch(worker):
    module, _, _, _ = worker
    name = module.__name__
    body = module.scope.__wrapped__
    parent = body.__code__
    backend = SimpleNamespace(
        device_context=lambda _: nullcontext(),
        synchronize=lambda _: None,
        validate_worker=lambda *_: None,
    )
    config = VllmConfig(model="fixture", allowed_modules=(name,))
    with closing(module.scope(3).gen) as pending:
        service = WorkerService(
            SimpleNamespace(model_runner=module.Owner()),
            backend,
            config,
            Identity("cpu", "lease", "legacy", 0, "start"),
            prefix_cache_enabled=False,
        )
        service.state.drained = True
        managed = service.endpoint.log.modules[name]
        with closing(Box(LocalLab(service.endpoint), timeout=10)) as box:
            assert "unchanged" in managed.registered_bindings
            assert "scope" not in managed.registered_bindings and body.__code__ is parent
            observation = {
                "workload": "generate",
                "input": {"prompt": "check", "observe_targets": [f"{name}:scope"]},
            }
            result = decode(service.arm(command(box, "check", observation))["rejection"])
            assert (result["code"], result["phase"]) == ("invalid_request", "rejected"), result
            ordinary = SOURCE.replace("return value\n", "return value + 2\n", 1)
            assert box.install(patch(box, name, ordinary, name="ordinary"))["code"] == "ok"
            assert module.unchanged(3) == 5 and body.__code__ is parent

            candidate = ordinary.replace("yield value + 1", "yield value + 7", 1)
            result = box.install(patch(box, name, candidate, name="scope"))
            assert (result["code"], result["phase"]) == ("unsafe_point", "rejected"), result
            assert body.__code__ is parent

            pending.close()
            result = box.install(patch(box, name, candidate, name="scope"))
            assert result["code"] == "ok", result
            assert managed.registered_bindings["scope"].describe()["kind"] == "contextmanager"
            observe = command(box, "check", observation)
            assert service.arm(observe)["observed"]
            assert service.cancel_arm(observe)
            with module.scope(3) as value:
                assert value == 10
            assert box.uninstall("scope")["code"] == "ok"
            assert "scope" not in managed.registered_bindings and body.__code__ is parent
            assert module.unchanged(3) == 5
        managed.deactivate()


def test_legacy_worker_boot_prefers_a_module_with_eager_targets(worker, tmp_path):
    module, _, _, _ = worker
    name = module.__name__
    deferred_name = f"{name}_deferred"
    (tmp_path / f"{deferred_name}.py").write_text(
        "from contextlib import contextmanager\n\n@contextmanager\ndef scope():\n    yield 1\n",
        encoding="utf-8",
    )
    importlib.invalidate_caches()
    importlib.import_module(deferred_name)
    try:
        service = WorkerService(
            SimpleNamespace(model_runner=SimpleNamespace()),
            SimpleNamespace(),
            VllmConfig(model="fixture", allowed_modules=(deferred_name, name)),
            Identity("cpu", "lease", "legacy", 0, "start"),
            prefix_cache_enabled=False,
        )
        assert service.endpoint.log.modules.keys() == {name}
        deferred = service.endpoint.log.inspect_module(deferred_name)
        assert "scope" in deferred.bindings and not deferred.registered_bindings
        service.endpoint.log.modules[name].deactivate()
    finally:
        sys.modules.pop(deferred_name, None)


@pytest.mark.parametrize("entered", [False, True])
def test_open_context_blocks_prepared_commit_and_uninstall(worker, entered):
    module, _, endpoint, box = worker
    name = module.__name__
    function = module.scope.__wrapped__
    parent = function.__code__
    candidate = SOURCE.replace("yield value + 1", "yield value + 7")
    wire = command(box, "install", patch(box, name, candidate).payload())
    prepared = endpoint.preflight_mutation(wire)
    pending = module.scope(3)
    try:
        if entered:
            assert pending.__enter__() == 4
        result = decode(endpoint.apply_prepared(wire, prepared))
        assert (result["code"], result["phase"]) == ("unsafe_point", "rejected"), result
        assert endpoint.identity == box.identity and function.__code__ is parent
    finally:
        pending.gen.close()

    assert box.install(patch(box, name, candidate))["code"] == "ok"
    live = function.__code__
    pending = module.scope(3)
    try:
        with pytest.raises(BoxError, match="generator") as error:
            endpoint.log.modules[name].deactivate()
        assert error.value.code == "unsafe_point" and function.__code__ is live
        result = box.uninstall()
        assert (result["code"], result["phase"]) == ("unsafe_point", "rejected"), result
        assert function.__code__ is live and not box.isolated
    finally:
        pending.gen.close()
    assert box.uninstall()["code"] == "ok"
    assert function.__code__ is parent


@pytest.mark.parametrize(
    "before,after",
    [
        ("def scope(value):", "def scope(value, extra=1):"),
        ("        yield value + 1", "        yield from (value + 1,)"),
        ("        yield value + 1", "        return value + 1"),
        ("        yield value + 1", "        return\n        yield value + 1"),
        ("@managed\ndef scope", "@managed\nasync def scope"),
        (
            "from contextlib import contextmanager as managed",
            "from contextlib import asynccontextmanager as managed",
        ),
        (
            "        yield value + 1\n    finally:\n        cleaned.append(value)",
            "        cleaned.append(value)\n    finally:\n        yield value + 1",
        ),
    ],
)
def test_incompatible_context_edits_leave_parent_binding(worker, before, after):
    module, _, _, box = worker
    saved = module.scope.__wrapped__.__code__
    result = box.install(patch(box, module.__name__, SOURCE.replace(before, after, 1)))
    assert (result["code"], result["phase"]) == ("restart_required", "rejected"), result
    assert module.scope.__wrapped__.__code__ is saved


@pytest.mark.parametrize(
    "worker, before, after",
    [
        (
            SOURCE.replace("yield value + 1", "(yield value + 1) if value else None", 1),
            "if value else None",
            "if not value else None",
        ),
        (
            SOURCE.replace("yield value + 1", "value and (yield value + 1)", 1),
            "value and (yield",
            "not value and (yield",
        ),
        (
            SOURCE.replace("yield value + 1", "0 != value != (yield value + 1)", 1),
            "0 != value !=",
            "0 == value !=",
        ),
        (
            SOURCE.replace(
                "        yield value + 1\n",
                "        match value:\n"
                "            case 0:\n"
                "                return\n"
                "            case _:\n"
                "                yield value + 1\n",
                1,
            ),
            "case 0:",
            "case 3:",
        ),
    ],
    indirect=["worker"],
    ids=["conditional-expression", "boolean-short-circuit", "chained-comparison", "match-case"],
)
def test_yield_control_change_is_rejected(worker, before, after):
    module, _, _, box = worker
    saved = module.scope.__wrapped__.__code__
    with module.scope(3) as value:
        assert value == 4
    source = Path(module.__file__).read_text(encoding="utf-8")
    result = box.install(patch(box, module.__name__, source.replace(before, after, 1)))
    assert (result["code"], result["phase"]) == ("restart_required", "rejected"), result
    assert module.scope.__wrapped__.__code__ is saved

    compatible = source.replace("yield value + 1", "yield value + 7", 1)
    result = box.install(patch(box, module.__name__, compatible))
    assert result["code"] == "ok", result
    with module.scope(3) as value:
        assert value == 10


def test_changed_wrapper_provenance_blocks_prepared_commit(worker, monkeypatch):
    module, _, endpoint, box = worker
    name = module.__name__
    code = module.scope.__wrapped__.__code__
    candidate = SOURCE.replace("yield value + 1", "yield value + 7", 1)
    wire = command(box, "install", patch(box, name, candidate).payload())
    prepared = endpoint.preflight_mutation(wire)
    with monkeypatch.context() as changed:
        changed.setattr(contextlib, "contextmanager", lambda function: function)
        result = decode(endpoint.apply_prepared(wire, prepared))
    assert (result["code"], result["phase"]) == ("binding_mismatch", "rejected"), result
    assert module.scope.__wrapped__.__code__ is code


def test_standard_library_method_replaced_before_box_load_is_untrusted(worker, monkeypatch):
    module, _, _, _ = worker
    manager = contextlib._GeneratorContextManager
    original = manager.__enter__
    spec = importlib.util.spec_from_file_location(
        "inferrsi.box.kernel._alternate_context_managers", context_managers.__file__
    )
    loaded = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as changed:
        changed.setattr(manager, "__enter__", lambda self: original(self))
        spec.loader.exec_module(loaded)
        assert loaded.wrapped_generator(module.scope) is None


def test_context_created_after_preflight_blocks_the_journal_write(worker, monkeypatch):
    module, _, _, box = worker
    function = module.scope.__wrapped__
    parent = function.__code__
    apply = ManagedModule.apply
    contexts = []

    def retain_context(managed, *args):
        contexts.append(module.scope(3))
        apply(managed, *args)

    monkeypatch.setattr(ManagedModule, "apply", retain_context)
    try:
        result = install(box, module, 7)
        assert result["code"] == "in_doubt", result
        assert function.__code__ is parent
    finally:
        for context in contexts:
            context.gen.close()


def test_freeze_during_referrer_scan_blocks_code_write(worker, monkeypatch):
    module, _, _, _ = worker
    function = module.scope.__wrapped__
    parent = function.__code__
    pending = module.scope(3)
    get_referrers = gc.get_referrers

    def freeze_before_scan(*objects):
        gc.freeze()
        return get_referrers(*objects)

    try:
        with monkeypatch.context() as scanning:
            scanning.setattr(gc, "get_referrers", freeze_before_scan)
            with pytest.raises(BoxError) as error:
                context_managers.write_code(function, "__code__", parent.replace())
        assert error.value.code == "restart_required"
        assert function.__code__ is parent
    finally:
        gc.unfreeze()
        pending.gen.close()


def _check_owned_freeze(worker):
    module, _, _, box = worker
    assert not gc.get_freeze_count()
    past = module.scope(1)
    try:
        freeze_owned_heap()
        assert gc.get_freeze_count() and heap_covered()
        before = install(box, module, 7)
        assert (before["code"], before["phase"]) == ("unsafe_point", "rejected"), before
        past.gen.close()
        with closing(module.scope(1).gen):
            after = install(box, module, 7)
            assert (after["code"], after["phase"]) == ("unsafe_point", "rejected"), after
        assert install(box, module, 7)["code"] == "ok"
        live = module.scope.__wrapped__.__code__
        marker = [object()]
        assert any(referrer is marker for referrer in gc.get_referrers(marker[0]))
        gc.freeze()
        assert not any(referrer is marker for referrer in gc.get_referrers(marker[0]))
        assert not heap_covered()
        result = box.uninstall()
        assert (result["code"], result["phase"]) == ("restart_required", "rejected"), result
        assert module.scope.__wrapped__.__code__ is live
    finally:
        past.gen.close()
        gc.unfreeze()
    assert box.uninstall()["code"] == "ok"


def test_owned_freeze_checks_both_generations_and_refuses_untracked_refreeze(tmp_path):
    if gc.get_freeze_count():
        pytest.skip("fixture starts with an enumerable heap")
    script = """\
import sys
from pathlib import Path
from pytest import MonkeyPatch
from tests.box.conformance.test_context_managers import SOURCE, _context_worker, _check_owned_freeze

with MonkeyPatch.context() as monkeypatch:
    with _context_worker(Path(sys.argv[1]), monkeypatch, SOURCE) as worker:
        _check_owned_freeze(worker)
"""
    root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root)))}
    subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=root,
        env=env,
        check=True,
        timeout=30,
    )
