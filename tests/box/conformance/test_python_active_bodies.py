"""CPU proof for body edits whose binding depends on captures or a worker flag."""

import gc
import importlib
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from inferrsi.box.control import Box
from inferrsi.box.kernel.witness import snapshot
from inferrsi.box.protocol import Identity, decode
from inferrsi.box.repos.vllm_ascend.backend import AscendDeviceBackend
from inferrsi.box.repos.vllm_ascend.config import VllmAscendConfig
from inferrsi.box.repos.vllm_common.worker_base import WorkerService
from tests.box.conformance.test_structural_transactions import LocalLab, command, patch
from tests.box.vllm_common.fake_jit import FakeJit

SOURCE = """\
from vllm import envs
from vllm.triton_utils import HAS_TRITON

effects = []
if HAS_TRITON and not envs.VLLM_BATCH_INVARIANT:
    effects.append(1)
    def selected(x):
        return x + 10
else:
    effects.append(2)
    def selected(x):
        return x + 20

class Runner:
    def count(self, x):
        return sum(range(x))

def factory(x):
    y = x + 1
    def inner():
        return x
    return inner
"""


@pytest.fixture
def worker(tmp_path, monkeypatch):
    def start(*, triton=True, invariant=False, retain=False, source=SOURCE):
        vllm, envs, utils = (ModuleType(n) for n in ("vllm", "vllm.envs", "vllm.triton_utils"))
        effective = [invariant]
        envs.environment_variables = {"VLLM_BATCH_INVARIANT": lambda: effective[0]}
        envs.__getattr__ = lambda key: envs.environment_variables[key]()
        vllm.envs = envs
        utils.HAS_TRITON = triton
        utils.jit = FakeJit
        for module in (vllm, utils, envs):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        name = "box_python_active_bodies"
        (tmp_path / (name + ".py")).write_text(source, encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, name, raising=False)
        module = importlib.import_module(name)
        saved = module.factory(5) if retain else None
        service = WorkerService(
            SimpleNamespace(model_runner=module.Runner()),
            AscendDeviceBackend(),
            VllmAscendConfig(model="cpu", allowed_modules=(name,), preload_modules=(name,)),
            Identity("cpu", "lease", "local", 0, "start"),
            prefix_cache_enabled=False,
        )
        monkeypatch.setattr(service, "synchronize", lambda: None)
        service.state.drained = True
        endpoint = service.endpoint
        return module, endpoint, Box(LocalLab(endpoint), timeout=10), effective, saved

    yield start
    sys.modules.pop("box_python_active_bodies", None)


@pytest.mark.parametrize(
    "triton,invariant,offset", [(True, False, 10), (False, False, 20), (True, True, 20)]
)
def test_active_body_and_bound_method_round_trip(worker, triton, invariant, offset):
    module, _, box, _, _ = worker(triton=triton, invariant=invariant)
    from box_python_active_bodies import selected

    bound = module.Runner().count
    original = selected.__code__, bound.__func__.__code__
    keys = [f"{module.__name__}:selected", f"{module.__name__}:Runner.count"]
    changed = SOURCE.replace(f"x + {offset}", "x + 30").replace(
        "sum(range(x))", "4 * sum(range(x))"
    )
    with closing(box):

        def check(result, total):
            before = snapshot(keys)
            assert module.selected is selected and module.Runner.count is bound.__func__
            assert (selected(2), bound(3)) == (result, total)
            assert all(value == before[key] + 1 for key, value in snapshot(keys).items())
            assert module.effects == [1 if offset == 10 else 2]

        check(2 + offset, 3)
        result = box.install(patch(box, module.__name__, changed))
        assert result["code"] == "ok", result["details"]
        check(32, 12)
        assert box.uninstall()["code"] == "ok"
        check(2 + offset, 3)
        assert selected.__code__ is original[0] and bound.__func__.__code__ is original[1]


@pytest.mark.parametrize(
    "edit,replacement",
    [
        ("x + 20", "x + 21"),
        ("HAS_TRITON and not", "HAS_TRITON or not"),
        ("effects.append(1)", "effects.append(3)"),
        ("def selected(x):", "def selected(x, y=1):"),
        ("effects.append(1)", "from math import sqrt\n    effects.append(1)"),
    ],
)
def test_protected_branch_changes_refuse_whole_patch(worker, edit, replacement):
    module, _, box, _, _ = worker()
    changed = SOURCE.replace(edit, replacement, 1).replace("sum(range(x))", "100")
    with closing(box):
        result = box.install(patch(box, module.__name__, changed))
        assert result["code"] == "restart_required"
        assert module.selected(2) == 12 and module.Runner().count(3) == 3
        assert module.effects == [1] and not hasattr(module, "sqrt")


@pytest.mark.parametrize(
    "drift", ["binding", "effective", "triton", "reader", "reader_code", "snapshot"]
)
def test_guard_evidence_is_rechecked_at_commit(worker, drift):
    module, endpoint, box, effective, _ = worker()
    with closing(box):
        old = module.selected
        changed = SOURCE.replace("x + 10", "x + 30").replace("sum(range(x))", "100")
        wire = command(box, "install", patch(box, module.__name__, changed).payload())
        prepared = endpoint.preflight_mutation(wire)
        (change,) = prepared[0]
        function, line, fingerprint = change.plan.guarded["selected"]
        assert function is old and line == old.__code__.co_firstlineno
        assert fingerprint == change.module.bindings["selected"].describe()["code_hash"]
        assert dict(change.plan.branch.facts) == {
            "vllm.triton_utils.HAS_TRITON": True,
            "vllm.envs.VLLM_BATCH_INVARIANT": False,
        }
        if drift == "binding":
            module.selected = lambda x: -1
        elif drift == "effective":
            effective[0] = True
        elif drift == "triton":
            sys.modules["vllm.triton_utils"].HAS_TRITON = False
        elif drift == "snapshot":
            change.module.branch = None
        elif drift == "reader_code":
            # Keep the same number of closure cells so CPython permits replacing the code.
            def changed():
                pytest.fail(str(module))

            module.envs.environment_variables["VLLM_BATCH_INVARIANT"].__code__ = changed.__code__
        else:
            module.envs.environment_variables["VLLM_BATCH_INVARIANT"] = lambda: pytest.fail(
                "replaced reader ran"
            )
        selected = module.selected
        checkpoint = endpoint.log.checkpoint(prepared[0])
        receipt = decode(endpoint.apply_prepared(wire, prepared, checkpoint=checkpoint))
        if drift == "effective":
            assert endpoint.log.reverse(checkpoint)["restored_request_state"]
        assert receipt["code"] == "binding_mismatch" and receipt["phase"] == "rejected"
        assert module.selected is selected and old(2) == 12
        assert module.Runner().count(3) == 3 and module.effects == [1]


@pytest.mark.parametrize("before_enrollment", [True, False])
def test_escaped_incompatible_closure_rejected(worker, before_enrollment):
    module, _, box, _, saved = worker(retain=before_enrollment)
    retained = saved if before_enrollment else module.factory(5)
    changed = SOURCE.replace("        return x\n", "        return y\n")
    with closing(box):
        assert box.install(patch(box, module.__name__, changed))["code"] == "restart_required"
        assert retained() == module.factory(5)() == 5


@pytest.fixture
def enumerable_heap():
    if gc.get_freeze_count():
        pytest.skip("interpreter heap is frozen")


@pytest.mark.usefixtures("enumerable_heap")
def test_change_local_capture_in_bound_method(worker):
    module, _, box, _, _ = worker()
    bound = module.Runner().count
    captured = SOURCE.replace("sum(range(x))", "sum(x+i for i in range(x))")
    key = module.__name__ + ":Runner.count"
    with closing(box):
        initial = snapshot([key])[key]
        assert bound(3) == 3
        assert box.install(patch(box, module.__name__, captured, name="capture"))["code"] == "ok"
        assert bound(3) == 12
        assert box.install(patch(box, module.__name__, SOURCE, name="release"))["code"] == "ok"
        assert bound(3) == 3
        assert box.uninstall("capture")["code"] == "ok"
        assert bound(3) == 3 and snapshot([key])[key] == initial + 4


@pytest.mark.usefixtures("enumerable_heap")
def test_compatible_escaped_closure_round_trip(worker):
    module, _, box, _, retained = worker(retain=True)
    changed = SOURCE.replace("return x\n", "return x * 2\n").replace(
        "    return inner", "    (lambda: y)()\n    return inner"
    )
    with closing(box):
        assert retained() == 5
        result = box.install(patch(box, module.__name__, changed))
        assert result["code"] == "ok", result["details"]
        assert retained() == module.factory(5)() == 10
        assert box.uninstall()["code"] == "ok"
        assert retained() == module.factory(5)() == 5


@pytest.mark.usefixtures("enumerable_heap")
def test_frozen_heap_at_commit_preserves_parent(worker, monkeypatch):
    module, endpoint, box, _, _ = worker()
    with closing(box):
        changed = SOURCE.replace("sum(range(x))", "sum(x+i for i in range(x))")
        wire = command(box, "install", patch(box, module.__name__, changed).payload())
        prepared = endpoint.preflight_mutation(wire)
        monkeypatch.setattr("gc.get_freeze_count", lambda: 1)
        receipt = decode(endpoint.apply_prepared(wire, prepared))
        assert receipt["code"] == "restart_required" and module.Runner().count(3) == 3


@pytest.mark.usefixtures("enumerable_heap")
@pytest.mark.parametrize("undo", [True, False])
def test_suspended_generator_at_safe_point(worker, undo):
    module, endpoint, box, _, _ = worker()
    changed = SOURCE.replace("sum(range(x))", "(x+i for i in range(x))")
    with closing(box):
        result = box.install(patch(box, module.__name__, changed))
        assert result["code"] == "ok", result["details"]
        if not undo:
            wire = command(
                box, "install", patch(box, module.__name__, SOURCE, name="next").payload()
            )
            prepared = endpoint.preflight_mutation(wire)
        generator = module.Runner().count(3)
        assert next(generator) == 3
        if undo:
            assert box.uninstall()["code"] == "in_doubt" and box.isolated
        else:
            result = decode(endpoint.apply_prepared(wire, prepared))
            assert result["code"] == "restart_required" and result["phase"] == "rejected"
            assert list(generator) == [4, 5]
            assert box.uninstall()["code"] == "ok"
        generator.close()


def test_frozen_gc_rejects_before_install_in_a_fresh_process():
    code = """
import gc
from inferrsi.box.kernel.swap import LocalCapture
from inferrsi.box.protocol import BoxError
gc.freeze()
try:
    LocalCapture((), (), {}, {}).verify()
except BoxError as exc:
    assert exc.code == "restart_required"
else:
    raise AssertionError("frozen heap admitted")
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3] / "src")},
    )


def test_guard_drift_after_install_isolates_on_uninstall(worker):
    module, _, box, effective, _ = worker()
    with closing(box):
        changed = SOURCE.replace("x + 10", "x + 30")
        assert box.install(patch(box, module.__name__, changed))["code"] == "ok"
        effective[0] = True
        assert box.uninstall()["code"] == "in_doubt" and box.isolated
        assert module.effects == [1]


def test_guarded_edit_with_module_assignment_refuses_at_prepare(worker):
    module, _, box, _, _ = worker()
    with closing(box):
        changed = SOURCE.replace("x + 10", "x + 30") + "\nHAS_TRITON = False\n"
        result = box.install(patch(box, module.__name__, changed))
        assert result["code"] == "restart_required" and module.HAS_TRITON
        assert module.selected(2) == 12 and module.effects == [1]


def test_active_jit_signature_remains_fixed(worker):
    source = SOURCE.replace(
        "    def selected(x):",
        "    from vllm.triton_utils import jit\n    @jit\n    def selected(x):",
        1,
    )
    module, _, box, _, _ = worker(source=source)
    with closing(box):
        result = box.install(
            patch(
                box, module.__name__, source.replace("def selected(x):", "def selected(x, y=1):", 1)
            )
        )
        assert (
            result["code"] == "restart_required" and "JIT signature" in result["details"]["reason"]
        )
        assert module.selected(2) == 12 and module.effects == [1]


@pytest.mark.usefixtures("enumerable_heap")
def test_stacked_body_edit_keeps_the_suspended_frame_check(worker):
    module, _, box, _, _ = worker()
    captured = SOURCE.replace("sum(range(x))", "(x+i for i in range(x))")
    with closing(box):
        assert box.install(patch(box, module.__name__, captured, name="first"))["code"] == "ok"
        stacked = captured.replace("x+i", "x-i")
        assert box.install(patch(box, module.__name__, stacked, name="second"))["code"] == "ok"
        with closing(module.Runner().count(3)) as suspended:
            assert next(suspended) == 3
            assert box.uninstall("first")["code"] == "in_doubt" and box.isolated


@pytest.mark.usefixtures("enumerable_heap")
def test_optional_parameter_and_new_local_capture_share_the_journal(worker):
    module, _, box, _, _ = worker()
    bound = module.Runner().count
    changed = SOURCE.replace("count(self, x)", "count(self, x, *, bias=2)").replace(
        "sum(range(x))", "sum(bias+i for i in range(x))"
    )
    with closing(box):
        assert bound(3) == 3
        assert box.install(patch(box, module.__name__, changed))["code"] == "ok"
        assert bound(3) == 9 and bound(3, bias=3) == 12
        assert box.uninstall()["code"] == "ok"
        assert bound(3) == 3 and bound.__func__.__kwdefaults__ is None
