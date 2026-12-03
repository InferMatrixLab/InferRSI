"""CPU conformance for live constructor fields and their transaction lifetime."""

import importlib
import sys
from dataclasses import replace
from types import ModuleType
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import ManagedModule, discover_targets
from inferrsi.box.protocol import Identity, decode
from tests.box.conformance.test_structural_transactions import LocalLab, State, command, patch
from tests.box.vllm_common.fake_jit import FakeJit

BASE = """\
from triton import jit

ROWS = 2

@jit
def kernel(x):
    return x + 1

class Layer:
    def __init__(self, config):
        self.config = config

    def run(self, x):
        return kernel.run(x)
"""

CANDIDATE = (
    BASE.replace(
        "def __init__(self, config):",
        "def __init__(self, config, *, max_decode_tokens=ROWS):",
    )
    .replace(
        "self.config = config",
        """self.config = config
        self.enabled = config["enabled"]
        self.group = config["group"]
        self.max_decode_tokens = max_decode_tokens
        self.scratch = []
        self.shards = frozenset()""",
    )
    .replace(
        "return kernel.run(x)",
        "return kernel_v2.run(x, self.max_decode_tokens) if self.enabled else 0",
    )
    + "\n@jit\ndef kernel_v2(x, rows):\n    return x + rows\n"
)


@pytest.fixture
def lab(tmp_path, monkeypatch, request):
    triton = ModuleType("triton")
    triton.jit = FakeJit
    monkeypatch.setitem(sys.modules, "triton", triton)
    name = "repair_" + uuid4().hex[:8]
    (tmp_path / (name + ".py")).write_text(getattr(request, "param", BASE))
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    config = {"enabled": True, "group": object()}
    root = {"config": config, "layers": [module.Layer(config), module.Layer(config)]}
    state = State()
    managed = ManagedModule(tmp_path, module, discover_targets(tmp_path, module))
    endpoint = Endpoint(
        Identity("cpu", "lease", name, 0, "start"),
        {name: managed},
        {"run": lambda x: root["layers"][0].run(x)},
        state,
        repair_root=root,
    )
    controller = Box(LocalLab(endpoint))
    try:
        yield controller, endpoint, module, root, state
    finally:
        controller.close()
        sys.modules.pop(name, None)


def candidate(box, mod, source=CANDIDATE, **kwargs):
    return replace(
        patch(box, mod.__name__, source, **kwargs),
        repairs={
            "Layer": {
                "enabled": {"from": "instance.config.enabled"},
                "group": {"from": "worker.config.group"},
                "max_decode_tokens": {"value": 4},
            }
        },
    )


def test_existing_and_new_instances_and_renamed_jit(lab):
    box, endpoint, mod, root, _ = lab
    first, second = root["layers"]
    previous = first.group = object()
    keep = first.scratch = ["keep"]
    original = mod.Layer.__init__
    old_code = original.__code__
    old_hash = box.source(mod.__name__)["details"]["structure_hash"]
    assert box.check("run", 5)["details"]["output"] == 6
    for _ in range(2):
        spec = candidate(box, mod)
        endpoint.preflight_mutation(command(box, "install", spec.payload()))
        assert first.group is previous and not hasattr(second, "group")
        assert mod.Layer.__init__.__code__ is old_code
        receipt = box.install(spec)
        assert receipt["code"] == "ok", receipt
        assert receipt["details"]["instance_repairs"][mod.__name__ + ":Layer.__init__"] == {
            "instances": 2,
            "field_writes": 9,
        }
        out = box.check("run", 5)["details"]
        assert (
            out["output"] == 9
            and out["witnesses"][mod.__name__ + ":kernel_v2"]["triton_launches"] == 1
        )
        assert first.group is second.group is root["config"]["group"]
        assert first.scratch is keep and second.scratch == []
        fresh = mod.Layer(root["config"], max_decode_tokens=8)
        assert fresh.run(5) == 13 and fresh.scratch is not second.scratch
        assert fresh.group is root["config"]["group"]
        assert box.uninstall()["code"] == "ok"
        assert first.group is previous and first.scratch is keep
        assert vars(second) == vars(fresh) == {"config": root["config"]}
        assert mod.Layer.__init__ is original and original.__code__ is old_code
        assert not hasattr(mod, "kernel_v2")
        assert box.check("run", 5)["details"]["output"] == 6
        assert box.source(mod.__name__)["details"]["structure_hash"] == old_hash


def test_repair_recensus_at_commit_and_zero_preexisting(lab):
    box, endpoint, mod, root, _ = lab
    root["layers"].clear()
    spec = candidate(box, mod)
    cmd = command(box, "install", spec.payload())
    plan = endpoint.preflight_mutation(cmd)
    new_before_commit = mod.Layer(root["config"])
    root["layers"].append(new_before_commit)
    assert decode(endpoint.apply_prepared(cmd, plan))["code"] == "ok"
    assert new_before_commit.max_decode_tokens == 4


def test_recoverable_failure_and_indeterminate_replacement(lab):
    box, _, mod, root, state = lab
    first, second = root["layers"]
    old = first.group = object()
    spec = candidate(box, mod)
    state.fail = True
    assert box.install(spec)["code"] == "rolled_back"
    assert first.group is old and not hasattr(second, "enabled")
    assert not hasattr(mod, "kernel_v2") and first.run(2) == 3
    assert box.install(candidate(box, mod))["code"] == "ok"
    second.group = object()
    assert box.uninstall()["code"] == "in_doubt"


def test_unresolved_source_refused_before_writes(lab):
    box, _, mod, root, _ = lab
    spec = candidate(box, mod)
    spec.repairs["Layer"]["group"] = {"from": "worker.config.missing"}
    assert box.install(spec)["code"] == "restart_required"
    assert all(vars(obj) == {"config": root["config"]} for obj in root["layers"])
    assert box.check("run", 1)["details"]["output"] == 2


@pytest.mark.parametrize("case", ["descriptor", "setter", "storage"])
def test_constructor_preflight_bounds(lab, case):
    box, _, mod, root, _ = lab
    spec = candidate(box, mod)
    if case == "descriptor":
        mod.Layer.enabled = property(lambda layer: False)
    elif case == "setter":
        mod.Layer.__setattr__ = lambda layer, name, val: object.__setattr__(layer, name, val)
    else:
        del root["config"]["group"]
    assert box.install(spec)["code"] == "restart_required"
    assert box.check("run", 3)["details"]["output"] == 4


@pytest.mark.parametrize("created", [False, True])
def test_uninstall_refuses_to_discard_new_application_data(lab, created):
    box, _, mod, root, _ = lab
    assert box.install(candidate(box, mod))["code"] == "ok"
    obj = mod.Layer(root["config"]) if created else root["layers"][0]
    obj.scratch.append("request")
    assert box.uninstall()["code"] == "in_doubt"
    assert obj.scratch == ["request"]


@pytest.mark.parametrize(
    "lab",
    [
        BASE.replace("self.config = config", "self.config = config\n        if not config: return"),
        BASE.replace(
            "self.config = config",
            "self.config = config\n        self.derived = getattr(self, 'enabled', False)",
        ),
    ],
    indirect=True,
)
def test_ctor_must_reach_new_field_without_skipping_dependent_initialization(lab):
    box, _, mod, _, _ = lab
    before = box.source(mod.__name__)["details"]["source"]
    if "return\n" in before:
        after = before.replace(
            "if not config: return", "if not config: return\n        self.enabled = True"
        )
    else:
        after = before.replace("self.derived =", "self.enabled = True\n        self.derived =")
    spec = replace(patch(box, mod.__name__, after), repairs={"Layer": {}})
    assert box.install(spec)["code"] == "restart_required"
