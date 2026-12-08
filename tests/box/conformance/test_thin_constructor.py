"""CPU contracts for adding a reversible initializer to an inheriting class."""

import sys
from dataclasses import replace
from threading import Event, Thread
from types import ModuleType

import pytest

from inferrsi.box.protocol import decode
from tests.box.conformance import test_instance_repair
from tests.box.conformance.test_structural_transactions import command, patch

lab = test_instance_repair.lab
pristine_fields = test_instance_repair.pristine_fields

SOURCE = test_instance_repair.BASE.replace(
    "class Layer:", "class Parent:\n    def origin(self): return __class__\n"
).replace(
    "    def run(self, x):",
    "class Layer(Parent):\n    def origin(self): return __class__\n\n    def run(self, x):",
)
pytestmark = pytest.mark.parametrize("lab", [SOURCE], indirect=True)


def thin_patch(box, mod, header, body, rules=None):
    source = SOURCE.replace(
        "    def run", f"    def __init__({header}):\n        {body}\n\n    def run"
    )
    return replace(patch(box, mod.__name__, source), repairs={"Layer": rules or {}})


@pytest.mark.parametrize(
    ("header", "parent_call"),
    [
        ("self, *args, **kwargs", "super().__init__(*args, **kwargs)"),
        ("self, config", "super(Layer, self).__init__(config)"),
    ],
)
def test_thin_constructor_restores_parent_dispatch_and_all_instances(lab, header, parent_call):
    box, endpoint, mod, root, _ = lab
    parent = mod.Parent.__init__
    body = f"{parent_call}\n        self.fast = []"
    spec = thin_patch(box, mod, header, body)
    receipt = box.install(spec)
    assert receipt["code"] == "ok", receipt
    assert receipt["details"]["instance_repairs"][mod.__name__ + ":Layer.__init__"] == {
        "instances": 2,
        "field_writes": 2,
    }
    born = mod.Layer(config=root["config"])
    assert born.config is root["config"] and born.fast == []
    assert all(obj.fast == [] and obj.fast is not born.fast for obj in root["layers"])
    assert "fast" not in vars(mod.Parent(root["config"]))
    endpoint.workloads["construct"] = lambda _: mod.Layer(root["config"]).fast
    checked = box.check("construct", None)
    witness = checked["details"]["witnesses"][mod.__name__ + ":Layer.__init__"]
    assert witness == {"hit": True, "calls": 1}
    assert box.uninstall()["code"] == "ok"
    assert "__init__" not in vars(mod.Layer) and mod.Layer.__init__ is parent
    assert all(vars(obj) == {"config": root["config"]} for obj in (*root["layers"], born))


def test_thin_constructor_optional_keyword_records_real_argument(lab):
    box, _, mod, root, _ = lab
    spec = thin_patch(
        box,
        mod,
        "self, config, *, fast=False",
        "super().__init__(config)\n        self.fast = fast",
        {"fast": {"value": False}},
    )
    receipt = box.install(spec)
    assert receipt["code"] == "ok", receipt
    born = mod.Layer(root["config"], fast=True)
    assert born.fast is True and all(obj.fast is False for obj in root["layers"])
    assert box.uninstall()["code"] == "ok"
    assert not hasattr(born, "fast")


def test_thin_constructor_preserves_shared_constants(lab):
    box, _, mod, root, _ = lab
    spec = thin_patch(
        box,
        mod,
        "self, config",
        "super().__init__(config)\n        self.low = 10000\n        self.high = 10000",
        {"high": {"value": 10000}},
    )
    cold = {}
    exec(spec.source[spec.source.index("class Parent:") :], cold)
    expected = cold["Layer"](root["config"])
    assert expected.low is expected.high
    assert box.install(spec)["code"] == "ok"
    born = mod.Layer(root["config"])
    for obj in [*root["layers"], born]:
        assert obj.low == expected.low and obj.low is obj.high is born.low
    assert box.uninstall()["code"] == "ok"


def test_failed_thin_uninstall_restores_order_after_later_writes(lab):
    box, _, mod, root, state = lab
    mod.existing = root["layers"][0]
    spec = thin_patch(
        box, mod, "self, config", "super().__init__(config)\n        self.fast = True"
    )
    assert box.install(spec)["code"] == "ok"
    instances = [*root["layers"], mod.Layer(root["config"])]
    for obj in instances:
        obj.later = object()
    snapshots = [tuple(vars(obj).items()) for obj in instances]
    state.fail = True
    assert box.uninstall()["code"] == "rolled_back"
    assert [tuple(vars(obj).items()) for obj in instances] == snapshots
    assert box.uninstall()["code"] == "ok"
    assert all(tuple(vars(obj)) == ("config", "later") for obj in instances)


@pytest.mark.parametrize(
    ("header", "body", "rules"),
    [
        ("self, config", "self.fast = True", {}),
        ("self, config", "if config: super().__init__(config)\n        self.fast = True", {}),
        ("self, config", "super().__init__(None)\n        self.fast = True", {}),
        ("self, config, extra", "super().__init__(config)\n        self.fast = True", {}),
        (
            "self, config, *, high=10000",
            "super().__init__(config)\n        self.low = 10000",
            {},
        ),
        (
            "self, config",
            "super().__init__(config)\n        self.fast = self.run(0)",
            {"fast": {"value": True}},
        ),
        (
            "self, config",
            "super().__init__(config)\n        self.fast = True",
            {"fast": {"value": 1}},
        ),
        ("self, config", "super(Parent, self).__init__(config)\n        self.fast = True", {}),
    ],
)
def test_unproved_thin_constructor_rejected_before_writes(lab, header, body, rules):
    box, _, mod, root, _ = lab
    assert box.install(thin_patch(box, mod, header, body, rules))["code"] == "restart_required"
    assert "__init__" not in vars(mod.Layer)
    assert all(vars(obj) == {"config": root["config"]} for obj in root["layers"])


@pytest.mark.parametrize("escape", ["module", "list"])
def test_escaped_thin_constructor_isolates_on_uninstall(lab, monkeypatch, escape):
    box, _, mod, _, _ = lab
    spec = thin_patch(
        box, mod, "self, config", "super().__init__(config)\n        self.fast = True"
    )
    assert box.install(spec)["code"] == "ok"
    if escape == "module":
        consumer = ModuleType("thin_constructor_consumer")
        consumer.alias = mod.Layer.__init__
        monkeypatch.setitem(sys.modules, consumer.__name__, consumer)
    else:
        retained = [mod.Layer.__init__]
    assert box.uninstall()["code"] == "in_doubt" and box.isolated
    if escape == "list":
        assert retained[0].__name__ == "__init__"


@pytest.mark.parametrize("active", ["parent", "thin"])
def test_uninstall_waits_for_both_active_initializers(lab, active):
    box, _, mod, root, _ = lab
    spec = thin_patch(
        box, mod, "self, config", "super().__init__(config)\n        self.fast = True"
    )
    assert box.install(spec)["code"] == "ok"
    paused, resume = Event(), Event()
    cls = mod.Parent if active == "parent" else mod.Layer
    code = cls.__init__.__code__

    def trace(frame, event, arg):
        if frame.f_code is code and event == "call":
            paused.set()
            resume.wait(10)

    def construct():
        sys.settrace(trace)
        try:
            cls(root["config"])
        finally:
            sys.settrace(None)

    thread = Thread(target=construct)
    thread.start()
    try:
        assert paused.wait(5)
        assert box.uninstall()["code"] == "unsafe_point"
        assert all(obj.fast is True for obj in root["layers"])
    finally:
        resume.set()
        thread.join()
    assert box.uninstall()["code"] == "ok"


@pytest.mark.parametrize("drift", ["super", "defaults", "parent", "owner"])
def test_thin_constructor_rechecks_parent_before_commit(lab, monkeypatch, drift):
    box, endpoint, mod, root, _ = lab
    spec = thin_patch(
        box, mod, "self, config", "super().__init__(config)\n        self.fast = True"
    )
    cmd = command(box, "install", spec.payload())
    plan = endpoint.preflight_mutation(cmd)
    if drift == "super":
        monkeypatch.setattr(mod, "super", lambda: None, raising=False)
    elif drift == "defaults":
        monkeypatch.setattr(mod.Parent.__init__, "__defaults__", (None,))
    else:
        cls = mod.Parent if drift == "parent" else mod.Layer
        monkeypatch.setattr(cls, "__init__", lambda self, config: None)
    assert decode(endpoint.apply_prepared(cmd, plan))["code"] == "restart_required"
    assert all(vars(obj) == {"config": root["config"]} for obj in root["layers"])
