"""CPU conformance for dataclass tail fields and their transaction lifetime."""

import gc
import importlib
import inspect
import sys
from dataclasses import asdict, fields
from types import ModuleType
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import ManagedModule, discover_targets
from inferrsi.box.kernel.syntax import check_unstarted_edit
from inferrsi.box.protocol import Identity
from tests.box.conformance.test_structural_transactions import LocalLab, State, command, patch

BASE = """\
from dataclasses import dataclass, field

@dataclass
class Metadata:
    tokens: int

    def read(self):
        return self.tokens
"""

CANDIDATE = BASE.replace(
    "    tokens: int\n",
    "    tokens: int\n"
    "    limit: int | None = None\n"
    "    cache: dict[str, int] = field(default_factory=dict)\n",
).replace("return self.tokens", "return [self.tokens, self.limit, self.cache]")


@pytest.fixture
def participant(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    boxes = []

    def start(source=BASE, *, existing=True):
        name = "dataclass_repair_" + uuid4().hex[:8]
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
        mod = importlib.import_module(name)
        root = [mod.Metadata(3), mod.Metadata(4)] if existing else []
        state = State()
        managed = ManagedModule(tmp_path, mod, discover_targets(tmp_path, mod))
        endpoint = Endpoint(
            Identity("cpu", "lease", name, 0, "start"),
            {name: managed},
            {"read": lambda tokens: mod.Metadata(tokens).read()},
            state,
            repair_root=root,
        )
        box = Box(LocalLab(endpoint))
        boxes.append((name, box))
        return mod, root, state, endpoint, box

    yield start

    for name, box in reversed(boxes):
        box.close()
        sys.modules.pop(name, None)


@pytest.mark.parametrize("existing", [False, True])
def test_dataclass_fields_match_cold_and_uninstall(participant, monkeypatch, existing):
    check_unstarted_edit(BASE, CANDIDATE)
    mod, live, _, _, box = participant(existing=existing)
    owner = mod.Metadata
    baseline = inspect.signature(owner)
    baseline_slots = {name: id(value) for name, value in vars(owner).items()}
    original_hash = box.source(mod.__name__)["details"]["structure_hash"]
    cold = ModuleType("cold_dataclass")
    monkeypatch.setitem(sys.modules, cold.__name__, cold)
    exec(CANDIDATE, vars(cold))

    installed = box.install(patch(box, mod.__name__, CANDIDATE))
    assert installed["code"] == "ok", installed
    assert installed["details"]["instance_repairs"][f"{mod.__name__}:Metadata.__init__"] == {
        "instances": len(live),
        "field_writes": 2 * len(live),
    }
    assert mod.Metadata is owner
    assert inspect.signature(owner) == inspect.signature(cold.Metadata)
    assert owner.__match_args__ == cold.Metadata.__match_args__
    assert owner.__doc__ == cold.Metadata.__doc__
    assert tuple((f.name, f.type) for f in fields(owner)) == tuple(
        (f.name, f.type) for f in fields(cold.Metadata)
    )
    born = [owner(5), owner(6)]
    for obj in [*live, *born]:
        expected = cold.Metadata(obj.tokens)
        assert asdict(obj) == asdict(expected)
        assert repr(obj) == repr(expected)
        assert obj.read() == expected.read()
    assert len({id(obj.cache) for obj in [*live, *born]}) == len(live) + len(born)
    assert owner(1) == owner(1) and owner(1) != owner(1, 2)
    checked = box.check("read", 7)["details"]
    assert checked["output"] == [7, None, {}]
    assert checked["witnesses"][f"{mod.__name__}:Metadata.read"]["calls"] > 0

    assert box.uninstall()["code"] == "ok"
    assert mod.Metadata is owner and inspect.signature(owner) == baseline
    assert {name: id(value) for name, value in vars(owner).items()} == baseline_slots
    for obj in [*live, *born]:
        assert vars(obj) == {"tokens": obj.tokens}
        assert obj.read() == obj.tokens
    assert tuple(f.name for f in fields(owner)) == ("tokens",)
    assert box.source(mod.__name__)["details"]["structure_hash"] == original_hash


def test_dataclass_accepts_a_new_standard_library_factory_binding(participant):
    base = "from __future__ import annotations\n" + BASE.replace("dataclass, field", "dataclass")
    candidate = "from __future__ import annotations\n" + CANDIDATE
    check_unstarted_edit(base, candidate)
    mod, live, _, _, box = participant(base)
    installed = box.install(patch(box, mod.__name__, candidate))
    assert installed["code"] == "ok", installed
    assert mod.Metadata.__annotations__["cache"] == "dict[str, int]"
    assert live[0].cache is not live[1].cache
    assert box.uninstall()["code"] == "ok"
    assert "field" not in vars(mod) and vars(live[0]) == {"tokens": 3}


def test_discarded_dataclass_plans_release_generated_methods(participant):
    mod, _, state, endpoint, box = participant()
    spec = patch(box, mod.__name__, CANDIDATE)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        endpoint.preflight_mutation(command(box, "install", spec.payload()))
        state.fail = True
        rolled_back = box.install(spec)
        assert rolled_back["code"] == "rolled_back", rolled_back
        installed = box.install(patch(box, mod.__name__, CANDIDATE, name="retry"))
        assert installed["code"] == "ok", installed
    finally:
        if was_enabled:
            gc.enable()
    assert box.uninstall()["code"] == "ok"


@pytest.mark.parametrize("kind", ["missing-root-member", "subclass", "shadow", "non-tail"])
def test_dataclass_refuses_unverified_install_before_writes(participant, kind):
    mod, live, _, _, box = participant()
    source = CANDIDATE
    outside = None
    if kind == "missing-root-member":
        outside = mod.Metadata(10)
    elif kind == "subclass":
        outside = type("Child", (mod.Metadata,), {})
    elif kind == "shadow":
        live[1].cache = {}
    else:
        source = source.replace(
            "    tokens: int\n    limit: int | None = None\n",
            "    limit: int | None = None\n    tokens: int\n",
        )
    before = [vars(obj).copy() for obj in live]
    assert box.install(patch(box, mod.__name__, source))["code"] == "restart_required"
    assert [vars(obj) for obj in live] == before and not box.isolated
    assert outside is None or not hasattr(outside, "limit")


@pytest.mark.parametrize("decorator", ["dataclass(slots=True)", "dataclass(frozen=True)"])
def test_dataclass_refuses_a_layout_that_cannot_be_migrated(participant, decorator):
    mod, _, _, _, box = participant(BASE.replace("@dataclass\n", f"@{decorator}\n"))
    candidate = CANDIDATE.replace("@dataclass\n", f"@{decorator}\n")
    assert box.install(patch(box, mod.__name__, candidate))["code"] == "restart_required"
    assert tuple(f.name for f in fields(mod.Metadata)) == ("tokens",)


def test_dataclass_does_not_execute_a_candidate_annotation(participant):
    mod, _, _, _, box = participant(BASE + "\ndef annotation():\n    raise AssertionError\n")
    candidate = CANDIDATE.replace("limit: int | None", "limit: annotation()")
    candidate += "\ndef annotation():\n    raise AssertionError\n"
    receipt = box.install(patch(box, mod.__name__, candidate))
    assert receipt["code"] == "restart_required", receipt
    assert "dynamic annotation" in receipt["details"]["reason"]


def test_dataclass_refuses_an_alias_of_the_old_constructor(participant):
    mod, live, _, _, box = participant()
    old = mod.Metadata.__init__
    assert box.install(patch(box, mod.__name__, CANDIDATE))["code"] == "restart_required"
    assert mod.Metadata.__init__ is old and vars(live[0]) == {"tokens": 3}


@pytest.mark.parametrize("kind", ["dirty", "replacement", "untracked", "explicit"])
def test_dataclass_does_not_discard_unverified_state(participant, kind):
    mod, live, _, _, box = participant()
    assert box.install(patch(box, mod.__name__, CANDIDATE))["code"] == "ok"
    obj = mod.Metadata(8)
    if kind == "dirty":
        obj.cache["request"] = 7
    elif kind == "replacement":
        live[1].cache = {}
    elif kind == "untracked":
        obj = object.__new__(mod.Metadata)
    else:
        obj = mod.Metadata(8, cache={})
    receipt = box.uninstall()
    assert receipt["code"] == "in_doubt" and box.isolated, receipt
    assert hasattr(live[0], "cache")
    if kind == "dirty":
        assert obj.cache == {"request": 7}


def test_dataclass_isolates_when_the_candidate_constructor_is_retained(participant):
    mod, live, _, _, box = participant()
    assert box.install(patch(box, mod.__name__, CANDIDATE))["code"] == "ok"
    retained = mod.Metadata.__init__
    receipt = box.uninstall()
    assert receipt["code"] == "in_doubt" and box.isolated, receipt
    assert mod.Metadata.__init__ is retained and live[0].cache == {}


def test_dataclass_failed_install_restores_source_and_fields(participant):
    mod, live, state, _, box = participant()
    state.fail = True
    receipt = box.install(patch(box, mod.__name__, CANDIDATE))
    assert receipt["code"] == "rolled_back" and not box.isolated, receipt
    assert vars(live[0]) == {"tokens": 3}
    assert tuple(f.name for f in fields(mod.Metadata)) == ("tokens",)
    assert state.requests == 5
    assert box.check("read", 8)["details"]["output"] == 8
