"""CPU conformance for dataclass tail fields and their transaction lifetime."""

import gc
import importlib
import inspect
import sys
from dataclasses import asdict, fields, replace
from types import ModuleType, SimpleNamespace
from typing import get_type_hints
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.field_annotations import annotation_binding_lines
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

    def start(source=BASE, *, existing=True, caches=None, auto_bind=False):
        name = "dataclass_repair_" + uuid4().hex[:8]
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
        mod = importlib.import_module(name)
        root = [mod.Metadata(3), mod.Metadata(4)] if existing else []
        state = State()
        managed = ManagedModule(
            tmp_path, mod, discover_targets(tmp_path, mod), annotation_caches=caches,
        )
        endpoint = Endpoint(
            Identity("cpu", "lease", name, 0, "start"),
            {name: managed},
            {"read": lambda tokens: mod.Metadata(tokens).read()},
            state,
            repair_root=root,
            auto_bind_modules=auto_bind,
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


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("is_dataclass", [False, True])
def test_existing_annotation_matches_cold_and_preserves_identity(
    participant, monkeypatch, deferred, is_dataclass,
):
    source = BASE if is_dataclass else BASE.replace("@dataclass\n", "")
    if deferred:
        source = "from __future__ import annotations\n" + source
    cached = {}
    mod, live, _, _, box = participant(
        source, existing=is_dataclass, caches={"Metadata": (lambda: cached,)}, auto_bind=True,
    )
    owner = mod.Metadata
    mapping = owner.__annotations__
    constructor = owner.__init__
    field = fields(owner)[0] if is_dataclass else None
    init_mapping = constructor.__annotations__ if is_dataclass else None
    snapshot = cached[owner] = get_type_hints(owner)
    signature = inspect.signature(owner)
    changed = source.replace("tokens: int", "tokens: int | None")
    cold = ModuleType("cold_existing_annotations")
    monkeypatch.setitem(sys.modules, cold.__name__, cold)
    exec(changed, vars(cold))
    check_unstarted_edit(source, changed)

    installed = box.install(patch(box, mod.__name__, changed))
    assert installed["code"] == "ok", installed
    assert installed["details"]["runtime_targets"] == {mod.__name__: []}
    assert set(installed["details"]["annotation_writes"][mod.__name__]) == {"Metadata.tokens"}
    assert owner is mod.Metadata and mapping is owner.__annotations__
    assert owner.__annotations__ == cold.Metadata.__annotations__
    assert constructor is owner.__init__ and owner not in cached
    assert snapshot == {"tokens": int}
    cached[owner] = get_type_hints(owner)
    assert cached[owner] == {"tokens": int | None}
    if is_dataclass:
        assert field is fields(owner)[0] and field.type is mapping["tokens"]
        assert init_mapping is constructor.__annotations__
        assert inspect.signature(owner) == inspect.signature(cold.Metadata)
        assert live[0].read() == 3

    removed = box.uninstall()
    assert removed["code"] == "ok", removed
    assert owner not in cached and snapshot == get_type_hints(owner)
    assert constructor is owner.__init__ and signature == inspect.signature(owner)
    assert mapping["tokens"] == ("int" if deferred else int)


@pytest.mark.parametrize("annotation", ["print('unexpected')", "InitVar[int]", "ClassVar[int]",
                                        "KW_ONLY", "Optional[int]", "(int, str)", "None | None"])
def test_existing_annotation_rejects_dynamic_or_different_field_category(participant, annotation):
    source = "from dataclasses import InitVar, KW_ONLY\n"
    source += "from typing import ClassVar, Optional\n" + BASE
    mod, _, _, _, box = participant(source)
    field = fields(mod.Metadata)[0]
    changed = source.replace("tokens: int", "tokens: " + annotation)
    result = box.install(patch(box, mod.__name__, changed))
    assert result["code"] == "restart_required", result
    assert field.type is int and mod.Metadata.__annotations__["tokens"] is int


def test_existing_annotation_and_guarded_body_commit_and_reverse_together(participant):
    source = BASE.replace("    def read(self):\n        return self.tokens\n", """\
    if True:
        def read(self):
            return self.tokens
    else:
        def read(self):
            return self.tokens
""")
    mod, live, _, _, box = participant(source, auto_bind=True)
    parent = live[0].read
    code = parent.__func__.__code__
    changed = source.replace("tokens: int", "tokens: int | None").replace(
        "return self.tokens", "return self.tokens + 10", 1,
    )
    installed = box.install(patch(box, mod.__name__, changed))
    assert installed["code"] == "ok", installed
    assert parent() == 13 and get_type_hints(mod.Metadata)["tokens"] == int | None
    assert box.uninstall()["code"] == "ok"
    assert parent.__func__.__code__ is code and parent() == 3
    assert get_type_hints(mod.Metadata)["tokens"] is int


def test_annotation_uninstall_cannot_restore_a_detached_field(participant):
    mod, _, _, _, box = participant()
    installed = box.install(patch(box, mod.__name__, BASE.replace("tokens: int", "tokens: str")))
    assert installed["code"] == "ok", installed
    from copy import copy

    fields_by_name = mod.Metadata.__dataclass_fields__
    detached = fields_by_name["tokens"]
    fields_by_name["tokens"] = copy(detached)
    result = box.uninstall()
    assert result["code"] == "in_doubt" and box.isolated, result
    assert mod.Metadata.__annotations__["tokens"] is detached.type is str


def test_annotation_edit_preserves_unmodified_dataclass_field_categories(participant):
    source = """\
from dataclasses import InitVar, KW_ONLY, dataclass
from typing import ClassVar, Optional

@dataclass
class Metadata:
    kind: ClassVar[int] = 1
    tokens: int
    seed: InitVar[int] = 0
    _: KW_ONLY
    other: Optional[int] = None

    def __post_init__(self, seed):
        self.tokens += seed

    def read(self):
        return self.tokens
"""
    mod, _, _, _, box = participant(source)
    owner = mod.Metadata
    original = inspect.signature(owner)
    field = fields(owner)[0]
    snapshot = dict(owner.__annotations__)
    installed = box.install(patch(box, mod.__name__, source.replace("tokens: int", "tokens: str")))
    assert installed["code"] == "ok", installed
    assert fields(owner)[0] is field and field.type is str
    after = inspect.signature(owner)
    assert after.parameters["tokens"].annotation is str
    assert all(after.parameters[name] == original.parameters[name] for name in ("seed", "other"))
    assert owner(2, 3).read() == 5
    assert box.uninstall()["code"] == "ok" and owner.__annotations__ == snapshot


@pytest.mark.parametrize("scope", ["class", "module", "attribute"])
def test_immediate_annotation_rejects_a_late_rebinding(participant, scope):
    source = BASE.replace("@dataclass\n", "")
    if scope == "class":
        source = source.replace(
            "    tokens: int", "    Alias = int\n    tokens: int\n    Alias = str",
        )
    elif scope == "module":
        source = "Alias = int\n" + source + "\nAlias = str\n"
    else:
        source = (
            "from types import ModuleType\nProvider = ModuleType('provider')\n"
            "Provider.Alias = int\n"
            + source + "\nProvider.Alias = str\n"
        )
    mod, _, _, _, box = participant(source, existing=False)
    annotation = "Provider.Alias" if scope == "attribute" else "Alias"
    candidate = source.replace("tokens: int", f"tokens: {annotation}")
    result = box.install(patch(box, mod.__name__, candidate))
    assert result["code"] == "restart_required", result
    assert mod.Metadata.__annotations__ == {"tokens": int}


@pytest.mark.parametrize("argument", ["Alias", "UnboundAlias"])
def test_deferred_generic_annotation_verifies_nested_references(
    participant, monkeypatch, argument,
):
    source = "from __future__ import annotations\nAlias = int\n" + BASE
    mod, _, _, _, box = participant(source)
    candidate = source.replace("tokens: int", f"tokens: list[{argument!r}]")
    result = box.install(patch(box, mod.__name__, candidate))
    if argument == "Alias":
        assert result["code"] == "ok", result
        cold = ModuleType("cold_nested_annotation")
        monkeypatch.setitem(sys.modules, cold.__name__, cold)
        exec(candidate, vars(cold))
        assert mod.Metadata.__annotations__ == cold.Metadata.__annotations__
        assert get_type_hints(mod.Metadata) == get_type_hints(cold.Metadata)
        assert box.uninstall()["code"] == "ok"
    else:
        assert result["code"] == "restart_required", result
        assert get_type_hints(mod.Metadata) == {"tokens": int}


def test_existing_annotation_does_not_require_a_generated_repr(participant):
    source = BASE + "\n    def __repr__(self):\n        return f'Metadata<{self.tokens}>'\n"
    mod, live, _, _, box = participant(source)
    formatter = mod.Metadata.__repr__
    candidate = source.replace("tokens: int", "tokens: str")
    result = box.install(patch(box, mod.__name__, candidate))
    assert result["code"] == "ok", result
    assert mod.Metadata.__repr__ is formatter and repr(live[0]) == "Metadata<3>"
    assert box.uninstall()["code"] == "ok"



@pytest.mark.parametrize(("assignment", "path"), [
    ("Provider.Alias = str", ("Provider", "Alias")),
    ("Provider.Alias = 3", ("Provider", "Alias")),
    ("torch.npu.Event = None", ("torch", "npu", "Event")),
])
def test_annotation_binding_lines_records_attribute_owner(assignment, path):
    code = compile("pass\n" + assignment, "<annotations>", "exec")
    assert annotation_binding_lines(code) == {path: 2}


def test_annotation_binding_lines_uses_multiline_assignment_target():
    from inferrsi.box.kernel.field_annotations import annotation_binding_lines

    code = compile("# header\nTypes.Type = (\n    str\n)\n", "<binding>", "exec")
    assert annotation_binding_lines(code) == {("Types", "Type"): 2}


@pytest.mark.parametrize("modern", [False, True], ids=["legacy", "py313"])
def test_annotation_binding_lines_tracks_instruction_lines(monkeypatch, modern):
    from inferrsi.box.kernel import field_annotations

    def instruction(opname, name, line, starts):
        if modern:
            return SimpleNamespace(opname=opname, argval=name, line_number=line, starts_line=starts)
        return SimpleNamespace(opname=opname, argval=name, starts_line=line if starts else None)

    steps = [
        instruction("LOAD_NAME", "str", 7, True),
        instruction("STORE_NAME", "Alias", 7, False),
        instruction("DELETE_NAME", "Other", None, True),
    ]
    monkeypatch.setattr(field_annotations, "dis", SimpleNamespace(get_instructions=lambda _: steps))
    assert annotation_binding_lines(SimpleNamespace(co_firstlineno=1)) == {
        ("Alias",): 7, ("Other",): 7,
    }


def test_existing_annotation_requires_structural_discovery(participant):
    mod, _, _, _, box = participant()
    candidate = patch(box, mod.__name__, BASE.replace("tokens: int", "tokens: str"))
    refused = box.install(replace(candidate, targets=("Metadata.tokens",)))
    assert refused["code"] == "restart_required", refused
    assert refused["details"]["reason"] == "class annotation edits require structural discovery"
    assert mod.Metadata.__annotations__["tokens"] is int
    assert box.install(candidate)["code"] == "ok"
    assert mod.Metadata.__annotations__["tokens"] is str
