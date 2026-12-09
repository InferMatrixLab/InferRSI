"""CPU transactions covering source-certified derived constructors."""

import ast
import importlib
import sys
from dataclasses import replace
from threading import Event, Thread
from types import ModuleType
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.branches import ActiveBranch
from inferrsi.box.kernel.repair_subclasses import enrolled_classes
from inferrsi.box.kernel.swap import ManagedModule
from inferrsi.box.patch import CompoundPatchSpec
from inferrsi.box.protocol import BoxError, Identity, decode
from tests.box.conformance.test_structural_transactions import LocalLab, State, command, patch

BASE = """\
class Parent:
    def __init__(self, size):
        self.size = size
"""
CANDIDATE = BASE.replace("self.size = size", "self.enabled = True\n        self.size = size")


@pytest.fixture
def derived_lab(tmp_path, monkeypatch):
    module_names = []
    boxes = []
    monkeypatch.syspath_prepend(str(tmp_path))

    def load(source):
        name = "derived_" + uuid4().hex
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
        importlib.invalidate_caches()
        module_names.append(name)
        return importlib.import_module(name)

    def start(declaration, *, guarded=False, enrolled=True, attest=True, substitute=False):
        parent = load(BASE)
        original_parent = parent.Parent
        child = load(f"from {parent.__name__} import Parent\n" + declaration)
        witnesses = {name: cls for name, cls in vars(child).items() if type(cls) is type}
        if substitute:
            original = child.Leaf
            body = dict(vars(original))
            body.pop("__dict__", None)
            body.pop("__weakref__", None)
            child.Leaf = type("Leaf", original.__bases__, body)
        base = ManagedModule(tmp_path, parent, {}, class_witnesses={"Parent": original_parent})

        def verify(module):
            if module.FLAG is not True:
                raise BoxError("binding_mismatch", "test branch fact changed")

        branch = ActiveBranch(ast.dump(ast.Name("FLAG", ast.Load())), True, (), verify)
        modules = {parent.__name__: base}
        if enrolled:
            modules[child.__name__] = ManagedModule(
                tmp_path,
                child,
                {},
                branch=branch if guarded else None,
                class_witnesses=witnesses if attest else None,
            )
        root = [parent.Parent(2), child.Leaf(2)]
        endpoint = Endpoint(
            Identity("cpu", "lease", parent.__name__, 0, "start"),
            modules,
            {},
            State(),
            repair_root=root,
        )
        box = Box(LocalLab(endpoint))
        boxes.append(box)
        spec = replace(patch(box, parent.__name__, CANDIDATE), repairs={"Parent": {}})
        return box, spec, root, child

    yield start
    for box in boxes:
        box.close()
    for name in module_names:
        sys.modules.pop(name, None)


@pytest.mark.parametrize(
    "declaration",
    [
        "class Leaf(Parent): pass",
        "class Mid(Parent):\n"
        "    def __init__(self, size):\n"
        "        super().__init__(size)\n"
        "        self.mid = size\n"
        "class Leaf(Mid):\n"
        "    def __init__(self, size):\n"
        "        super(Leaf, self).__init__(size)\n"
        "        self.leaf = 1",
        "class Leaf(Parent):\n    def __init__(self, size):\n        Parent.__init__(self, size)",
    ],
)
def test_derived_repair_lifetime(derived_lab, declaration):
    box, spec, root, child = derived_lab(declaration)
    old = vars(root[1]).copy()
    receipt = box.install(spec)
    assert receipt["code"] == "ok", receipt
    fresh = child.Leaf(2)
    assert fresh.enabled is root[1].enabled is root[0].enabled is True
    assert {k: v for k, v in vars(fresh).items() if not k.startswith("__inferrsi")} == {
        **old,
        "enabled": True,
    }
    assert box.uninstall()["code"] == "ok"
    assert vars(root[0]) == {"size": 2}
    assert vars(fresh) == vars(root[1]) == old


def test_attested_branch_must_still_select_derived_class(derived_lab):
    source = (
        "FLAG = True\nif FLAG:\n    class Leaf(Parent): pass\n"
        "else:\n    class Leaf(Parent):\n        def __init__(self, size): pass\n"
    )
    box, spec, root, mod = derived_lab(source, guarded=True)
    assert box.install(spec)["code"] == "ok"
    assert box.uninstall()["code"] == "ok"
    mod.FLAG = False
    assert (
        box.install(replace(spec, generation=box.identity.generation))["code"] == "restart_required"
    )
    assert vars(root[1]) == {"size": 2}


@pytest.mark.parametrize("attest", [True, False])
def test_existing_subclass_is_certified_before_its_first_instance(derived_lab, attest):
    source = (
        "class Leaf(Parent):\n    def origin(self): return __class__\nclass Dormant(Leaf): pass"
    )
    box, spec, root, child = derived_lab(source, attest=attest)
    original = child.Parent.__init__.__code__
    receipt = box.install(spec)
    if not attest:
        assert receipt["code"] == "restart_required", receipt
        assert child.Parent.__init__.__code__ is original
        assert all(vars(obj) == {"size": 2} for obj in root)
        return
    assert receipt["code"] == "ok", receipt
    born = child.Dormant(2)
    assert born.enabled is True
    assert box.uninstall()["code"] == "ok"
    assert vars(born) == {"size": 2}


def test_non_tail_insert_respects_fields_before_and_after_super(derived_lab):
    source = (
        "class Mid(Parent):\n"
        "    def __init__(self, size):\n"
        "        self.mid_rank = 1\n"
        "        super().__init__(size)\n"
        "        self.mid_result = 2\n"
        "class Leaf(Mid):\n"
        "    def __init__(self, size):\n"
        "        self.rank = 0\n"
        "        super().__init__(size)\n"
        "        self.result = 3\n"
    )
    box, spec, root, child = derived_lab(source)
    previous = tuple(vars(root[1]))
    receipt = box.install(spec)
    assert receipt["code"] == "ok", receipt
    born = child.Leaf(2)
    for obj in (born, root[1]):
        assert tuple(k for k in vars(obj) if not k.startswith("__inferrsi")) == (
            "rank",
            "mid_rank",
            "enabled",
            "size",
            "mid_result",
            "result",
        )
    assert box.uninstall()["code"] == "ok"
    assert tuple(vars(born)) == tuple(vars(root[1])) == previous


def test_unenrolled_subclass_appearing_after_prepare_prevents_commit(derived_lab):
    box, spec, root, child = derived_lab("class Leaf(Parent): pass")
    endpoint = box._lab.endpoint
    cmd = command(box, "install", spec.payload())
    prepared = endpoint.preflight_mutation(cmd)

    class Later(child.Leaf):
        pass

    assert decode(endpoint.apply_prepared(cmd, prepared))["code"] == "restart_required"
    assert all(vars(obj) == {"size": 2} for obj in (*root, Later(2)))


def test_new_uncertified_receiver_after_commit_fails_closed(derived_lab):
    box, spec, root, child = derived_lab("class Leaf(Parent): pass")
    assert box.install(spec)["code"] == "ok"

    class Later(child.Leaf):
        pass

    with pytest.raises(BoxError) as exc:
        Later(2)
    assert exc.value.code == "restart_required"
    assert box.uninstall()["code"] == "ok"
    assert all(vars(obj) == {"size": 2} for obj in (*root, Later(2)))


@pytest.mark.parametrize(
    "body",
    [
        "if size: super().__init__(size)",
        "if not size: return\n        super().__init__(size)",
        "super().__init__(size)\n        self.cached = getattr(self, 'enabled', False)",
        "super().__init__(size)\n        self.enabled = False",
        "super().__init__(size)\n        self.cached = self.check()",
        "super().__init__(size)\n        self.cached = vars(self).copy()",
    ],
)
def test_derived_path_requires_independent_unconditional_delegate(derived_lab, body):
    declaration = (
        "class Leaf(Parent):\n    def __init__(self, size):\n        "
        + body
        + "\n    def check(self): return False\n"
    )
    box, spec, root, _ = derived_lab(declaration)
    before = [dict(vars(obj)) for obj in root]
    assert box.install(spec)["code"] == "restart_required"
    assert [dict(vars(obj)) for obj in root] == before


@pytest.mark.parametrize(
    "case", ["unmanaged", "dynamic", "swapped", "setter", "slot", "shadow", "untrusted-super"]
)
def test_derived_identity_and_storage_are_required(derived_lab, case):
    declaration = {
        "dynamic": 'Leaf = type("Leaf", (Parent,), {})',
        "setter": (
            "class Leaf(Parent):\n"
            "    def __setattr__(self, name, value): object.__setattr__(self, name, value)"
        ),
        "slot": "class Leaf(Parent): __slots__ = ('enabled',)",
        "shadow": "class Leaf(Parent): enabled = property(lambda self: False)",
        "untrusted-super": (
            "class Leaf(Parent):\n    def __init__(self, size): super().__init__(size)"
        ),
    }.get(case, "class Leaf(Parent): pass")
    box, spec, root, child = derived_lab(declaration, enrolled=case != "unmanaged")
    if case == "swapped":
        child.Leaf = type("Leaf", (child.Parent,), {"__module__": child.__name__})
        root[1] = child.Leaf(2)
    if case == "untrusted-super":
        child.super = lambda: None
    before = [dict(vars(obj)) for obj in root]
    assert box.install(spec)["code"] == "restart_required"
    assert [dict(vars(obj)) for obj in root] == before


def test_inherited_suffix_field_cannot_acquire_a_descriptor(derived_lab):
    declaration = (
        "class Leaf(Parent):\n"
        "    size = property(lambda self: self.saved, lambda self, n: setattr(self, 'saved', n))"
    )
    box, spec, root, _ = derived_lab(declaration)
    assert box.install(spec)["code"] == "restart_required"
    assert vars(root[0]) == {"size": 2} and vars(root[1]) == {"saved": 2}


def test_storage_check_includes_mixin_after_owner(derived_lab):
    declaration = (
        "class Mixin:\n"
        "    def __getattribute__(self, name): return object.__getattribute__(self, name)\n"
        "class Leaf(Parent, Mixin): pass"
    )
    box, spec, root, _ = derived_lab(declaration)
    assert box.install(spec)["code"] == "restart_required"
    assert all(vars(obj) == {"size": 2} for obj in root)


@pytest.mark.parametrize("method", ["pass", "def origin(self): return __class__"])
@pytest.mark.parametrize("attest", [False, True])
def test_same_named_replacement_before_enrollment_is_refused(derived_lab, method, attest):
    box, spec, root, _ = derived_lab(
        "class Leaf(Parent):\n    " + method, attest=attest, substitute=True
    )
    assert box.install(spec)["code"] == "restart_required"
    assert all(vars(obj) == {"size": 2} for obj in root)


@pytest.mark.parametrize(
    "method,code", [("pass", "restart_required"), ("def origin(self): return __class__", "ok")]
)
def test_lexical_cell_can_witness_an_unattested_source_class(derived_lab, method, code):
    box, spec, _, _ = derived_lab("class Leaf(Parent):\n    " + method, attest=False)
    assert box.install(spec)["code"] == code


def test_enrollment_does_not_call_unrelated_class_hooks():
    class Metadata:
        def __eq__(self, _):
            pytest.fail("class metadata equality was invoked")

        def __get__(self, *_):
            pytest.fail("class metadata descriptor was invoked")

    class Unrelated:
        __module__ = Metadata()

    module = ModuleType("test_class_identities")
    module.Unrelated = Unrelated
    assert enrolled_classes(module, {}) == {}


@pytest.mark.parametrize("parent_call", ["super().__init__(size)", "Parent.__init__(self, size)"])
def test_thin_constructor_with_cross_module_parent_and_live_subclass(derived_lab, parent_call):
    declaration = (
        "class Middle(Parent): pass\n"
        f"class Leaf(Middle):\n    def __init__(self, size):\n        {parent_call}\n"
        "        self.tail = size"
    )
    box, _, root, child = derived_lab(declaration)
    source = box.source(child.__name__)["details"]["source"].replace(
        "class Middle(Parent): pass",
        "class Middle(Parent):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__(*args, **kwargs)\n"
        "        self.fast = []",
    )
    spec = replace(patch(box, child.__name__, source), repairs={"Middle": {}})
    receipt = box.install(spec)
    if parent_call.startswith("Parent."):
        assert receipt["code"] == "restart_required", receipt
        assert vars(root[1]) == {"size": 2, "tail": 2}
        assert "__init__" not in vars(child.Middle)
        return
    assert receipt["code"] == "ok", receipt["details"]
    born = child.Leaf(2)
    for obj in (root[1], born):
        assert [k for k in vars(obj) if not k.startswith("__inferrsi")] == ["size", "fast", "tail"]
    assert born.fast is not root[1].fast and born.fast == []
    assert box.uninstall()["code"] == "ok"
    assert "__init__" not in vars(child.Middle)
    assert vars(root[1]) == vars(born) == {"size": 2, "tail": 2}


def test_active_derived_constructor_blocks_quiescence(derived_lab):
    box, spec, root, child = derived_lab(
        "class Leaf(Parent):\n    def __init__(self, size): super().__init__(size)"
    )
    paused, resume = Event(), Event()

    def trace(frame, event, arg):
        if frame.f_code is child.Leaf.__init__.__code__ and event == "call":
            paused.set()
            resume.wait(10)

    def construct():
        sys.settrace(trace)
        try:
            child.Leaf(2)
        finally:
            sys.settrace(None)

    thread = Thread(target=construct)
    thread.start()
    try:
        assert paused.wait(5)
        assert box.install(spec)["code"] == "unsafe_point"
        assert all(vars(obj) == {"size": 2} for obj in root)
    finally:
        resume.set()
        thread.join()


@pytest.mark.parametrize("stacked", [False, True], ids=["compound", "stacked"])
def test_overlapping_parent_and_child_constructor_repairs(derived_lab, stacked):
    box, parent, root, child = derived_lab(
        "class Leaf(Parent):\n    def __init__(self, size):\n        super().__init__(size)\n"
    )
    if stacked:
        assert box.install(parent)["code"] == "ok"
    source = box.source(child.__name__)["details"]["source"]
    leaf = replace(
        patch(box, child.__name__, source + "        self.route = 7\n", name="leaf"),
        repairs={"Leaf": {}},
    )
    before = [vars(obj).copy() for obj in root]
    parent_code, leaf_code = child.Parent.__init__.__code__, child.Leaf.__init__.__code__
    spec = leaf if stacked else CompoundPatchSpec("overlap", (parent, leaf))
    rejected = box.install(spec)
    assert rejected["code"] == "restart_required", rejected
    assert [vars(obj) for obj in root] == before
    assert child.Parent.__init__.__code__ is parent_code
    assert child.Leaf.__init__.__code__ is leaf_code
    if stacked:
        assert box.uninstall(parent.patch_id)["code"] == "ok"
    assert all(vars(obj) == {"size": 2} for obj in root)
