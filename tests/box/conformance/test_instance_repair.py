"""CPU conformance for live constructor fields and their transaction lifetime."""

import gc
import importlib
import sys
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import replace
from types import ModuleType
from uuid import uuid4
from weakref import ref

import pytest

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import ManagedModule, discover_targets
from inferrsi.box.protocol import BoxError, Identity, decode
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
def pristine_fields():
    return set()


@pytest.fixture
def lab(tmp_path, monkeypatch, request, pristine_fields):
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
        pristine_field=(
            (lambda obj, name: (obj, name) in pristine_fields)
            if pristine_fields is not None
            else None
        ),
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


def test_container_subclass_storage_attributes_slots_and_duplicate_paths(lab):
    box, _, mod, root, state = lab
    config = root["config"]
    direct = root["layers"][0]

    def unexpected(*args, **kwargs):
        pytest.fail("instance census called an overridden container operation")

    class LayerMap(defaultdict):
        __slots__ = ("extra", "__dict__")
        __iter__ = keys = values = items = get = __getitem__ = unexpected

    class LayerList(list):
        __iter__ = __getitem__ = unexpected

    class Holder:
        pass

    keyed, counted, slotted, attribute, in_list, in_dict = (mod.Layer(config) for _ in range(6))
    owned = LayerMap(unexpected)
    owned[keyed] = Counter({counted: 1})
    owned.extra = slotted
    owned.layer = attribute
    owned["config"] = config
    owned["sequence"] = LayerList([direct, in_list, keyed, owned])
    holder = Holder()
    holder.__dict__ = LayerMap(unexpected, layer=in_dict)
    root.update(owned=owned, holder=holder)
    all_layers = [*root["layers"], keyed, counted, slotted, attribute, in_list, in_dict]
    spec = candidate(box, mod)
    spec.repairs["Layer"]["group"] = {"from": "worker.owned.config.group"}

    state.fail = True
    assert box.install(spec)["code"] == "rolled_back"
    assert all(vars(obj) == {"config": config} for obj in all_layers)
    spec = replace(spec, generation=box.identity.generation)
    installed = box.install(spec)
    assert installed["code"] == "ok", installed
    assert installed["details"]["instance_repairs"][mod.__name__ + ":Layer.__init__"] == {
        "instances": len(all_layers),
        "field_writes": 5 * len(all_layers),
    }
    assert all(obj.group is config["group"] and obj.run(2) == 6 for obj in all_layers)
    assert box.uninstall()["code"] == "ok"
    assert all(vars(obj) == {"config": config} and obj.run(2) == 3 for obj in all_layers)


@pytest.mark.parametrize("container", [list, tuple, set, frozenset, deque, dict, OrderedDict])
def test_builtin_subclass_iterators_are_never_called(lab, container):
    box, _, mod, root, _ = lab
    hidden = mod.Layer(root["config"])

    class Carrier(container):
        def __iter__(self):
            pytest.fail("instance census called a custom iterator")

    value = Carrier({hidden: hidden} if issubclass(container, dict) else (hidden,))
    root["hidden"] = value
    assert box.install(candidate(box, mod))["code"] == "ok"
    assert hidden.run(1) == 5
    assert box.uninstall()["code"] == "ok"
    assert hidden.run(1) == 2


def test_failed_reset_cannot_certify_nested_existing_state(lab):
    box, _, mod, root, state = lab

    # The module-owned object participates in rollback verification even when
    # the instance under repair is reached separately from the enrolled root.
    class Route:
        enabled = False

    route = Route()
    mod.route_cache = defaultdict(dict, {route: root["layers"][0]})

    def fail():
        route.enabled = True
        raise RuntimeError("injected failure after an unjournaled write")

    state.reset = fail
    result = box.install(candidate(box, mod))
    assert result["code"] == "in_doubt" and box.isolated


@pytest.mark.parametrize(
    ("lab", "shadow"),
    [
        (BASE, False),
        (BASE.replace("self, config):", "self, config, *, set=tuple):"), True),
        (BASE.replace("ROWS = 2", "set = tuple\nROWS = 2"), True),
    ],
    indirect=["lab"],
)
def test_nested_factory_uses_the_constructor_binding(lab, shadow):
    box, _, mod, root, _ = lab
    before = box.source(mod.__name__)["details"]["source"]
    after = before.replace(
        "self.config = config", "self.config = config\n        self.history = [set()]"
    )
    spec = replace(patch(box, mod.__name__, after), repairs={"Layer": {}})
    result = box.install(spec)
    if shadow:
        assert result["code"] == "restart_required"
        assert all("history" not in vars(obj) for obj in root["layers"])
    else:
        assert result["code"] == "ok"
        fresh = mod.Layer(root["config"])
        assert fresh.history == root["layers"][0].history == [set()]
        assert fresh.history[0] is not root["layers"][0].history[0]
        assert box.uninstall()["code"] == "ok"


def test_undo_values_follow_instance_lifetime_and_restore_singular_reference(lab):
    box, _, mod, root, state = lab

    class Group:
        pass

    def cyclic_config():
        group = Group()
        return {"group": group, "enabled": True}

    prior = Group()
    live = root["layers"][0]
    live.group = prior
    prior.owner = live
    weak_prior = ref(prior)
    del prior
    config = cyclic_config()
    before = mod.Layer(config)
    config["group"].owner = before
    root["layers"].append(before)
    weak_before, weak_group = ref(before), ref(config["group"])
    del before, config

    spec = candidate(box, mod)
    spec.repairs["Layer"]["group"] = {"from": "instance.config.group"}
    assert box.install(spec)["code"] == "ok"
    root["layers"].pop()
    config = cyclic_config()
    after = mod.Layer(config)
    config["group"].owner = after
    weak_after, weak_new_group = ref(after), ref(config["group"])
    del after, config
    gc.collect()
    assert all(weak() is None for weak in (weak_before, weak_group, weak_after, weak_new_group))
    assert weak_prior() is not None and live.group is root["config"]["group"]
    state.fail = True
    assert box.uninstall()["code"] == "rolled_back"
    assert live.group is root["config"]["group"] and weak_prior() is not None
    assert box.uninstall()["code"] == "ok"
    assert live.group is weak_prior() and live.group.owner is live
    assert set(vars(live)) == {"config", "group"}


def test_instance_metadata_collision_and_replacement(lab):
    box, _, mod, root, _ = lab
    live = root["layers"][0]
    key = "__inferrsi_box_repair___init___Layer__"
    occupied = vars(live)[key] = object()
    assert box.install(candidate(box, mod))["code"] == "restart_required"
    assert vars(live).pop(key) is occupied
    assert box.install(candidate(box, mod))["code"] == "ok"
    vars(live)[key] = object()
    assert box.uninstall()["code"] == "in_doubt"
    assert box.isolated


def test_metaclass_equality_is_unused_in_census_and_reversal(lab):
    box, _, mod, root, _ = lab
    compared = []

    class ObservedMeta(type):
        def __eq__(cls, other):
            compared.append(other)
            return type.__eq__(cls, other)

    class Layers(list, metaclass=ObservedMeta):
        __slots__ = ("slotted", "__dict__")

    config = root["config"]
    member, slotted, attribute = (mod.Layer(config) for _ in range(3))
    holder = Layers([member, root["layers"][0]])
    holder.slotted = slotted
    holder.attribute = attribute
    root["holder"] = mod.holder = holder
    instances = [*root["layers"], member, slotted, attribute]
    spec = candidate(box, mod)
    compared.clear()
    receipt = box.install(spec)
    assert receipt["code"] == "ok", receipt
    assert receipt["details"]["instance_repairs"][mod.__name__ + ":Layer.__init__"] == {
        "instances": len(instances),
        "field_writes": 5 * len(instances),
    }
    assert all(obj.run(3) == 7 and obj.group is config["group"] for obj in instances)
    assert box.uninstall()["code"] == "ok"
    assert all(vars(obj) == {"config": config} and obj.run(3) == 4 for obj in instances)
    assert compared == []


@pytest.mark.parametrize(
    "lab",
    [
        BASE.replace(
            "self.config = config",
            "self.config = config\n        layer = self\n"
            '        self.route = getattr(layer, "enabled", False)',
        ),
        BASE.replace(
            "self.config = config",
            "self.config = config\n        state = vars(self)\n"
            '        self.route = state.get("enabled", False)',
        ),
    ],
    indirect=True,
)
def test_new_fields_follow_existing_constructor_alias_reads(lab):
    box, _, mod, root, _ = lab
    before = box.source(mod.__name__)["details"]["source"]
    additions = {"Layer": {}}

    def install(source):
        return box.install(replace(patch(box, mod.__name__, source), repairs=additions))

    initial_code = mod.Layer.__init__.__code__
    early = before.replace(
        "        self.route =", "        self.enabled = True\n        self.route ="
    )
    assert install(early)["code"] == "restart_required"
    assert mod.Layer.__init__.__code__ is initial_code
    assert all(vars(obj) == {"config": root["config"], "route": False} for obj in root["layers"])
    assert box.check("run", 3)["details"]["output"] == 4

    late = before.replace("\n    def run", "        self.enabled = True\n\n    def run")
    assert install(late)["code"] == "ok"
    fresh = mod.Layer(root["config"])
    for obj in [*root["layers"], fresh]:
        assert obj.route is False and obj.enabled is True
    assert box.uninstall()["code"] == "ok"
    assert all(
        vars(obj) == {"config": root["config"], "route": False} for obj in [*root["layers"], fresh]
    )


@pytest.mark.parametrize(
    "lab",
    [
        BASE.replace("ROWS = 2", "ROWS = 2\nlimit = 8").replace(
            "self.config = config", "self.config = config\n        self.route = limit"
        ),
        BASE.replace("ROWS = 2", "ROWS = 2\nlimit = 8").replace(
            "self.config = config", "self.config = config\n        self.route = (lambda: limit)()"
        ),
        BASE.replace(
            "self.config = config",
            "self.config = config\n        self.route = locals().get('limit', 8)",
        ),
        BASE.replace("self, config):", "self, config, **options):").replace(
            "self.config = config",
            "self.config = config\n        self.route = options.get('limit', 8)",
        ),
    ],
    indirect=True,
)
def test_new_keyword_must_preserve_original_bindings(lab):
    box, _, mod, root, _ = lab
    original = box.source(mod.__name__)["details"]["source"]
    candidate_source = original.replace("self, config", "self, config, *, limit=2", 1)
    candidate_source = candidate_source.replace(
        "\n    def run", "        self.max_rows = limit\n\n    def run"
    )
    spec = replace(
        patch(box, mod.__name__, candidate_source), repairs={"Layer": {"max_rows": {"value": 2}}}
    )
    code = mod.Layer.__init__.__code__
    assert box.install(spec)["code"] == "restart_required"
    assert mod.Layer.__init__.__code__ is code and not box.isolated
    assert all(obj.route == 8 and not hasattr(obj, "max_rows") for obj in root["layers"])
    assert box.check("run", 2)["details"]["output"] == 3


@pytest.mark.parametrize(
    "lab",
    [
        BASE.replace(
            "class Layer:",
            "calls = []\n\ndef initial():\n    calls.append(1)\n    return []\n\nclass Layer:",
        )
        .replace("self, config):", "self, config, history=initial(), *, routes=initial()):")
        .replace(
            "self.config = config",
            "self.config = config\n        self.history = history\n        self.routes = routes",
        )
    ],
    indirect=True,
)
def test_adding_keyword_preserves_existing_default_objects(lab):
    box, _, mod, root, state = lab
    ctor = mod.Layer.__init__
    positional, keywords = ctor.__defaults__, ctor.__kwdefaults__
    history, routes = positional[0], keywords["routes"]
    history.append("old")
    original = box.source(mod.__name__)["details"]["source"]
    new = original.replace("routes=initial()):", "routes=initial(), limit: int=4):")
    new = new.replace("\n    def run", "        self.max_rows = limit\n\n    def run")
    spec = replace(patch(box, mod.__name__, new), repairs={"Layer": {"max_rows": {"value": 4}}})
    state.fail = True
    assert box.install(spec)["code"] == "rolled_back"
    assert list(keywords) == ["routes"] and "limit" not in ctor.__annotations__
    assert box.install(replace(spec, generation=box.identity.generation))["code"] == "ok"
    born = mod.Layer(root["config"], limit=6)
    assert born.max_rows == 6 and born.history is history and born.routes is routes
    assert ctor.__defaults__ is positional and ctor.__kwdefaults__ is keywords
    assert mod.calls == [1, 1]
    assert box.uninstall()["code"] == "ok"
    assert list(keywords) == ["routes"] and "limit" not in ctor.__annotations__
    assert ctor.__defaults__ is positional and ctor.__kwdefaults__ is keywords


@pytest.mark.parametrize("change_after_creation", [False, True])
@pytest.mark.parametrize(
    "lab",
    [
        BASE.replace(
            "class Layer:", "def setup(layer):\n    layer.ready = True\n\nclass Layer:"
        ).replace("self.config = config", "self.config = config\n        setup(self)")
    ],
    indirect=True,
)
def test_complex_constructor_uses_existing_config_with_renamed_kernel(lab, change_after_creation):
    box, _, mod, root, _ = lab
    root["config"]["rows"] = 4
    original = box.source(mod.__name__)["details"]["source"]
    new = (
        original.replace(
            "        setup(self)", "        setup(self)\n        self.max_rows = config['rows']"
        ).replace("return kernel.run(x)", "return kernel_v2.run(x, self.max_rows)")
        + "\n@jit\ndef kernel_v2(x, rows):\n    return x + rows\n"
    )
    spec = replace(
        patch(box, mod.__name__, new),
        repairs={"Layer": {"max_rows": {"from": "instance.config.rows"}}},
    )
    assert box.install(spec)["code"] == "ok"
    assert box.check("run", 3)["details"]["output"] == 7
    born = mod.Layer({"rows": 8})
    assert born.ready and born.run(3) == 11
    if change_after_creation:
        born.max_rows = 9
        assert box.uninstall()["code"] == "in_doubt" and box.isolated
        assert born.max_rows == 9
    else:
        assert box.uninstall()["code"] == "ok"
        assert all(not hasattr(obj, "max_rows") and obj.ready for obj in [*root["layers"], born])
        assert born.run(3) == 4 and not hasattr(mod, "kernel_v2")


@pytest.mark.parametrize("suffix", ["self.flag = (limit := 2)", "self.flag: (limit := 2) = True"])
@pytest.mark.parametrize(
    "lab",
    [
        BASE.replace("ROWS = 2", "ROWS = 2\nlimit = 8").replace(
            "self.config = config", "self.config = config\n        self.route = limit"
        )
    ],
    indirect=True,
)
def test_field_cannot_turn_an_original_global_into_a_local(lab, suffix):
    box, _, mod, root, _ = lab
    original = box.source(mod.__name__)["details"]["source"]
    candidate_source = original.replace("\n    def run", "        " + suffix + "\n\n    def run")
    spec = replace(
        patch(box, mod.__name__, candidate_source), repairs={"Layer": {"flag": {"value": True}}}
    )
    assert box.install(spec)["code"] == "restart_required"
    assert all(obj.route == 8 and not hasattr(obj, "flag") for obj in root["layers"])


LITERAL_BASE = """\
class Layer:
    def __init__(self, config):
        self.config = config
        self.limit = 1234567
        self.tail = None

    def run(self, x):
        return self.limit + x
"""
LITERAL_EDIT = LITERAL_BASE.replace(
    "self.limit = 1234567",
    "self.enabled = True\n        self.cache = {}\n        self.limit = 2",
)


@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
def test_insert_and_replace_match_independently_constructed_candidate(lab, pristine_fields):
    box, _, mod, root, state = lab
    first, second = root["layers"]
    constructor = mod.Layer.__init__
    original_code, original_limit = constructor.__code__, first.limit
    pristine_fields.update((obj, "limit") for obj in root["layers"])
    cold = {}
    exec(LITERAL_EDIT, cold)
    expected = cold["Layer"](root["config"])

    def spec():
        return replace(
            patch(box, mod.__name__, LITERAL_EDIT),
            repairs={"Layer": {"enabled": {"value": True}}},
        )

    state.fail = True
    assert box.install(spec())["code"] == "rolled_back"
    assert original_code is constructor.__code__
    for obj in (first, second):
        assert list(vars(obj)) == ["config", "limit", "tail"]
        assert obj.limit is original_limit
    installed = box.install(spec())
    assert installed["code"] == "ok", installed
    assert installed["details"]["instance_repairs"][mod.__name__ + ":Layer.__init__"] == {
        "instances": 2,
        "field_writes": 6,
    }
    born = mod.Layer(root["config"])

    def public_items(obj):
        return [(k, v) for k, v in vars(obj).items() if not k.startswith("__inferrsi_box_repair_")]

    for obj in (first, second, born):
        assert public_items(obj) == list(vars(expected).items())
        assert obj.config is expected.config and obj.run(3) == expected.run(3)
    assert len({id(obj.cache) for obj in (first, second, born, expected)}) == 4
    for obj in (first, second, born):
        obj.later = 7
    installed_order = [tuple(vars(obj)) for obj in (first, second, born)]
    state.fail = True
    assert box.uninstall()["code"] == "rolled_back"
    assert [tuple(vars(obj)) for obj in (first, second, born)] == installed_order
    for obj in (first, second, born):
        assert public_items(obj) == [*vars(expected).items(), ("later", 7)]
    assert box.uninstall()["code"] == "ok"
    assert mod.Layer.__init__ is constructor and constructor.__code__ is original_code
    for obj in (first, second, born):
        assert list(vars(obj)) == ["config", "limit", "tail", "later"]
        assert obj.limit is original_limit


@pytest.mark.parametrize(
    "lab",
    [
        LITERAL_BASE.replace(
            "self.limit = 1234567", "self.setup()\n        self.limit = frozenset()"
        )
        + "\n    def setup(self):\n        self.limit = 99\n"
    ],
    indirect=True,
)
def test_replacement_restores_final_parent_store_after_constructor_rerun(lab, pristine_fields):
    box, _, mod, root, _ = lab
    first, second = root["layers"]
    original = first.limit, second.limit
    pristine_fields.update((obj, "limit") for obj in (first, second))
    source = box.source(mod.__name__)["details"]["source"].replace(
        "self.limit = frozenset()", "self.limit = 2"
    )
    spec = replace(patch(box, mod.__name__, source), repairs={"Layer": {}})
    assert box.install(spec)["code"] == "ok"
    born = mod.Layer(root["config"])
    other = mod.Layer(root["config"])
    for obj in (first, born):
        obj.__init__(root["config"])
    assert all(obj.limit == 2 for obj in (first, second, born, other))

    assert box.uninstall()["code"] == "ok"
    assert first.limit is original[0] and second.limit is original[1]
    assert born.limit == other.limit == frozenset()
    assert len({id(obj.limit) for obj in (first, second, born, other)}) == 4


@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
@pytest.mark.parametrize("pristine_fields", [None])
def test_matching_default_without_a_write_history_refuses_replacement(lab):
    box, _, mod, root, _ = lab
    original_code = mod.Layer.__init__.__code__
    spec = replace(patch(box, mod.__name__, LITERAL_EDIT), repairs={"Layer": {}})
    assert box.install(spec)["code"] == "restart_required"
    assert mod.Layer.__init__.__code__ is original_code
    assert all(list(vars(obj)) == ["config", "limit", "tail"] for obj in root["layers"])


@pytest.mark.parametrize("when", ["prepare", "commit"])
@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
def test_write_then_restore_old_value_invalidates_history(lab, pristine_fields, when):
    box, endpoint, mod, root, _ = lab
    first, second = root["layers"]
    pristine_fields.update((obj, "limit") for obj in (first, second))
    spec = replace(patch(box, mod.__name__, LITERAL_EDIT), repairs={"Layer": {}})
    cmd = command(box, "install", spec.payload())
    if when == "commit":
        prepared = endpoint.preflight_mutation(cmd)
    original_code, previous = mod.Layer.__init__.__code__, second.limit
    second.limit = 7
    pristine_fields.discard((second, "limit"))
    second.limit = previous
    result = (
        box.install(spec) if when == "prepare" else decode(endpoint.apply_prepared(cmd, prepared))
    )
    assert result["code"] == "restart_required", result
    assert mod.Layer.__init__.__code__ is original_code
    for obj in first, second:
        assert obj.limit is previous and list(vars(obj)) == ["config", "limit", "tail"]


@pytest.mark.parametrize(
    ("lab", "current"),
    [
        (LITERAL_BASE.replace("1234567", "1"), True),
        (LITERAL_BASE.replace("1234567", "-0.0"), 0.0),
        (LITERAL_BASE.replace("1234567", "set()"), set()),
    ],
    indirect=["lab"],
)
def test_replacement_checks_exact_prior_state_and_rejects_mutable_defaults(
    lab, pristine_fields, current
):
    box, _, mod, root, _ = lab
    first, second = root["layers"]
    pristine_fields.update((obj, "limit") for obj in (first, second))
    previous = first.limit
    assert current == second.limit
    second.limit = current
    spec = replace(patch(box, mod.__name__, LITERAL_EDIT), repairs={"Layer": {}})
    assert box.install(spec)["code"] == "restart_required"
    assert first.limit is previous and second.limit is current
    assert all(list(vars(obj)) == ["config", "limit", "tail"] for obj in (first, second))


@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
@pytest.mark.parametrize("created", [True, False])
def test_uninstall_preserves_dirty_replacement_and_isolates(lab, pristine_fields, created):
    box, _, mod, root, _ = lab
    pristine_fields.update((obj, "limit") for obj in root["layers"])
    spec = replace(patch(box, mod.__name__, LITERAL_EDIT), repairs={"Layer": {}})
    assert box.install(spec)["code"] == "ok"
    obj = mod.Layer(root["config"]) if created else root["layers"][0]
    obj.limit = 23
    assert box.uninstall()["code"] == "in_doubt" and box.isolated
    assert obj.limit == 23


@pytest.mark.parametrize(
    "lab",
    [
        LITERAL_BASE.replace("self.tail = None", "self.tail = self.finish()")
        + "\n    def finish(self):\n        return getattr(self, 'enabled', False)\n",
        LITERAL_BASE.replace("self.tail = None", "self.tail = self.limit"),
    ],
    indirect=True,
)
def test_downstream_observation_refuses_insert_or_replace(lab, pristine_fields):
    box, _, mod, root, _ = lab
    before = box.source(mod.__name__)["details"]["source"]
    if "self.finish()" in before:
        edit = before.replace("self.tail = ", "self.enabled = True\n        self.tail = ")
    else:
        edit = before.replace("self.limit = 1234567", "self.limit = 2")
    pristine_fields.update((obj, "limit") for obj in root["layers"])
    states = [list(vars(obj).items()) for obj in root["layers"]]
    original = mod.Layer.__init__.__code__
    result = box.install(replace(patch(box, mod.__name__, edit), repairs={"Layer": {}}))
    assert result["code"] == "restart_required", result
    assert original is mod.Layer.__init__.__code__
    assert states == [list(vars(obj).items()) for obj in root["layers"]]


@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
@pytest.mark.parametrize("case", ["occupied", "mismatched_rule", "reorder", "delete"])
def test_non_tail_edits_refuse_uncertain_layout_or_migration_value(lab, case):
    box, _, mod, root, _ = lab
    original = mod.Layer.__init__.__code__
    edit = LITERAL_BASE.replace("self.tail = None", "self.enabled = True\n        self.tail = None")
    rules = {}
    if case == "occupied":
        root["layers"][1].enabled = False
    elif case == "mismatched_rule":
        rules = {"enabled": {"value": 1}}
    elif case == "reorder":
        edit = edit.replace("self.config = config", "self.tail = None", 1)
        edit = edit.replace("self.enabled = True\n        self.tail = None", "self.config = config")
    else:
        edit = edit.replace("        self.limit = 1234567\n", "")
    states = [list(vars(obj).items()) for obj in root["layers"]]
    result = box.install(replace(patch(box, mod.__name__, edit), repairs={"Layer": rules}))
    assert result["code"] == "restart_required", result
    assert original is mod.Layer.__init__.__code__
    assert states == [list(vars(obj).items()) for obj in root["layers"]]


@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
@pytest.mark.parametrize("replace_tail", [False, True])
def test_rejects_unprovable_shared_compiler_constant(lab, pristine_fields, replace_tail):
    box, _, mod, root, _ = lab
    field = "tail" if replace_tail else "new_limit"
    edit = LITERAL_BASE.replace(
        "self.tail = None",
        f"self.{field} = 1234567" + ("" if replace_tail else "\n        self.tail = None"),
    )
    cold = {}
    exec(edit, cold)
    expected = cold["Layer"](root["config"])
    assert getattr(expected, field) is expected.limit
    pristine_fields.update((obj, field) for obj in root["layers"])
    result = box.install(replace(patch(box, mod.__name__, edit), repairs={"Layer": {}}))
    assert result["code"] == "restart_required", result
    assert all(obj.tail is None and "new_limit" not in vars(obj) for obj in root["layers"])


@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
@pytest.mark.parametrize("number", [-0.125, 7654321])
def test_independent_numeric_literal_uses_installed_constructor_constant(lab, number):
    box, _, mod, root, _ = lab
    edit = LITERAL_BASE.replace(
        "self.tail = None", f"self.scale = {number!r}\n        self.tail = None"
    )
    spec = replace(patch(box, mod.__name__, edit), repairs={"Layer": {"scale": {"value": number}}})
    result = box.install(spec)
    assert result["code"] == "ok", result
    born = mod.Layer(root["config"])
    assert born.scale == number and all(obj.scale is born.scale for obj in root["layers"])
    assert box.uninstall()["code"] == "ok"
    assert all("scale" not in vars(obj) for obj in [born, *root["layers"]])


@pytest.mark.parametrize(
    "lab", [LITERAL_BASE + "\ndef defaults():\n    return (0.125, 7654321)\n"], indirect=True
)
def test_numeric_literal_shared_with_parent_nested_code_is_refused(lab):
    box, _, mod, root, _ = lab
    original = box.source(mod.__name__)["details"]["source"]
    edit = original.replace("self.tail = None", "self.scale = 0.125\n        self.tail = None")
    result = box.install(replace(patch(box, mod.__name__, edit), repairs={"Layer": {}}))
    assert result["code"] == "restart_required", result
    assert all("scale" not in vars(obj) for obj in root["layers"])


@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
@pytest.mark.parametrize("shadow", ["candidate_import", "live_global", "after_prepare"])
def test_non_tail_field_factory_requires_unchanged_builtin(lab, monkeypatch, shadow):
    box, endpoint, mod, root, _ = lab
    edit = LITERAL_BASE.replace("self.tail = None", "self.cache = set()\n        self.tail = None")
    if shadow == "candidate_import":
        edit = "from builtins import tuple as set\n" + edit
    if shadow == "live_global":
        monkeypatch.setattr(mod, "set", tuple, raising=False)
    spec = replace(patch(box, mod.__name__, edit), repairs={"Layer": {}})
    if shadow == "after_prepare":
        cmd = command(box, "install", spec.payload())
        prepared = endpoint.preflight_mutation(cmd)
        monkeypatch.setattr(mod, "set", tuple, raising=False)
        result = decode(endpoint.apply_prepared(cmd, prepared))
    else:
        result = box.install(spec)
    assert result["code"] == "restart_required", result
    assert all("cache" not in vars(obj) for obj in root["layers"])


@pytest.mark.parametrize("lab", [LITERAL_BASE], indirect=True)
def test_commit_rechecks_downstream_storage(lab, monkeypatch):
    box, endpoint, mod, root, _ = lab
    edit = LITERAL_BASE.replace("self.tail = None", "self.fast = True\n        self.tail = None")
    spec = replace(patch(box, mod.__name__, edit), repairs={"Layer": {}})
    cmd = command(box, "install", spec.payload())
    prepared = endpoint.preflight_mutation(cmd)
    monkeypatch.setattr(mod.Layer, "tail", property(lambda obj: obj.fast), raising=False)
    assert decode(endpoint.apply_prepared(cmd, prepared))["code"] == "restart_required"
    assert all("fast" not in vars(obj) for obj in root["layers"])


CERTIFIED_SUBCLASS_BASE = (
    BASE
    + "\n\nclass CertifiedDerived(Layer):\n"
    + "    def run(self, x):\n"
    + "        return super().run(x)\n"
)


@pytest.mark.parametrize("lab", [CERTIFIED_SUBCLASS_BASE], indirect=True)
def test_uncertified_derived_instance_is_rejected_before_rhs_while_certified_subclass_passes(lab):
    box, _, mod, root, _ = lab
    rhs_calls = []
    config = root["config"]
    config["rhs_calls"] = rhs_calls
    hook_name = "__inferrsi_box_repair___init___Layer__"
    source = (
        CANDIDATE.replace(
            "self.config = config\n",
            "self.config = config\n        self.extra = compute_extra(config)\n",
        )
        + "\n\nclass CertifiedDerived(Layer):\n"
        + "    def run(self, x):\n"
        + "        return super().run(x)\n"
        + '\ndef compute_extra(cfg):\n    cfg["rhs_calls"].append(cfg)\n    return 9\n'
    )
    spec = candidate(box, mod, source=source)
    spec = replace(spec, repairs={"Layer": {**spec.repairs["Layer"], "extra": {"value": 9}}})
    assert box.install(spec)["code"] == "ok"
    assert rhs_calls == []

    class PlainDerived(mod.Layer):
        pass

    with pytest.raises(BoxError) as plain_exc:
        PlainDerived(config)
    assert plain_exc.value.code == "restart_required"
    assert rhs_calls == []

    captured = []

    class CustomDerived(mod.Layer):
        def __init__(self, cfg):
            object.__setattr__(self, "writes", [])
            object.__setattr__(self, "registry", {})
            captured.append(self)
            super().__init__(cfg)

        def __setattr__(self, attr, value):
            self.writes.append(attr)
            self.registry[attr] = value
            object.__setattr__(self, attr, value)

    with pytest.raises(BoxError) as custom_exc:
        CustomDerived(config)
    assert custom_exc.value.code == "restart_required"
    assert rhs_calls == []
    derived = captured[0]
    assert derived.writes == ["config"]
    assert derived.registry == {"config": config}
    assert hook_name not in vars(derived)
    assert all(
        field not in vars(derived)
        for field in ("extra", "enabled", "group", "max_decode_tokens", "scratch", "shards")
    )

    fresh = mod.Layer(config, max_decode_tokens=8)
    certified = mod.CertifiedDerived(config, max_decode_tokens=8)
    assert rhs_calls == [config, config]
    assert fresh.extra == 9 and fresh.run(5) == 13
    assert certified.extra == 9 and certified.run(5) == 13
    assert box.uninstall()["code"] == "ok" and not box.isolated
    assert vars(fresh) == {"config": config}
    assert vars(certified) == {"config": config}


@pytest.mark.parametrize("lab", [CERTIFIED_SUBCLASS_BASE], indirect=True)
@pytest.mark.parametrize(
    "case",
    [
        "fresh_guarded",
        "existing_sibling",
        "existing_detached_guarded",
        "existing_other_certified",
    ],
)
def test_repaired_instance_reassigned_class_isolates_without_touching_hooks_or_dict(
    lab, monkeypatch, case,
):
    from inferrsi.box.kernel import repair as repair_kernel

    box, _, mod, root, _ = lab
    config = root["config"]
    source = (
        CANDIDATE
        + "\n\nclass CertifiedDerived(Layer):\n"
        + "    def run(self, x):\n"
        + "        return super().run(x)\n"
    )
    assert box.install(candidate(box, mod, source=source))["code"] == "ok"

    attr_hooks = []

    class GuardedDerived(mod.Layer):
        def __getattribute__(self, name):
            attr_hooks.append(("get", name))
            return object.__getattribute__(self, name)

        def __setattr__(self, name, value):
            attr_hooks.append(("set", name))
            object.__setattr__(self, name, value)

        def __delattr__(self, name):
            attr_hooks.append(("del", name))
            object.__delattr__(self, name)

    class SiblingWithCustomSetattr:
        def __getattribute__(self, name):
            attr_hooks.append(("get", name))
            return object.__getattribute__(self, name)

        def __setattr__(self, name, value):
            attr_hooks.append(("set", name))
            object.__setattr__(self, name, value)

        def __delattr__(self, name):
            attr_hooks.append(("del", name))
            object.__delattr__(self, name)

    if case == "fresh_guarded":
        target = mod.Layer(config)
        new_cls = GuardedDerived
    elif case == "existing_sibling":
        target = root["layers"][0]
        new_cls = SiblingWithCustomSetattr
    elif case == "existing_detached_guarded":
        target = root["layers"].pop(0)
        new_cls = GuardedDerived
    else:
        target = root["layers"][0]
        new_cls = mod.CertifiedDerived

    before_dict = dict(vars(target))
    target.__class__ = new_cls

    dict_reads = []
    real_instance_dict = repair_kernel._instance_dict

    def traced_instance_dict(obj):
        dict_reads.append(obj)
        return real_instance_dict(obj)

    monkeypatch.setattr(repair_kernel, "_instance_dict", traced_instance_dict)

    result = box.uninstall()
    assert result["code"] == "in_doubt" and box.isolated
    assert attr_hooks == []
    assert all(obj is not target for obj in dict_reads)
    assert object.__getattribute__(target, "__dict__") == before_dict
