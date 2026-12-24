"""CPU contracts for the return value of a delegated initializer."""

from dataclasses import replace

import pytest

from tests.box.conformance import test_instance_repair
from tests.box.conformance.test_structural_transactions import patch
from tests.box.conformance.test_thin_constructor import SOURCE

lab = test_instance_repair.lab
pristine_fields = test_instance_repair.pristine_fields

VALUE_RETURN = SOURCE.replace(
    "        self.config = config",
    "        if not config['enabled']:\n            return 1\n        self.config = config",
)

NONE_RETURNS = SOURCE.replace(
    "        self.config = config",
    """\
        def helper():
            return 1

        self.config = config
        if config['enabled']:
            return None
        return""",
)

DIAMOND = (
    SOURCE
    + """

class Alternate(Parent):
    def origin(self): return __class__

    def __init__(self, config):
        if not config['enabled']:
            return 1
        self.config = config

class Diamond(Layer, Alternate):
    def origin(self): return __class__
"""
)

GENERATOR = (
    SOURCE
    + """

class GeneratorParent:
    def origin(self): return __class__

    def __init__(self, config):
        yield config

class GeneratorLayer(GeneratorParent):
    def origin(self): return __class__
"""
)


def _patch(box, module, *, owner="Layer", parent="Parent"):
    name = module.__name__
    source = box.source(name)["details"]["source"]
    declaration = f"class {owner}({parent}):"
    candidate = source.replace(
        declaration,
        f"{declaration}\n"
        "    def __init__(self, config):\n"
        "        super().__init__(config)\n"
        "        self.fast = True\n",
        1,
    )
    return replace(patch(box, name, candidate), repairs={owner: {}})


@pytest.mark.parametrize(
    ("lab", "class_name"),
    [(VALUE_RETURN, "Layer"), (DIAMOND, "Diamond")],
    indirect=["lab"],
    ids=["parent-return", "alternate-mro"],
)
def test_thin_constructor_preserves_rejection_before_writes(lab, class_name):
    box, _, module, root, _ = lab
    constructor = vars(module)[class_name]
    original_init = constructor.__init__
    if constructor is not module.Layer:
        root["layers"].append(constructor(root["config"]))
    before = [vars(obj).copy() for obj in root["layers"]]
    invalid = {"enabled": False}
    with pytest.raises(TypeError, match="should return None"):
        constructor(invalid)

    receipt = box.install(_patch(box, module))
    assert receipt["code"] == "restart_required", receipt
    assert "__init__" not in vars(module.Layer)
    assert constructor.__init__ is original_init
    assert [vars(obj) for obj in root["layers"]] == before
    with pytest.raises(TypeError, match="should return None"):
        constructor(invalid)
    assert constructor(root["config"]).config is root["config"]


@pytest.mark.parametrize("lab", [GENERATOR], indirect=True)
def test_thin_constructor_rejects_generator_initializer(lab):
    box, _, module, root, _ = lab
    with pytest.raises(TypeError, match="should return None"):
        module.GeneratorLayer(root["config"])
    receipt = box.install(_patch(box, module, owner="GeneratorLayer", parent="GeneratorParent"))
    assert receipt["code"] == "restart_required", receipt
    assert "__init__" not in vars(module.GeneratorLayer)


@pytest.mark.parametrize("lab", [NONE_RETURNS], indirect=True)
def test_thin_constructor_accepts_none_returns_and_nested_helper(lab):
    box, _, module, root, _ = lab
    receipt = box.install(_patch(box, module))
    assert receipt["code"] == "ok", receipt
    born = [module.Layer(root["config"]), module.Layer({"enabled": False})]
    instances = [*root["layers"], *born]
    assert all(obj.fast is True for obj in instances)
    assert box.uninstall()["code"] == "ok"
    assert all("fast" not in vars(obj) for obj in instances)
