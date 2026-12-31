"""Audited scene projection stays on the scoring device, with no CPU transfer."""

from types import SimpleNamespace

import pytest

from inferrsi.benchmark.validators import vbench_device
from tests.fixtures.vbench_swin_patch import PatchEmbed


@pytest.mark.parametrize("selected", ["cuda:0", "cuda:1", "npu:0"])
@pytest.mark.parametrize("normalize", [False, True])
def test_audited_scene_projection_keeps_device_and_operation_order(selected, normalize):
    calls = []
    class Tensor:
        shape = (1, 3, 4, 4)
        device = selected
        dtype = "fixture-float32"

        def to(self, device):
            pytest.fail("scene projection attempted a device transfer")

        def flatten(self, axis):
            calls.append(("flatten", axis))
            return self

        def transpose(self, first, second):
            calls.append(("transpose", first, second))
            return self

    def project(value):
        calls.append(("project", value.device, value.dtype))
        return value

    def norm(value):
        calls.append(("normalize", value.device))
        return value

    cls = type("ScorerPatchEmbed", (), {"forward": PatchEmbed.forward})
    assert vbench_device.adapt_scene(cls) == vbench_device.SCENE_ADAPTER
    assert vbench_device.adapt_scene(cls) == vbench_device.SCENE_ADAPTER
    model = SimpleNamespace(img_size=(4, 4), proj=project, norm=norm if normalize else None)
    value = Tensor()
    assert cls.forward(model, value) is value
    assert calls == [("project", selected, "fixture-float32"), ("flatten", 2),
                     ("transpose", 1, 2)] + ([("normalize", selected)] if normalize else [])
    model.img_size = (8, 4)
    with pytest.raises(AssertionError, match="doesn't match model"):
        cls.forward(model, value)


def test_unknown_scene_implementation_is_not_patched():
    class Unknown:
        def forward(self, x):
            return x
    original = Unknown.forward
    with pytest.raises(ValueError, match="audit its source"):
        vbench_device.adapt_scene(Unknown)
    assert Unknown.forward is original
