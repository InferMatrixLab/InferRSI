"""Device qualification and scoring with a synthetic upstream reducer."""

import sys
from types import SimpleNamespace

import pytest

from inferrsi.benchmark.artifacts import write_json
from inferrsi.benchmark.validators import vbench, vbench_context, vbench_device, vbench_worker
from tests.benchmark.test_vbench_device import fake_torch
from tests.benchmark.test_vbench_fixed_target import make_plan


@pytest.mark.parametrize("selected,bridge_drift", [
    pytest.param("cpu", False, id="real-torch-cpu"),
    pytest.param("npu:1", False, id="simulated-npu"),
    pytest.param("npu:1", True, id="simulated-npu-bridge-changes-during-score"),
])
def test_worker_pins_device_through_scoring(tmp_path, monkeypatch, selected, bridge_drift):
    if selected == "cpu":
        torch = pytest.importorskip("torch")
    else:
        fake_torch(monkeypatch)
        torch = sys.modules["torch"]

    protocol, run = tmp_path / "protocol", tmp_path / "run"
    cache = str((tmp_path / "cache").resolve())
    plan = make_plan(metadata=[{"prompt_en": "A bird", "dimension": ["subject_consistency"]}],
                     prompt_count=1, allow_missing_dimensions=True, generation={"device": selected})
    plan.update(device=selected, scoring_device_policy=vbench_device.POLICY,
                scorer_cache={"path": cache}, scorer_runtime_roots=[])
    write_json(run / "identity.json", {"phase": "final"})
    write_json(run / "metadata.json", plan["metadata"])

    def compute(metadata, device, bindings):
        assert vbench.read(metadata) == plan["metadata"]
        assert bindings == {"model": "fixture"}
        tensor = torch.ones(1, device=device)
        assert str(tensor.device) == selected
        if bridge_drift:
            sys.modules["torch_npu"].__version__ = "changed"
        return [(tensor + 1).item() / 2, []]

    upstream = SimpleNamespace(
        utils=SimpleNamespace(__file__=protocol / "scorer/vbench/utils.py", CACHE_DIR=cache),
        subject_consistency=SimpleNamespace(compute_subject_consistency=compute),
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "vbench", upstream)
    distributed = SimpleNamespace(get_world_size=lambda: 1)
    monkeypatch.setitem(sys.modules, "vbench.distributed", distributed)
    bindings = {"subject_consistency": {"model": "fixture"}}
    monkeypatch.setattr(vbench_context, "fixed_bindings", lambda *_: (bindings, {}))
    monkeypatch.setattr(vbench_context, "runtime_identity", lambda *a, **kw: {})
    clip = SimpleNamespace(luma=SimpleNamespace(shape=(8, 8, 8)), fps="8/1", display_rotation=None)
    monkeypatch.setattr(vbench_worker, "load_clip", lambda *_: clip)

    plan["scoring_context"] = vbench_worker.setup(protocol, plan)[2]
    write_json(protocol / "quality.json", plan)
    if bridge_drift:
        with pytest.raises(ValueError, match="frozen context"):
            vbench_worker.score(protocol, run)
        return
    scored = vbench_worker.score(protocol, run)
    assert scored["scoring_context"] == plan["scoring_context"]
    assert scored["scoring_context"]["runtime"]["scoring_device"]["device"] == selected
    assert scored["dimensions"]["subject_consistency"][0] == 1
