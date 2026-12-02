"""Compare private L1-B slices with complete small Qwen2 prefill on CPU."""

import pytest

from inferrsi.harness.evaluator._device_probes import missing_probe_assets
from inferrsi.harness.evaluator._qwen2_replay import LayerReplayGap, entry_paths, layer_cases
from tests.fixtures.optional_modules import optional_module


def test_layer_only_route_requires_no_operator_shape_corpus():
    manifest = {"assets": {"adapter": "adapter.json", "layer_slice_2l": "layers.safetensors"}}
    assert missing_probe_assets(manifest, {"required_probes": ["L1_B"]}) == []
    assert missing_probe_assets(manifest, {"required_probes": ["L1_A", "L1_B"]}) == [
        "op_shape_corpus"]


@pytest.fixture
def capture():
    torch = optional_module("torch")
    qwen2 = optional_module("transformers.models.qwen2.modeling_qwen2")
    from transformers import Qwen2Config

    config = Qwen2Config(hidden_size=16, intermediate_size=32, num_attention_heads=4,
                         num_key_value_heads=2, num_hidden_layers=4, vocab_size=24,
                         use_sliding_window=True, sliding_window=2,
                         layer_types=["full_attention", "sliding_attention"] * 2)
    config._attn_implementation = "eager"
    model = qwen2.Qwen2Model(config).eval()
    positions = torch.tensor([[0, 1, 2, 3], [8, 9, 10, 11]], dtype=torch.int64)
    tensors, outputs = {}, {}

    def record(index):
        def capture_layer(layer, args, output):
            tensors[f"layers.{index}.input"] = args[0].clone()
            tensors[f"layers.{index}.position_ids"] = positions.clone()
            outputs[index] = output.clone()
        return capture_layer

    for index, layer in enumerate(model.layers):
        tensors.update({f"layers.{index}.{key}": value
                        for key, value in layer.state_dict().items()})
        layer.register_forward_hook(record(index))
    with torch.inference_mode():
        model(torch.tensor([[1, 4, 2, 7], [3, 6, 8, 5]]), position_ids=positions, use_cache=False)
    adapter = {"config": config.to_dict(), "layers": [0, 2],
               "entries": {"L1_B": "models/single.py", "L1_B_fused": "models/fused.py"}}
    return torch, qwen2, tensors, outputs, adapter


@pytest.mark.parametrize("fused", [False, True])
def test_slice_matches_model_with_independent_weights_and_positions(capture, tmp_path, monkeypatch,
                                                                    fused):
    safetensors = optional_module("safetensors.torch")
    torch, qwen2, tensors, outputs, adapter = capture
    adapter["cross_layer_fusion"] = fused
    paths = entry_paths(adapter, ["L1_B"])
    assert paths["L1_B"] == ("models/fused.py" if fused else "models/single.py")
    archive_path = tmp_path / "layers.safetensors"
    safetensors.save_file(tensors, archive_path)
    forward = qwen2.Qwen2DecoderLayer.forward
    invoked = []

    def tracked(layer, x, **kwargs):
        assert kwargs["use_cache"] is False and kwargs.get("past_key_values") is None
        torch.testing.assert_close(kwargs["position_ids"], tensors["layers.0.position_ids"])
        invoked.append((layer.self_attn.layer_idx, id(layer)))
        return forward(layer, x, **kwargs)

    monkeypatch.setattr(qwen2.Qwen2DecoderLayer, "forward", tracked)
    with torch.inference_mode(), safetensors.safe_open(archive_path, framework="pt") as archive:
        cases = list(layer_cases(torch, qwen2, archive, adapter, "cpu"))
        assert len(cases) == 2
        for start, (row, x, ops, reference) in zip((0, 2), cases):
            indices = [start, start + 1] if fused else [start]
            assert row["layers"] == indices
            invoked.clear()
            for op in (*ops, reference):
                torch.testing.assert_close(op(x), outputs[indices[-1]])
            assert [index for index, _ in invoked] == indices * 3
            assert len({instance for _, instance in invoked}) == len(indices) * 3


def test_adjacent_replay_refuses_incomplete_weights_or_entry(capture, tmp_path):
    safetensors = optional_module("safetensors.torch")
    torch, qwen2, tensors, _, adapter = capture
    adapter["cross_layer_fusion"] = True
    del tensors["layers.1.mlp.down_proj.weight"]
    archive_path = tmp_path / "incomplete.safetensors"
    safetensors.save_file(tensors, archive_path)
    with safetensors.safe_open(archive_path, framework="pt") as archive:
        with pytest.raises(LayerReplayGap, match="missing_decoder_layer_weights"):
            next(layer_cases(torch, qwen2, archive, adapter, "cpu"))
    del adapter["entries"]["L1_B_fused"]
    with pytest.raises(LayerReplayGap, match="missing_adjacent_layer_entry"):
        entry_paths(adapter, ["L1_B"])
    assert entry_paths(adapter, ["L1_A"]) == adapter["entries"]
