"""Tiny CPU checks for the dense H3 probe, independent of vLLM and GPU hardware."""

import json
import sys
from types import SimpleNamespace

import pytest

from tests.benchmark.engineering_task_support import load_task_module


def test_probe_import_does_not_require_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert callable(load_task_module("minimax-h3-dit-cuda", "golden").reference)


@pytest.fixture
def probe():
    torch = pytest.importorskip("torch")
    return torch, load_task_module("minimax-h3-dit-cuda", "golden")


def _fixture(torch):
    gen = torch.Generator().manual_seed(29)

    def values(*shape):
        return torch.randn(*shape, generator=gen).bfloat16() * 0.25

    def norm():
        return SimpleNamespace(weight=values(4) + 1, eps=1e-5)

    x = values(5, 4)
    tags = torch.tensor([1, 2, 2, 0, 0])
    freqs = torch.arange(5).float()[:, None].repeat(1, 2) / 3
    data = x, values(1, 3).float(), tags, freqs, torch.tensor([0, 5], dtype=torch.int32)
    layer = SimpleNamespace(
        norm1=norm(),
        norm2=norm(),
        adaln_proj=SimpleNamespace(linear=SimpleNamespace(weight=values(72, 3), bias=values(72))),
        attn=SimpleNamespace(
            head_dim=4,
            qkv_proj=SimpleNamespace(weight=values(24, 4)),
            q_norm=norm(),
            k_norm=norm(),
            out_proj=SimpleNamespace(weight=values(4, 8)),
        ),
        mlp=SimpleNamespace(
            fc1=SimpleNamespace(weight=values(12, 4)),
            fc2=SimpleNamespace(weight=values(4, 6)),
        ),
    )
    return data, layer


def _expected(torch, data, layer):
    """Compute in FP64 with complex rotations and PyTorch SDPA as a cross-check."""
    f = torch.nn.functional
    x, temb, tags, freqs, _ = data
    x = x.double()

    def norm(v, module):
        return f.rms_norm(v, (4,), module.weight.double(), module.eps)

    def rotate(v):
        angle = freqs[:, :1].double()
        rot = torch.polar(torch.ones_like(angle), angle)
        xy = torch.complex(v[..., 0], v[..., 1]) * rot
        return torch.cat((torch.view_as_real(xy), v[..., 2:]), -1)

    linear = layer.adaln_proj.linear
    params = f.silu(temb.double()) @ linear.weight.double().T + linear.bias.double()
    shift, scale, gate, shift2, scale2, gate2 = params.view(3, 24)[tags].chunk(6, dim=-1)
    h = norm(x, layer.norm1) * (1 + scale) + shift
    a = layer.attn
    q, k, v = (h @ a.qkv_proj.weight.double().T).chunk(3, dim=-1)
    q = rotate(norm(q.reshape(5, 2, 4), a.q_norm))
    k = rotate(norm(k.reshape(5, 2, 4), a.k_norm))
    attended = f.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.reshape(5, 2, 4).transpose(0, 1)
    )
    x = x + gate * (attended.transpose(0, 1).reshape(5, 8) @ a.out_proj.weight.double().T)
    h = norm(x, layer.norm2) * (1 + scale2) + shift2
    act, up = (h @ layer.mlp.fc1.weight.double().T).chunk(2, dim=-1)
    return x + gate2 * ((f.silu(act) * up) @ layer.mlp.fc2.weight.double().T)


@pytest.mark.parametrize("rank", [None, 0, 1])
def test_dense_reference_matches_fp64_and_packed_shards(probe, rank, monkeypatch):
    torch, golden = probe
    data, layer = _fixture(torch)
    expected = _expected(torch, data, layer)
    if rank is not None:
        shards = {}

        def split(module, name="weight", parts=1, axis=0):
            groups = getattr(module, name).chunk(parts)
            pieces = [
                torch.cat([g.chunk(2, dim=axis)[i] for g in groups], dim=axis).contiguous()
                for i in range(2)
            ]
            setattr(module, name, pieces[rank])
            shards[id(pieces[rank])] = pieces

        split(layer.adaln_proj.linear)
        split(layer.adaln_proj.linear, "bias")
        split(layer.attn.qkv_proj, parts=3)
        split(layer.attn.out_proj, axis=1)
        split(layer.mlp.fc1, parts=2)
        split(layer.mlp.fc2, axis=1)

        def gather(outputs, local):
            for tensor, value in zip(outputs, shards.pop(id(local))):
                tensor.copy_(value)

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
        monkeypatch.setattr(torch.distributed, "all_gather", gather)

    actual = golden.reference(data, layer)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected.float(), atol=2e-6, rtol=2e-6)
    if rank is not None:
        assert not shards


def test_probe_rejects_packed_documents_and_restores_precision(probe):
    torch, golden = probe
    data, layer = _fixture(torch)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises(ValueError, match="document"):
            golden.reference((*data[:-1], torch.tensor([0, 2, 5])), layer)
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)


def test_error_distribution_and_nonfinite_protection(probe):
    torch, golden = probe
    expected = torch.ones(101)
    observed = expected + torch.arange(101)
    stats = golden.errors(expected, observed)
    assert stats["finite"] is True
    assert stats["rel_l2"] == pytest.approx(3350**0.5)
    assert 0.8 < stats["cosine"] < 0.9
    assert [stats[f"abs_{key}"] for key in ("p50", "p95", "p99", "max")] == [50, 95, 99, 100]
    observed[7] = float("nan")
    invalid = golden.errors(expected, observed)
    assert invalid["finite"] is False and invalid["rel_l2"] is None
    json.dumps(invalid, allow_nan=False)
    with pytest.raises(ValueError, match="shape"):
        golden.errors(expected, observed[:, None])
    with pytest.raises(ValueError, match="norm"):
        golden.errors(torch.zeros_like(expected), expected)
