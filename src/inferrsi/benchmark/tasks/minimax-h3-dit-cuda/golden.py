# SPDX-License-Identifier: Apache-2.0
"""Untimed, single-document FP32 probe for one MiniMax-H3 FL2VA block.

All TP ranks call reference on the same short input. Only the loaded parameters
are shared with the tested implementation. The probe never invokes its layers,
attention backend, collective reductions or candidate code.
"""

import math


def _full(weight, *, columns=False, parts=1):
    """Undo the native linear layer's TP layout, including fused QKV and gate/up."""
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        return weight.float()
    shards = [torch.empty_like(weight) for _ in range(dist.get_world_size())]
    dist.all_gather(shards, weight.contiguous())
    if parts > 1:
        # Each rank stores [Q_i, K_i, V_i] or [gate_i, up_i]. Collect by part first.
        groups = zip(*(shard.chunk(parts, dim=0) for shard in shards))
        shards = [piece for group in groups for piece in group]
    return torch.cat(shards, dim=1 if columns else 0).float()


def _rms(x, norm):
    return x * (x.square().mean(-1, keepdim=True) + norm.eps).rsqrt() * norm.weight.float()


def _rotate(x, freqs):
    import torch

    width = freqs.shape[-1]
    left, right = x[..., :width].chunk(2, -1)
    angle = freqs.float().unsqueeze(1)
    rot = x[..., :width] * angle.cos() + torch.cat((-right, left), -1) * angle.sin()
    return torch.cat((rot, x[..., width:]), -1)


def _dense(data, layer):
    import torch.nn.functional as F

    x, temb, tags, freqs, cu = data
    if cu.tolist() != [0, len(x)] or not len(x):
        raise ValueError("Expected one nonempty, unpadded document")
    x = x.float()
    proj = layer.adaln_proj.linear
    params = F.linear(F.silu(temb.float()), _full(proj.weight), _full(proj.bias))
    by_modality = params.reshape(-1, 6, x.shape[-1]).index_select(0, tags.long())
    shift1, scale1, gate1, shift2, scale2, gate2 = by_modality.unbind(1)

    h = _rms(x, layer.norm1) * (1 + scale1) + shift1
    attn = layer.attn
    qkv = F.linear(h, _full(attn.qkv_proj.weight, parts=3))
    q, k, v = qkv.reshape(len(x), 3, -1, attn.head_dim).unbind(1)
    q = _rotate(_rms(q, attn.q_norm), freqs).transpose(0, 1)
    k = _rotate(_rms(k, attn.k_norm), freqs).transpose(0, 1)
    logits = (q @ k.transpose(1, 2)) / math.sqrt(attn.head_dim)
    attended = (logits.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1).flatten(1)
    x = x + gate1 * F.linear(attended, _full(attn.out_proj.weight, columns=True))

    h = _rms(x, layer.norm2) * (1 + scale2) + shift2
    gate, up = F.linear(h, _full(layer.mlp.fc1.weight, parts=2)).chunk(2, -1)
    return x + gate2 * F.linear(F.silu(gate) * up, _full(layer.mlp.fc2.weight, columns=True))


def reference(data, layer):
    """Return a dense FP32 output. Restore the caller's precision before timing."""
    import torch

    previous = torch.get_float32_matmul_precision()
    try:
        if previous != "highest":
            torch.set_float32_matmul_precision("highest")
        with torch.inference_mode(), torch.autocast(device_type=data[0].device.type, enabled=False):
            return _dense(data, layer)
    finally:
        if previous != "highest":
            torch.set_float32_matmul_precision(previous)


def errors(gold, actual):
    """Per-rank error distribution. Non-finite outputs cannot produce JSON NaNs."""
    import torch

    if gold.shape != actual.shape or gold.device != actual.device:
        raise ValueError("Expected matching probe output shape and device")
    ref, out = gold.detach().flatten().double(), actual.detach().flatten().double()
    norm = ref.norm()
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError("Invalid FP32 reference norm")
    keys = ("rel_l2", "cosine", "abs_p50", "abs_p95", "abs_p99", "abs_max")
    if not torch.isfinite(out).all():
        return {"finite": False, **dict.fromkeys(keys)}
    delta = (out - ref).abs()
    quantiles = torch.quantile(delta, delta.new_tensor([0.5, 0.95, 0.99]))
    cosine = torch.nn.functional.cosine_similarity(ref, out, dim=0)
    values = torch.stack((delta.norm() / norm, cosine, *quantiles.unbind(), delta.max()))
    return {"finite": True, **dict(zip(keys, values.tolist()))}
