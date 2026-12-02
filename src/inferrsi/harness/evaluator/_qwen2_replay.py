"""Build Qwen2 RMSNorm and decoder-layer controls from a frozen probe bundle."""

import math

from ._l1_gate import sample_op_shapes
from ._tensor_entry import CoverageGap


class LayerReplayGap(ValueError):
    """The bundle cannot reproduce the requested decoder slice."""


def entry_paths(adapter, workloads):
    paths = adapter.get("entries")
    if not isinstance(paths, dict):
        raise LayerReplayGap("missing_probe_entry")
    if "L1_B" not in workloads:
        return paths
    fusion = adapter.get("cross_layer_fusion", False)
    if type(fusion) is not bool:
        raise LayerReplayGap("invalid_layer_entry_configuration")
    if not fusion:
        return paths
    fused = paths.get("L1_B_fused")
    if not isinstance(fused, str) or not fused:
        raise LayerReplayGap("missing_adjacent_layer_entry")
    return {**paths, "L1_B": fused}


def _replay(torch, qwen2, archive, keys, config, indices, original, positions, dtype):
    device = original.device
    rotary = qwen2.Qwen2RotaryEmbedding(config).to(device)
    embeddings = rotary(original.to(dtype=dtype), positions)
    seq = original.shape[1]
    offsets = torch.arange(seq, device=device)
    distance = offsets[:, None] - offsets[None, :]
    layers = []
    for index in indices:
        layer = qwen2.Qwen2DecoderLayer(config, layer_idx=index).eval()
        prefix = f"layers.{index}."
        parameters = {}
        for key in layer.state_dict():
            if prefix + key not in keys:
                raise LayerReplayGap("missing_decoder_layer_weights")
            weight = archive.get_tensor(prefix + key)
            if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise LayerReplayGap("unsupported_decoder_weight_dtype")
            parameters[key] = weight
        layer.load_state_dict(parameters, strict=True)
        layer.to(device=device, dtype=dtype).requires_grad_(False)
        blocked = distance < 0
        attention = config.layer_types[index]
        if attention == "sliding_attention" and config.sliding_window:
            blocked = blocked | (distance >= config.sliding_window)
        elif attention != "full_attention":
            raise LayerReplayGap("unsupported_decoder_attention")
        mask = torch.zeros((seq, seq), dtype=dtype, device=device)
        mask.masked_fill_(blocked, torch.finfo(dtype).min)
        layers.append((layer, mask[None, None]))

    def run(tensor):
        hidden = tensor.to(dtype=dtype)
        for layer, mask in layers:
            hidden = layer(hidden, attention_mask=mask, position_ids=positions,
                           position_embeddings=embeddings, use_cache=False)
        return hidden

    return run


def layer_cases(torch, qwen2, archive, adapter, device):
    """Build independent baseline, candidate and FP32 reference instances for each slice."""
    from transformers import Qwen2Config

    raw = adapter.get("config")
    if (not isinstance(raw, dict) or raw.get("model_type") != "qwen2"
            or raw.get("quantization_config")):
        raise LayerReplayGap("unsupported_decoder_config")
    try:
        config = Qwen2Config.from_dict(raw)
    except (ValueError, TypeError, KeyError) as error:
        raise LayerReplayGap("invalid_decoder_config") from error
    config._attn_implementation = "eager"
    config.use_cache = False
    starts = adapter.get("layers")
    if (starts != [0, config.num_hidden_layers // 2] or starts[1] == 0
            or any(type(index) is not int for index in starts)):
        raise LayerReplayGap("invalid_decoder_layer_indices")
    entry_paths(adapter, ("L1_B",))
    fusion = adapter.get("cross_layer_fusion", False)
    keys = set(archive.keys())
    for start in starts:
        indices = [start, start + 1] if fusion else [start]
        if indices[-1] >= config.num_hidden_layers:
            raise LayerReplayGap("adjacent_layer_out_of_range")
        prefix = f"layers.{start}."
        if prefix + "input" not in keys:
            raise LayerReplayGap("missing_decoder_activation")
        original = archive.get_tensor(prefix + "input").to(device)
        if (original.ndim != 3 or original.shape[-1] != config.hidden_size
                or min(original.shape) < 1
                or original.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise LayerReplayGap("invalid_decoder_activation")
        batch, seq, _ = original.shape
        if prefix + "position_ids" in keys:
            positions = archive.get_tensor(prefix + "position_ids")
            if (positions.dtype != torch.int64 or tuple(positions.shape) != (batch, seq)
                    or positions.min().item() < 0 or not bool((positions.diff(dim=1) == 1).all())):
                raise LayerReplayGap("invalid_decoder_positions")
            positions = positions.to(device)
        else:
            positions = torch.arange(seq, device=device).expand(batch, seq)
        if prefix + "attention_mask" in keys:
            mask = archive.get_tensor(prefix + "attention_mask")
            if tuple(mask.shape) != (batch, seq) or not bool((mask == 1).all()):
                raise LayerReplayGap("unsupported_padded_or_packed_decoder_input")
        ops = [_replay(torch, qwen2, archive, keys, config, indices, original, positions, dtype)
               for dtype in (original.dtype, original.dtype, torch.float32)]
        yield ({"layer": start, "layers": indices, "shape": list(original.shape),
                "dtype": str(original.dtype).removeprefix("torch.")}, original, ops[:2], ops[2])


def neighbors(a, b):
    if (
        a["dtype"] != b["dtype"]
        or a["shape"][::2] != b["shape"][::2]
        or abs(a["shape"][1] - b["shape"][1]) != 1
    ):
        return False
    # The batch stride of a contiguous BxSxH input grows with S. Equal explicit strides
    # also cover domains with fixed padding. Other layout transitions need their own control.
    return a["stride"] == b["stride"] or all(
        r["stride"] == [r["shape"][1] * r["shape"][2], r["shape"][2], 1] for r in (a, b)
    )


def select_shapes(corpus, clues, width, limits, spike, *, sweep=True):
    if not isinstance(corpus, dict) or corpus.get("schema_version") != 1:
        raise CoverageGap("invalid_corpus_version")
    pools = {group: corpus.get(group) for group in ("real", "non_aligned", "holdout")}
    if any(not isinstance(rows, list) for rows in pools.values()):
        raise CoverageGap("invalid_shape_corpus")
    by_shape = {}
    for rows in pools.values():
        for row in rows:
            if not isinstance(row, dict):
                raise CoverageGap("unsupported_shape_domain")
            shape, stride = row.get("shape"), row.get("stride")
            if (
                not isinstance(shape, list) or len(shape) != 3
                or any(type(n) is not int or n < 1 for n in shape)
                or shape[-1] != width
                or row.get("tp_local_width") != width
                or not isinstance(stride, list) or len(stride) != 3
                or any(type(n) is not int or n < 1 for n in stride)
                or row.get("dtype") not in ("float16", "bfloat16", "float32")
                or row.get("quantization") != "none"
                or type(row.get("baseline_time_share")) not in (int, float)
                or not 0 < row["baseline_time_share"] <= 1
            ):
                raise CoverageGap("unsupported_shape_domain")
            calibrated = row.get("calibrated_alignment_neighbors", [])
            if not isinstance(calibrated, list) or any(
                type(n) is not int or n < 1 or abs(shape[1] - n) != 1 for n in calibrated
            ):
                raise CoverageGap("invalid_calibrated_alignment_neighbors")
            # Overlapping strides do not represent independent input elements.
            span = 1
            for step, extent in sorted(zip(stride, shape)):
                if extent > 1 and step < span:
                    raise CoverageGap("overlapping_input_stride")
                span += step * (extent - 1)
            key = (tuple(shape), tuple(stride), row["dtype"])
            if key in by_shape:
                raise CoverageGap("duplicate_shape_corpus_row")
            by_shape[key] = row
    if not sweep:
        if not pools["real"]:
            raise CoverageGap("no_representative_operator_input")
        return {"shapes": pools["real"][:1], "counts": {"real": 1}}
    domain = [*pools["holdout"], *pools["real"], *pools["non_aligned"]]
    pairs, paired = [], []
    for value in dict.fromkeys(clues):
        for center in domain:
            if center["shape"][1] != value:
                continue
            neighbor = next(
                (r for r in (*paired, *domain)
                 if neighbors(r, center) and r["shape"][1] not in clues),
                None,
            )
            if neighbor is not None:
                pairs.append((center, neighbor))
                for row in (center, neighbor):
                    if row not in paired:
                        paired.append(row)
                break
        else:
            raise CoverageGap("lookup_neighbors_outside_sampled_domain")
    pools = {group: [row for row in rows if row not in paired] for group, rows in pools.items()}
    try:
        sample = sample_op_shapes(
            pools, target_count=limits["shape_target_count"], complexity_spike=spike,
            l0_clues=paired,
        )
    except ValueError as error:
        raise CoverageGap("insufficient_shape_corpus") from error
    if any(row not in sample["shapes"] for pair in pairs for row in pair):
        raise CoverageGap("lookup_neighbors_outside_sampled_domain")
    return sample


def op_cases(torch, qwen2, archive, adapter, corpus, plan, limits, device, details):
    config = adapter.get("config")
    if (not isinstance(config, dict) or config.get("model_type") != "qwen2"
            or config.get("quantization_config")):
        raise CoverageGap("unsupported_rms_config")
    width, eps = config.get("hidden_size"), config.get("rms_norm_eps")
    if (type(width) is not int or width < 1 or type(eps) not in (float, int)
            or not math.isfinite(eps) or eps <= 0):
        raise CoverageGap("unsupported_rms_config")
    if "layers.0.input_layernorm.weight" not in archive.keys():
        raise CoverageGap("missing_rms_weight")
    weight = archive.get_tensor("layers.0.input_layernorm.weight")
    if weight.shape != (width,) or weight.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise CoverageGap("rms_weight_shape_mismatch")
    clues = plan.get("lookup_integers", [])
    if "lookup_neighbor_pair" in plan["required_probes"] and not clues:
        raise CoverageGap("missing_lookup_integers")
    sweep = bool(
        {"L1_A", "lookup_neighbor_pair", "shape_domain_sweep"} & set(plan["required_probes"])
    )
    sample = select_shapes(
        corpus, clues, width, limits, plan.get("complexity_spike", False), sweep=sweep
    )
    details["sample_counts"] = sample["counts"]
    reference_weight = weight.double()
    models = {}
    for row in sample["shapes"]:
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
            row["dtype"]
        ]
        if dtype not in models:
            ops = []
            for _ in range(2):
                op = qwen2.Qwen2RMSNorm(width, eps=eps).eval()
                op.load_state_dict({"weight": weight}, strict=True)
                ops.append(op.to(device=device, dtype=dtype))
            models[dtype] = ops
        x = torch.empty_strided(row["shape"], row["stride"], device=device, dtype=dtype).normal_()

        def reference(tensor):
            high = tensor.cpu().double()
            return high * torch.rsqrt(high.square().mean(-1, keepdim=True) + eps) * reference_weight

        yield row, x, models[dtype], reference
