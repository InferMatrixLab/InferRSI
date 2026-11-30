"""Allowlisted Wan DiT changes and per-rank receipts for the hot-update pilot."""

import hashlib
import inspect
import os
import textwrap
import uuid
from collections import Counter
from functools import partial, wraps
from types import MethodType

import torch
import triton
import triton.language as tl
from variants import VARIANTS, candidate_digest

_KNOWN_RESIDUALS = (
    "hidden_states = (hidden_states + attn_output * gate_msa).type_as(hidden_states)",
    "hidden_states = (hidden_states + ff_output * c_gate_msa).type_as(hidden_states)",
)
_REPLACEMENTS = (
    "hidden_states = pilot_self_gate(hidden_states, attn_output, gate_msa)",
    "hidden_states = pilot_ffn_gate(hidden_states, ff_output, c_gate_msa)",
)


@triton.jit
def _gated_residual(
    X,
    Y,
    G,
    Out,
    N: tl.constexpr,
    S: tl.constexpr,
    C: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    GS: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    TILE: tl.constexpr,
    ROW_GRID: tl.constexpr,
):
    if ROW_GRID:
        row = tl.program_id(0)
        c = tl.program_id(1) * TILE + tl.arange(0, TILE)
        b, s = row // S, row % S
        i = row * C + c
        valid = c < C
    else:
        i = tl.program_id(0) * TILE + tl.arange(0, TILE)
        b, s, c = i // (S * C), (i // C) % S, i % C
        valid = i < N
    x = tl.load(X + b * XS[0] + s * XS[1] + c * XS[2], valid, 0).to(tl.float32)
    y = tl.load(Y + b * YS[0] + s * YS[1] + c * YS[2], valid, 0).to(tl.float32)
    g = tl.load(G + b * GS[0] + s * GS[1] + c * GS[2], valid, 0).to(tl.float32)
    product = y * g
    if ROUND_BF16:
        product = product.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + i, x + product, valid)


def _residual(x, y, gate, *, spec, count, name):
    if (
        x.ndim != 3
        or y.shape != x.shape
        or gate.ndim != 3
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or y.dtype != x.dtype
        or gate.dtype not in (torch.bfloat16, torch.float32)
        or any(a != b and a != 1 for a, b in zip(gate.shape, x.shape))
    ):
        return (x + y * gate).type_as(x)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    gate_strides = tuple(0 if n == 1 else stride for n, stride in zip(gate.shape, gate.stride()))
    tile = spec.tile
    if spec.row_grid:
        grid = (x.shape[0] * x.shape[1], triton.cdiv(x.shape[2], tile))
    else:
        grid = (triton.cdiv(x.numel(), tile),)
    _gated_residual[grid](
        x,
        y,
        gate,
        out,
        x.numel(),
        x.shape[1],
        x.shape[2],
        x.stride(),
        y.stride(),
        gate_strides,
        gate.dtype == torch.bfloat16,
        tile,
        spec.row_grid,
        enable_fp_fusion=False,
    )
    count(name)
    return out


def _build_forward(original, spec, count):
    source = textwrap.dedent(inspect.getsource(original))

    def replace_once(source, old, new):
        if source.count(old) != 1:
            raise ValueError(f"The pinned Wan block expression changed: {old}")
        return source.replace(old, new)

    def cross_add(hidden, output):
        if hidden.shape != output.shape or hidden.dtype != output.dtype:
            return hidden + output
        count("cross_add")
        # The self-attention residual just allocated this tensor in inference mode.
        return hidden.add_(output)

    def ffn_gelu(ffn, hidden):
        # The first linear creates a fresh buffer, which GELU can consume in place.
        projected = ffn.net_0.proj(hidden)
        torch.ops.aten.gelu.out(projected, approximate=ffn.net_0.approximate, out=projected)
        count("ffn_gelu")
        return ffn.net_2(ffn.net_1(projected))

    source = replace_once(source, _KNOWN_RESIDUALS[0], _REPLACEMENTS[0])
    if spec.both_gates:
        source = replace_once(source, _KNOWN_RESIDUALS[1], _REPLACEMENTS[1])
    if spec.inplace_cross:
        source = replace_once(
            source,
            "hidden_states = hidden_states + attn_output",
            "hidden_states = pilot_cross_add(hidden_states, attn_output)",
        )
    if spec.inplace_gelu:
        source = replace_once(
            source,
            "ff_output = self.ffn(norm_hidden_states)",
            "ff_output = pilot_ffn_gelu(self.ffn, norm_hidden_states)",
        )
    source = replace_once(
        source, "return hidden_states", "pilot_count_block()\n    return hidden_states"
    )
    namespace = dict(
        original.__globals__,
        pilot_self_gate=partial(_residual, spec=spec, count=count, name="self_gate"),
        pilot_ffn_gate=partial(_residual, spec=spec, count=count, name="ffn_gate"),
        pilot_cross_add=cross_add,
        pilot_ffn_gelu=ffn_gelu,
        pilot_count_block=partial(count, "block_forward"),
    )
    exec(compile(source, "<wan-dit-pilot>", "exec"), namespace)
    return namespace["forward"]


class WanHotReload:
    """Diffusion worker extension for a synchronous, exclusively leased test engine."""

    def _pilot_blocks(self):
        from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformerBlock

        pipeline = self.model_runner.pipeline
        if type(pipeline).__name__ != "Wan22Pipeline" or pipeline.transformer_2 is not None:
            raise RuntimeError("The pilot requires a single native Wan22 transformer")
        blocks = list(pipeline.transformer.blocks)
        if not blocks or any(type(block) is not WanTransformerBlock for block in blocks):
            raise RuntimeError("Unexpected transformer blocks")
        expected = getattr(self, "_pilot_forward", WanTransformerBlock.forward)
        for block in blocks:
            if hasattr(block, "_omni_original_forward"):
                raise RuntimeError("The target Wan block has a registered forward hook")
            inner = inspect.unwrap(block.forward)
            if getattr(inner, "__func__", inner) is not expected:
                raise RuntimeError("The target Wan block does not wrap the expected forward")
        return blocks

    def _pilot_receipt(self, report_dit):
        if not hasattr(self, "_pilot_instance"):
            self._pilot_instance = uuid.uuid4().hex
        pipeline = self.model_runner.pipeline
        transformer = pipeline.transformer
        graph = getattr(pipeline, "_denoise_graph_runner", None)
        layout = tuple(
            (name, w.data_ptr(), tuple(w.shape), tuple(w.stride()), str(w.dtype))
            for name, w in transformer.named_parameters()
        )
        counts = dict(getattr(self, "_pilot_op_counts", {}))
        block_forwards = counts.pop("block_forward", 0)
        row = {
            "instance": self._pilot_instance,
            "rank": self.rank,
            "weights": hashlib.sha256(repr(layout).encode()).hexdigest(),
            "activation_id": getattr(self, "_pilot_activation", None),
            "artifact_sha256": getattr(self, "_pilot_digest", None),
            "launches": sum(counts.values()),
            "block_forwards": block_forwards,
            "operator_calls": counts,
            "graph": graph.stats() if graph is not None else None,
            "graph_enabled": bool(graph is not None and graph.enabled),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        if report_dit:
            events, self._pilot_dit_events = self._pilot_dit_events, []
            if events:
                events[-1][1].synchronize()
            row["dit_s"] = sum(start.elapsed_time(end) for start, end in events) / 1000
            row["dit_calls"] = len(events)
        return row

    def pilot_probe(self, report_dit=False):
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        world = get_world_group()
        receipts = [None] * world.world_size
        try:
            self._pilot_blocks()
            local = self._pilot_receipt(report_dit)
        except Exception as error:
            local = {"rank": self.rank, "error": str(error)}
        torch.distributed.all_gather_object(receipts, local, group=world.cpu_group)
        if any(row.get("error") for row in receipts):
            raise RuntimeError(f"Worker receipt unavailable: {receipts}")
        return receipts

    def pilot_enable_dit_timing(self):
        if hasattr(self, "_pilot_dit_events"):
            raise RuntimeError("DiT timing is already installed")
        self._pilot_blocks()
        pipeline = self.model_runner.pipeline
        original = pipeline.predict_noise
        self._pilot_dit_events = []

        @wraps(original)
        def timed_predict_noise(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            output = original(*args, **kwargs)
            end.record()
            self._pilot_dit_events.append((start, end))
            return output

        pipeline.predict_noise = timed_predict_noise
        return True

    def pilot_activate(self, candidate, digest, activation_id, previous):
        from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformerBlock

        if os.environ.get("TORCH_COMPILE_DISABLE") != "1":
            raise RuntimeError("The pilot requires TORCH_COMPILE_DISABLE=1")
        if not activation_id or activation_id == previous:
            raise ValueError("A new activation identity is required")
        if getattr(self, "_pilot_activation", None) != previous:
            raise RuntimeError("Worker activation changed")
        if candidate_digest(candidate) != digest:
            raise ValueError("Candidate digest mismatch")
        pipeline = self.model_runner.pipeline
        blocks = self._pilot_blocks()

        if not hasattr(self, "_pilot_baseline_forwards"):
            self._pilot_baseline_forwards = tuple(block.forward for block in blocks)

        counts = Counter()
        replacement = WanTransformerBlock.forward
        forwards = self._pilot_baseline_forwards
        if candidate != "base":

            def count(name):
                counts[name] += 1

            replacement = _build_forward(replacement, VARIANTS[candidate], count)
            forwards = tuple(MethodType(replacement, block) for block in blocks)
        torch.cuda.synchronize()
        graph = getattr(pipeline, "_denoise_graph_runner", None)
        if graph is not None:
            graph.clear()
            pipeline._denoise_graph_runner = pipeline._build_denoise_graph_runner(self.od_config)
        for block, forward in zip(blocks, forwards, strict=True):
            block.forward = forward
        self._pilot_forward = replacement
        self._pilot_op_counts = counts
        self._pilot_activation = activation_id
        self._pilot_digest = digest
        return True
