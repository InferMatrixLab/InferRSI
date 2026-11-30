"""One allowlisted video DiT optimization for the hot-reload pilot."""

import hashlib
import inspect
import os
import textwrap
import uuid
from functools import partial
from pathlib import Path
from types import MethodType

import torch
import triton
import triton.language as tl

TILES = {"B": 128, "C": 256, "D": 512}
_KNOWN_RESIDUALS = (
    "hidden_states = (hidden_states + attn_output * gate_msa).type_as(hidden_states)",
    "hidden_states = (hidden_states + ff_output * c_gate_msa).type_as(hidden_states)",
)
_REPLACEMENTS = (
    "hidden_states = pilot_residual(hidden_states, attn_output, gate_msa)",
    "hidden_states = pilot_residual(hidden_states, ff_output, c_gate_msa)",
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
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    b, s, c = i // (S * C), (i // C) % S, i % C
    x = tl.load(X + b * XS[0] + s * XS[1] + c * XS[2], i < N, 0).to(tl.float32)
    y = tl.load(Y + b * YS[0] + s * YS[1] + c * YS[2], i < N, 0).to(tl.float32)
    g = tl.load(G + b * GS[0] + s * GS[1] + c * GS[2], i < N, 0).to(tl.float32)
    product = y * g
    if ROUND_BF16:
        product = product.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + i, x + product, i < N)


def candidate_digest(candidate):
    return hashlib.sha256(Path(__file__).read_bytes() + candidate.encode("ascii")).hexdigest()


def _residual(x, y, gate, *, tile, launch):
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
    _gated_residual[(triton.cdiv(x.numel(), tile),)](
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
        enable_fp_fusion=False,
    )
    launch()
    return out


def _build_forward(original, residual):
    source = textwrap.dedent(inspect.getsource(original))
    for old, new in zip(_KNOWN_RESIDUALS, _REPLACEMENTS, strict=True):
        if source.count(old) != 1:
            raise ValueError("The pinned Wan block residual expressions have changed")
        source = source.replace(old, new)
    namespace = dict(original.__globals__, pilot_residual=residual)
    exec(compile(source, "<wan-gated-residual-pilot>", "exec"), namespace)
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

    def _pilot_receipt(self):
        if not hasattr(self, "_pilot_instance"):
            self._pilot_instance = uuid.uuid4().hex
        pipeline = self.model_runner.pipeline
        transformer = pipeline.transformer
        graph = getattr(pipeline, "_denoise_graph_runner", None)
        layout = tuple(
            (name, w.data_ptr(), tuple(w.shape), tuple(w.stride()), str(w.dtype))
            for name, w in transformer.named_parameters()
        )
        return {
            "instance": self._pilot_instance,
            "rank": self.rank,
            "weights": hashlib.sha256(repr(layout).encode()).hexdigest(),
            "activation_id": getattr(self, "_pilot_activation", None),
            "artifact_sha256": getattr(self, "_pilot_digest", None),
            "launches": getattr(self, "_pilot_launches", 0),
            "graph": graph.stats() if graph is not None else None,
            "graph_enabled": bool(graph is not None and graph.enabled),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    def pilot_probe(self):
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        world = get_world_group()
        receipts = [None] * world.world_size
        try:
            self._pilot_blocks()
            local = self._pilot_receipt()
        except Exception as error:
            local = {"rank": self.rank, "error": str(error)}
        torch.distributed.all_gather_object(receipts, local, group=world.cpu_group)
        if any(row.get("error") for row in receipts):
            raise RuntimeError(f"Worker receipt unavailable: {receipts}")
        return receipts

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

        def launch():
            self._pilot_launches += 1

        replacement = _build_forward(
            WanTransformerBlock.forward, partial(_residual, tile=TILES[candidate], launch=launch)
        )
        torch.cuda.synchronize()
        graph = getattr(pipeline, "_denoise_graph_runner", None)
        if graph is not None:
            graph.clear()
            pipeline._denoise_graph_runner = pipeline._build_denoise_graph_runner(self.od_config)
        for block in blocks:
            block.forward = MethodType(replacement, block)
        self._pilot_forward = replacement
        self._pilot_launches = 0
        self._pilot_activation = activation_id
        self._pilot_digest = digest
        return True
