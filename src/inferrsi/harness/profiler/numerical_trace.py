"""Per-operator numerical trace capture and static graph tap buffers.

PyTorch is imported lazily inside capture methods so importing this module requires
only the Python standard library. Exported trace manifests are strict JSON
(``allow_nan=False``): non-finite counts are integers, summary statistics cover finite
active elements (or ``None`` when no active element is finite), and boundary samples
encode non-finite scalars as ``"NaN"``, ``"Inf"``, or ``"-Inf"``.
"""

from __future__ import annotations

import hashlib
import json
import math
import stat
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from ..records.atomic_json import atomic_write_json

TRACE_SCHEMA = "inferrsi-numerical-trace-v1"
MAX_TRACE_BYTES = 16 << 20

# Uninitialized allocations and scalar/bookkeeping calls must be skipped so random
# allocator bytes never trigger false non-finite diffs.
_ALWAYS_SKIP_OPS = frozenset({
    "aten._local_scalar_dense",
    "aten.item",
    "aten.lift_fresh",
    "aten.lift_fresh_copy",
    "aten.detach",
    "aten.detach_",
    "aten.alias",
    "aten.record_stream",
    "aten.empty",
    "aten.empty_strided",
    "aten.empty_like",
    "aten.new_empty",
    "aten.new_empty_strided",
    "aten.is_pinned",
    "aten._pin_memory",
})

_VIEW_OPS = frozenset({
    "aten.view",
    "aten._unsafe_view",
    "aten.reshape",
    "aten.slice",
    "aten.select",
    "aten.transpose",
    "aten.permute",
    "aten.expand",
    "aten.unsqueeze",
    "aten.squeeze",
    "aten.as_strided",
    "aten.t",
    "aten.narrow",
    "aten.split",
    "aten.split_with_sizes",
    "aten.chunk",
    "aten.unbind",
    "aten.flatten",
    "aten.unflatten",
    "aten.contiguous",
    "aten.movedim",
    "aten.swapdims",
    "aten.swapaxes",
    "aten.diagonal",
    "aten.conj_physical",
    "aten._conj",
    "aten.view_as_real",
    "aten.view_as_complex",
})

_IN_INTERNAL_OP = ContextVar("inferrsi_numerical_trace_internal", default=False)


def _check_identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f"{name} must be a nonempty string of at most 256 characters")
    return value.strip()


def _check_int(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _base_op_name(op_name: str) -> str:
    parts = op_name.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else op_name


def _should_skip_op(
    op_name: str,
    *,
    include_views: bool,
    op_filter: tuple[str, ...] | None,
) -> bool:
    if op_name.startswith("prim."):
        return True
    base = _base_op_name(op_name)
    if base in _ALWAYS_SKIP_OPS:
        return True
    if not include_views and base in _VIEW_OPS:
        return True
    if op_filter is not None and not any(
        op_name == prefix or base == prefix or op_name.startswith(prefix)
        for prefix in op_filter
    ):
        return True
    return False


def _encode_sample_scalar(value: float):
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    return float(value)


def _sample_digest(first_values: list, last_values: list) -> str:
    payload = json.dumps(
        [first_values, last_values], separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _unwrap_tensor(tensor):
    to_local = getattr(tensor, "to_local", None)
    if callable(to_local) and hasattr(tensor, "placements"):
        return to_local(), {
            "global_shape": [int(d) for d in tensor.shape],
            "placements": [str(p) for p in tensor.placements],
        }
    return tensor, {}


def _iter_tensors(tree, prefix: str):
    import torch

    if isinstance(tree, torch.Tensor):
        yield prefix, tree
    elif isinstance(tree, (tuple, list)):
        for idx, item in enumerate(tree):
            yield from _iter_tensors(item, f"{prefix}[{idx}]")
    elif isinstance(tree, Mapping):
        for key in sorted(tree, key=str):
            yield from _iter_tensors(tree[key], f"{prefix}.{key}")


def _validate_snapshot_dir(path: Path) -> Path:
    path = Path(path)
    if path.is_symlink():
        raise ValueError("snapshot_dir must not be a symbolic link")
    if not path.exists():
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ValueError("snapshot_dir must be a regular directory")
    return path


@contextmanager
def suspend_numerical_capture():
    """Temporarily suspend active TorchDispatchMode hooks during internal reductions."""
    from torch.utils._python_dispatch import (
        _get_current_dispatch_mode,
        _pop_mode_temporarily,
    )

    token = _IN_INTERNAL_OP.set(True)
    popped = []
    try:
        while _get_current_dispatch_mode() is not None:
            cm = _pop_mode_temporarily()
            cm.__enter__()
            popped.append(cm)
        yield
    finally:
        for cm in reversed(popped):
            cm.__exit__(None, None, None)
        _IN_INTERNAL_OP.reset(token)


def _acc_dtype(torch, tensor):
    if tensor.device.type == "cpu":
        return torch.float64
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _record_slot_async(
    torch,
    tensor,
    stats_slot,
    sample_slot,
    sample_values: int,
    valid_tokens,
) -> None:
    """Write 10 summary statistics and 2*sample_values boundary elements without host sync."""
    stats_slot.zero_()
    sample_slot.zero_()
    numel = int(tensor.numel())
    if numel == 0:
        return

    dynamic = isinstance(valid_tokens, torch.Tensor) and tensor.ndim > 0
    if not dynamic and valid_tokens is not None and tensor.ndim > 0:
        extent = min(max(0, int(valid_tokens)), int(tensor.shape[0]))
        active = tensor.detach().narrow(0, 0, extent).reshape(-1)
        if int(active.numel()) == 0:
            return
        valid_mask = torch.ones((active.numel(),), dtype=torch.bool, device=tensor.device)
        valid_count = torch.tensor(active.numel(), dtype=stats_slot.dtype, device=tensor.device)
        flat = active
    elif dynamic:
        cols = math.prod(int(d) for d in tensor.shape[1:])
        rows = torch.where(valid_tokens < 0, tensor.shape[0], valid_tokens).clamp(
            0, tensor.shape[0]
        )
        row_mask = torch.arange(tensor.shape[0], device=tensor.device) < rows
        valid_mask = row_mask[:, None].expand(-1, cols).reshape(-1)
        valid_count = (rows * cols).to(dtype=stats_slot.dtype)
        flat = tensor.detach().reshape(-1)
    else:
        flat = tensor.detach().reshape(-1)
        valid_mask = torch.ones((flat.numel(),), dtype=torch.bool, device=tensor.device)
        valid_count = torch.tensor(flat.numel(), dtype=stats_slot.dtype, device=tensor.device)

    work_dt = _acc_dtype(torch, flat)
    raw = flat.abs() if flat.is_complex() else flat
    if raw.is_floating_point() or flat.is_complex():
        is_nan = flat.isnan() & valid_mask
        is_inf = flat.isinf() & valid_mask
        is_fin = torch.isfinite(flat) & valid_mask
    else:
        is_nan = torch.zeros_like(valid_mask)
        is_inf = torch.zeros_like(valid_mask)
        is_fin = valid_mask

    vals = raw.to(dtype=work_dt)
    safe = vals.masked_fill(~is_fin, 0.0)
    fin_count = is_fin.sum().to(dtype=stats_slot.dtype)
    fin_denom = fin_count.clamp_min(1.0).to(dtype=work_dt)
    nan_count = is_nan.sum().to(dtype=stats_slot.dtype)
    inf_count = is_inf.sum().to(dtype=stats_slot.dtype)
    zero_count = ((vals == 0) & valid_mask).sum().to(dtype=stats_slot.dtype)

    high = vals.masked_fill(~is_fin, -math.inf).amax().to(dtype=stats_slot.dtype)
    low = vals.masked_fill(~is_fin, math.inf).amin().to(dtype=stats_slot.dtype)
    mean_w = safe.sum() / fin_denom
    centered = (vals - mean_w).masked_fill(~is_fin, 0.0)
    std_w = torch.linalg.vector_norm(centered) / fin_denom.sqrt()
    l2_w = torch.linalg.vector_norm(safe)

    stats_slot.copy_(
        torch.stack((
            valid_count,
            fin_count,
            nan_count,
            inf_count,
            zero_count,
            high,
            low,
            mean_w.to(dtype=stats_slot.dtype),
            std_w.to(dtype=stats_slot.dtype),
            l2_w.to(dtype=stats_slot.dtype),
        ))
    )

    if sample_values > 0:
        sample_vals = (flat.abs() if flat.is_complex() else flat).to(dtype=sample_slot.dtype)
        if not dynamic:
            cnt = int(flat.numel())
            h_len = min(cnt, sample_values)
            t_len = min(max(0, cnt - sample_values), sample_values)
            if h_len:
                sample_slot[:h_len].copy_(sample_vals[:h_len])
            if t_len:
                sample_slot[sample_values : sample_values + t_len].copy_(sample_vals[-t_len:])
        else:
            cnt_i = valid_count.to(dtype=torch.int64)
            idx = torch.arange(sample_values, device=tensor.device, dtype=torch.int64)
            max_idx = max(int(sample_vals.numel()) - 1, 0)
            head = sample_vals[idx.clamp_max(max_idx)].masked_fill(idx >= cnt_i, 0.0)
            t_len = (cnt_i - sample_values).clamp(0, sample_values)
            t_idx = (idx + cnt_i - t_len).clamp(0, max_idx)
            tail = sample_vals[t_idx].masked_fill(idx >= t_len, 0.0)
            sample_slot[:sample_values].copy_(head)
            sample_slot[sample_values : 2 * sample_values].copy_(tail)


def _materialize_slot(meta: dict, stats_row: list[float], sample_row: list[float]) -> dict:
    valid_numel = int(round(stats_row[0]))
    finite_numel = int(round(stats_row[1]))
    nan_count = int(round(stats_row[2]))
    inf_count = int(round(stats_row[3]))
    zero_count = int(round(stats_row[4]))
    zero_ratio = float(zero_count / valid_numel) if valid_numel > 0 else 0.0

    if finite_numel > 0:
        high = float(stats_row[5])
        low = float(stats_row[6])
        mean = float(stats_row[7])
        std = float(stats_row[8]) if finite_numel > 1 else 0.0
        abs_max = float(max(abs(high), abs(low)))
        l2_norm = float(stats_row[9])
    else:
        high = low = mean = std = abs_max = l2_norm = None

    k = meta["sample_values"]
    h_len = min(valid_numel, k)
    t_len = min(max(0, valid_numel - k), k)
    first_values = [_encode_sample_scalar(v) for v in sample_row[:h_len]]
    last_values = [_encode_sample_scalar(v) for v in sample_row[k : k + t_len]]

    out = {
        "shape": meta["shape"],
        "dtype": meta["dtype"],
        "device": meta["device"],
        "numel": meta["numel"],
        "valid_numel": valid_numel,
        "finite_numel": finite_numel,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_ratio": zero_ratio,
        "max": high,
        "min": low,
        "mean": mean,
        "std": std,
        "abs_max": abs_max,
        "l2_norm": l2_norm,
        "first_values": first_values,
        "last_values": last_values,
        "sample_sha256": _sample_digest(first_values, last_values),
    }
    if "global_shape" in meta:
        out["global_shape"] = meta["global_shape"]
        out["placements"] = meta["placements"]
    return out


def fingerprint_tensor(
    tensor,
    *,
    sample_values: int = 4,
    valid_tokens: int | None = None,
) -> dict:
    """Compute one strict-JSON numerical fingerprint on an eager tensor."""
    import torch

    _check_int(sample_values, "sample_values", minimum=0)
    with suspend_numerical_capture(), torch.no_grad():
        local, layout = _unwrap_tensor(tensor)
        slot_dt = _acc_dtype(torch, local)
        stats_slot = torch.zeros((10,), dtype=slot_dt, device=local.device)
        sample_slot = torch.zeros(
            (max(2 * sample_values, 1),), dtype=slot_dt, device=local.device
        )
        _record_slot_async(
            torch, local, stats_slot, sample_slot, sample_values, valid_tokens
        )
        meta = {
            "shape": [int(d) for d in local.shape],
            "dtype": str(local.dtype).removeprefix("torch."),
            "device": str(local.device),
            "numel": int(local.numel()),
            "sample_values": sample_values,
            **layout,
        }
        return _materialize_slot(meta, stats_slot.cpu().tolist(), sample_slot.cpu().tolist())


class GraphTapBuffer:
    """Pre-allocated static arena for recording operator fingerprints inside a captured graph.

    Allocate the tap buffer before entering ``torch.cuda.CUDAGraph`` or
    ``torch.npu.NPUGraph`` capture. Recording inside capture emits only device-side
    reductions and copies into static slots (zero ``.item()`` or host synchronization).
    Call :meth:`materialize_slots` after each ``graph.replay()`` to decode strict-JSON records.
    """

    def __init__(
        self,
        *,
        device: str = "cpu",
        max_slots: int = 256,
        sample_values: int = 4,
        padded_tokens: int | None = None,
    ) -> None:
        import torch

        _check_int(max_slots, "max_slots", minimum=1)
        _check_int(sample_values, "sample_values", minimum=0)
        if padded_tokens is not None:
            _check_int(padded_tokens, "padded_tokens", minimum=1)
        with suspend_numerical_capture():
            self.device = torch.device(device)
            self.max_slots = max_slots
            self.sample_values = sample_values
            self.padded_tokens = padded_tokens
            slot_dt = torch.float64 if self.device.type == "cpu" else torch.float32
            self.stats_pool = torch.zeros((max_slots, 10), dtype=slot_dt, device=self.device)
            self.sample_pool = torch.zeros(
                (max_slots, max(2 * sample_values, 1)), dtype=slot_dt, device=self.device
            )
            self.valid_tokens_slot = torch.full(
                (), -1, dtype=torch.int64, device=self.device
            )
        self._slot_metas: list[dict] = []
        self.dropped_tensors = 0

    def set_valid_tokens(self, count: int | None) -> None:
        with suspend_numerical_capture():
            if count is None:
                value = -1
            else:
                value = _check_int(count, "valid_tokens", minimum=0)
                if self.padded_tokens is not None and value > self.padded_tokens:
                    raise ValueError("valid_tokens cannot exceed padded_tokens")
            self.valid_tokens_slot.fill_(value)

    def record_tensor(self, tensor, *, apply_padding_trim: bool = False) -> int | None:
        import torch

        with suspend_numerical_capture(), torch.no_grad():
            local, layout = _unwrap_tensor(tensor)
            if len(self._slot_metas) >= self.max_slots or local.device != self.device:
                self.dropped_tensors += 1
                return None
            slot = len(self._slot_metas)
            self._slot_metas.append({
                "shape": [int(d) for d in local.shape],
                "dtype": str(local.dtype).removeprefix("torch."),
                "device": str(local.device),
                "numel": int(local.numel()),
                "sample_values": self.sample_values,
                **layout,
            })
            should_trim = apply_padding_trim and local.ndim > 0 and (
                self.padded_tokens is None or int(local.shape[0]) == self.padded_tokens
            )
            vt = self.valid_tokens_slot if should_trim else None
            _record_slot_async(
                torch,
                local,
                self.stats_pool[slot],
                self.sample_pool[slot],
                self.sample_values,
                vt,
            )
            return slot

    def materialize_slots(self) -> list[dict]:
        with suspend_numerical_capture():
            used = len(self._slot_metas)
            if used == 0:
                return []
            stats_cpu = self.stats_pool[:used].cpu().tolist()
            samples_cpu = self.sample_pool[:used].cpu().tolist()
            return [
                _materialize_slot(self._slot_metas[i], stats_cpu[i], samples_cpu[i])
                for i in range(used)
            ]


@dataclass
class _CapturedGraphOp:
    stage: str
    op: str
    input_slots: dict[str, int]
    output_slots: dict[str, int]


class GraphRegionHandle:
    """Handle returned by :meth:`NumericalTraceCapture.graph_region` for post-replay harvest."""

    def __init__(self, parent: NumericalTraceCapture, graph_id: str, tap: GraphTapBuffer) -> None:
        self._parent = parent
        self.graph_id = graph_id
        self.tap = tap
        self._ops: list[_CapturedGraphOp] = []
        self.replay_count = 0

    def set_valid_tokens(self, count: int | None) -> None:
        self.tap.set_valid_tokens(count)

    def materialize_replay(self) -> list[dict]:
        """Decode all tapped operator fingerprints after a ``graph.replay()`` completes."""
        decoded = self.tap.materialize_slots()
        self.replay_count += 1
        emitted = []
        for entry in self._ops:
            if len(self._parent.records) >= self._parent.max_ops:
                self._parent.truncated = True
                break
            call_idx = self._parent._counts[(entry.stage, entry.op)]
            self._parent._counts[(entry.stage, entry.op)] += 1
            rec = {
                "seq": len(self._parent.records),
                "stage": entry.stage,
                "op": entry.op,
                "call_index": call_idx,
                "execution_mode": "graph_replay",
                "graph_id": self.graph_id,
                "replay_index": self.replay_count - 1,
                "inputs": {k: decoded[idx] for k, idx in entry.input_slots.items()},
                "outputs": {k: decoded[idx] for k, idx in entry.output_slots.items()},
                "snapshot_path": None,
            }
            self._parent.records.append(rec)
            emitted.append(rec)
        self._parent._graphs[self.graph_id]["replay_count"] = self.replay_count
        self._parent._graphs[self.graph_id]["dropped_tensors"] = self.tap.dropped_tensors
        return emitted


class NumericalTraceCapture:
    """Context manager capturing per-operator numerical fingerprints without model edits."""

    def __init__(
        self,
        *,
        workload: str,
        revision: str,
        rank: int = 0,
        world_size: int = 1,
        sample_values: int = 4,
        max_ops: int = 4096,
        include_views: bool = False,
        op_filter: Sequence[str] | None = None,
        snapshot_dir: Path | None = None,
        snapshot_ops: Sequence[str] = (),
        max_snapshots: int = 8,
    ) -> None:
        self.workload = _check_identifier(workload, "workload")
        self.revision = _check_identifier(revision, "revision")
        self.rank = _check_int(rank, "rank", minimum=0)
        self.world_size = _check_int(world_size, "world_size", minimum=1)
        if self.rank >= self.world_size:
            raise ValueError("rank must be strictly less than world_size")
        self.sample_values = _check_int(sample_values, "sample_values", minimum=0)
        self.max_ops = _check_int(max_ops, "max_ops", minimum=1)
        if not isinstance(include_views, bool):
            raise ValueError("include_views must be a boolean")
        self.include_views = include_views
        if op_filter is not None:
            if not isinstance(op_filter, (tuple, list)) or not op_filter or any(
                not isinstance(item, str) or not item.strip() for item in op_filter
            ):
                raise ValueError("op_filter must be None or a nonempty sequence of op names")
            self.op_filter: tuple[str, ...] | None = tuple(item.strip() for item in op_filter)
        else:
            self.op_filter = None
        if not isinstance(snapshot_ops, (tuple, list)) or any(
            not isinstance(item, str) or not item.strip() for item in snapshot_ops
        ):
            raise ValueError("snapshot_ops must be a sequence of nonempty op names")
        self.snapshot_ops = tuple(item.strip() for item in snapshot_ops)
        self.max_snapshots = _check_int(max_snapshots, "max_snapshots", minimum=0)
        self.snapshot_dir = (
            _validate_snapshot_dir(snapshot_dir) if snapshot_dir is not None else None
        )
        if self.snapshot_ops and self.snapshot_dir is None:
            raise ValueError("snapshot_dir is required when snapshot_ops is configured")

        self.records: list[dict] = []
        self.truncated = False
        self._stage_stack: list[tuple[str, int | None, int | None]] = [("root", None, None)]
        self._counts: dict[tuple[str, str], int] = defaultdict(int)
        self._graphs: dict[str, dict] = {}
        self._active_graph: GraphRegionHandle | None = None
        self._mode = None
        self._snapshots_written = 0

    @property
    def current_stage(self) -> tuple[str, int | None, int | None]:
        return self._stage_stack[-1]

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        valid_tokens: int | None = None,
        padded_tokens: int | None = None,
    ):
        clean = _check_identifier(name, "stage")
        if valid_tokens is not None:
            _check_int(valid_tokens, "valid_tokens", minimum=0)
        if padded_tokens is not None:
            _check_int(padded_tokens, "padded_tokens", minimum=1)
        parent_name, parent_vt, parent_pt = self.current_stage
        full_name = clean if parent_name == "root" else f"{parent_name}.{clean}"
        effective_vt = valid_tokens if valid_tokens is not None else parent_vt
        effective_pt = padded_tokens if padded_tokens is not None else parent_pt
        if (
            effective_vt is not None
            and effective_pt is not None
            and effective_vt > effective_pt
        ):
            raise ValueError("valid_tokens cannot exceed padded_tokens")
        self._stage_stack.append((full_name, effective_vt, effective_pt))
        try:
            yield
        finally:
            self._stage_stack.pop()

    @contextmanager
    def graph_region(
        self,
        graph_id: str,
        *,
        device: str = "cpu",
        max_slots: int = 256,
        valid_tokens: int | None = None,
        padded_tokens: int | None = None,
    ):
        clean_id = _check_identifier(graph_id, "graph_id")
        if clean_id in self._graphs:
            raise ValueError(f"Duplicate graph_id {clean_id!r} in the same trace capture")
        if self._active_graph is not None:
            raise RuntimeError("Nested graph_region capture is not supported")
        _, stage_vt, stage_pt = self.current_stage
        effective_pt = padded_tokens if padded_tokens is not None else stage_pt
        effective_vt = valid_tokens if valid_tokens is not None else stage_vt
        tap = GraphTapBuffer(
            device=device,
            max_slots=max_slots,
            sample_values=self.sample_values,
            padded_tokens=effective_pt,
        )
        if effective_vt is not None:
            tap.set_valid_tokens(effective_vt)
        handle = GraphRegionHandle(self, clean_id, tap)
        self._graphs[clean_id] = {
            "device": str(tap.device),
            "max_slots": max_slots,
            "padded_tokens": effective_pt,
            "captured_ops": 0,
            "tap_slots": 0,
            "dropped_tensors": 0,
            "replay_count": 0,
        }
        self._active_graph = handle
        try:
            yield handle
        finally:
            self._active_graph = None
            self._graphs[clean_id]["captured_ops"] = len(handle._ops)
            self._graphs[clean_id]["tap_slots"] = len(tap._slot_metas)
            self._graphs[clean_id]["dropped_tensors"] = tap.dropped_tensors

    def __enter__(self) -> NumericalTraceCapture:
        from torch.utils._python_dispatch import TorchDispatchMode

        if self._mode is not None:
            raise RuntimeError("NumericalTraceCapture is already active")
        owner = self

        class _DispatchCaptureMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if _IN_INTERNAL_OP.get():
                    return func(*args, **kwargs)
                op_name = str(func)
                if _should_skip_op(
                    op_name,
                    include_views=owner.include_views,
                    op_filter=owner.op_filter,
                ):
                    return func(*args, **kwargs)
                return owner._dispatch_and_record(func, op_name, args, kwargs)

        self._mode = _DispatchCaptureMode()
        self._mode.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        mode, self._mode = self._mode, None
        if mode is not None:
            mode.__exit__(exc_type, exc, tb)

    def _maybe_save_snapshot(
        self,
        stage_name: str,
        op_name: str,
        call_index: int,
        in_tensors: list[tuple[str, object]],
        out_tensors: list[tuple[str, object]],
        valid_tokens: int | None,
    ) -> str | None:
        if (
            self.snapshot_dir is None
            or not self.snapshot_ops
            or self._snapshots_written >= self.max_snapshots
        ):
            return None
        base = _base_op_name(op_name)
        if not any(
            op_name == target or base == target or op_name.startswith(target)
            for target in self.snapshot_ops
        ):
            return None
        import torch

        with suspend_numerical_capture():
            filename = f"rank{self.rank}_seq{len(self.records):04d}_{base.replace('.', '_')}.pt"
            dest = self.snapshot_dir / filename
            if dest.is_symlink():
                raise ValueError("Refusing to write snapshot through a symbolic link")
            payload = {
                "schema": TRACE_SCHEMA,
                "stage": stage_name,
                "op": op_name,
                "call_index": call_index,
                "valid_tokens": valid_tokens,
                "inputs": {k: t.detach().cpu().clone() for k, t in in_tensors},
                "outputs": {k: t.detach().cpu().clone() for k, t in out_tensors},
            }
            torch.save(payload, dest)
            self._snapshots_written += 1
            return filename

    def _dispatch_and_record(self, func, op_name: str, args: tuple, kwargs: dict):
        stage_name, valid_tokens, padded_tokens = self.current_stage
        in_tensors = [
            *list(_iter_tensors(args, "in")),
            *list(_iter_tensors(kwargs, "kw")),
        ]

        active_graph = self._active_graph
        if active_graph is not None:
            in_slots = {}
            for key, tensor in in_tensors:
                slot = active_graph.tap.record_tensor(
                    tensor, apply_padding_trim=True
                )
                if slot is not None:
                    in_slots[key] = slot
            out = func(*args, **kwargs)
            out_tensors = list(_iter_tensors(out, "out"))
            if not out_tensors:
                return out
            out_slots = {}
            for key, tensor in out_tensors:
                slot = active_graph.tap.record_tensor(
                    tensor, apply_padding_trim=True
                )
                if slot is not None:
                    out_slots[key] = slot
            active_graph._ops.append(
                _CapturedGraphOp(stage_name, op_name, in_slots, out_slots)
            )
            return out

        if len(self.records) >= self.max_ops:
            self.truncated = True
            return func(*args, **kwargs)

        def _effective_vt(tensor) -> int | None:
            if valid_tokens is None or tensor.ndim == 0:
                return None
            if padded_tokens is not None and int(tensor.shape[0]) != padded_tokens:
                return None
            return valid_tokens

        # Fingerprint inputs before executing func in case func mutates an input in-place.
        in_fps = {
            key: fingerprint_tensor(
                tensor,
                sample_values=self.sample_values,
                valid_tokens=_effective_vt(tensor),
            )
            for key, tensor in in_tensors
        }
        out = func(*args, **kwargs)
        out_tensors = list(_iter_tensors(out, "out"))
        if not out_tensors:
            return out
        out_fps = {
            key: fingerprint_tensor(
                tensor,
                sample_values=self.sample_values,
                valid_tokens=_effective_vt(tensor),
            )
            for key, tensor in out_tensors
        }
        call_idx = self._counts[(stage_name, op_name)]
        self._counts[(stage_name, op_name)] += 1
        snap_rel = self._maybe_save_snapshot(
            stage_name, op_name, call_idx, in_tensors, out_tensors, valid_tokens
        )
        self.records.append({
            "seq": len(self.records),
            "stage": stage_name,
            "op": op_name,
            "call_index": call_idx,
            "execution_mode": "eager",
            "graph_id": None,
            "replay_index": None,
            "inputs": in_fps,
            "outputs": out_fps,
            "snapshot_path": snap_rel,
        })
        return out

    def to_dict(self) -> dict:
        nan_ops = sum(
            1
            for rec in self.records
            if any(fp["nan_count"] > 0 for fp in rec["outputs"].values())
        )
        inf_ops = sum(
            1
            for rec in self.records
            if any(fp["inf_count"] > 0 for fp in rec["outputs"].values())
        )
        return {
            "schema": TRACE_SCHEMA,
            "workload": self.workload,
            "revision": self.revision,
            "rank": self.rank,
            "world_size": self.world_size,
            "sample_values": self.sample_values,
            "max_ops": self.max_ops,
            "include_views": self.include_views,
            "op_filter": list(self.op_filter) if self.op_filter is not None else None,
            "truncated": self.truncated,
            "recorded_ops": len(self.records),
            "health": {
                "ops_with_nan_outputs": nan_ops,
                "ops_with_inf_outputs": inf_ops,
            },
            "graphs": dict(self._graphs),
            "records": list(self.records),
        }

    def write_json(self, path: Path) -> str:
        """Atomically write the strict-JSON trace manifest and return its SHA-256 digest."""
        path = Path(path)
        doc = self.to_dict()
        atomic_write_json(path, doc)
        raw = path.read_bytes()
        if len(raw) > MAX_TRACE_BYTES:
            raise ValueError("Serialized numerical trace exceeds MAX_TRACE_BYTES")
        return hashlib.sha256(raw).hexdigest()
