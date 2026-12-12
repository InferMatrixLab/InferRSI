"""Selective DiT denoise-graph lifecycle, fresh-pool teardown, and replay witness.

This module owns the Omni DiT graph adapter entry for ``vllm-omni`` (pinned to
``06a28821``). It intentionally does not enter through ``AscendGraphEngine``
(which requires LLM ``FULL_DECODE_ONLY`` and ``ModelCudaGraphManager``). Only
decode-independent replay-guarding primitives (``GraphReplayGuard``) are shared
from ``vllm_common``.

Device-specific pool allocation and cache reclamation stay behind the narrow
``DenoiseGraphDeviceOps`` protocol so CUDA Graph can later plug into the same
lifecycle interface without admitting CUDA Graph recapture in this slice.
"""

from __future__ import annotations

import gc
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ...kernel.witness import capture_scope, capture_snapshot
from ...protocol import BoxError, identifier
from ..vllm_common.graph_guard import GraphReplayGuard, StaleGraphReplayError

PINNED_VLLM_OMNI_REVISION = "06a28821"
DEFAULT_DENOISE_GRAPH_PIPELINES = ("wan2_2", "z_image")
_VALID_WAN22_EXPERTS = ("transformer", "transformer_2")
_RUNNER_RELEASE_PIPELINES = ("qwen_image_21", "sensenova_u1")


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class DitGraphBucket:
    """Single frozen shape/step bucket (and optional expert) for DiT graph mode."""

    height: int
    width: int
    num_frames: int
    num_inference_steps: int
    expert: str | None = None

    def __post_init__(self) -> None:
        _positive_int(self.height, "height")
        _positive_int(self.width, "width")
        _positive_int(self.num_frames, "num_frames")
        _positive_int(self.num_inference_steps, "num_inference_steps")
        if self.expert is not None:
            ident = identifier(self.expert)
            if ident not in _VALID_WAN22_EXPERTS:
                raise ValueError(
                    f"expert must be one of {_VALID_WAN22_EXPERTS}, got {self.expert!r}"
                )

    @property
    def bucket_id(self) -> str:
        base = f"{self.height}x{self.width}x{self.num_frames}@{self.num_inference_steps}"
        return f"{base}:{self.expert}" if self.expert is not None else base

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "height": self.height,
            "width": self.width,
            "num_frames": self.num_frames,
            "num_inference_steps": self.num_inference_steps,
        }
        if self.expert is not None:
            data["expert"] = self.expert
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DitGraphBucket:
        if not isinstance(data, Mapping):
            raise BoxError("invalid_request", "graph bucket must be an object")
        try:
            return cls(
                height=data["height"],
                width=data["width"],
                num_frames=data["num_frames"],
                num_inference_steps=data["num_inference_steps"],
                expert=data.get("expert"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BoxError("invalid_request", f"invalid DitGraphBucket: {exc}") from exc


@dataclass(frozen=True)
class DitGraphKeyShape:
    """Declared tensor shape of one runner-call signature field for the declared bucket.

    Real ``GraphedForward`` cache keys carry no height/width/num_frames/steps field
    (Wan2.2 ``predict_noise`` kwargs, Z-Image ``latents``/``prompt_embeds``), so the
    only bucket-size evidence inside a key is the tensor shapes it was captured with.
    A profile declares which of those shapes the frozen bucket implies, and the
    controller refuses a key whose observed shapes disagree.
    """

    field: str
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise ValueError("key shape field must be a non-empty string")
        if (
            not isinstance(self.shape, tuple)
            or not self.shape
            or not all(type(dim) is int and dim > 0 for dim in self.shape)
        ):
            raise ValueError("key shape must be a non-empty tuple of positive integers")

    def to_dict(self) -> dict[str, Any]:
        return {"field": self.field, "shape": list(self.shape)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DitGraphKeyShape:
        if not isinstance(data, Mapping):
            raise ValueError("key shape must be an object")
        shape = data["shape"]
        if isinstance(shape, list):
            shape = tuple(shape)
        return cls(field=data["field"], shape=shape)


@dataclass(frozen=True)
class DitGraphProfile:
    """Single declared DiT denoise-graph profile admitted by Box.

    Only Ascend NPU (``device_prefix="npu"``) is admitted in this slice; CUDA
    Graph stays interface-only until a later slice qualifies it.
    """

    pipeline_kind: str
    bucket: DitGraphBucket
    vllm_omni_revision: str = PINNED_VLLM_OMNI_REVISION
    device_prefix: str = "npu"
    single_card_only: bool = True
    graph_hook: str = "_denoise_graph_runner"
    key_shapes: tuple[DitGraphKeyShape, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.bucket, DitGraphBucket):
            raise ValueError("bucket must be a DitGraphBucket")
        if not isinstance(self.key_shapes, tuple) or not all(
            isinstance(spec, DitGraphKeyShape) for spec in self.key_shapes
        ):
            raise ValueError("key_shapes must be a tuple of DitGraphKeyShape")
        declared_fields = [spec.field for spec in self.key_shapes]
        if len(set(declared_fields)) != len(declared_fields):
            raise ValueError("key_shapes must not declare the same field twice")
        kind = identifier(self.pipeline_kind)
        if kind in _RUNNER_RELEASE_PIPELINES:
            raise ValueError(
                f"pipeline_kind {kind!r} uses release_captured_graphs() without "
                "_denoise_graph_runner and is not an admitted denoise-graph profile"
            )
        if kind not in DEFAULT_DENOISE_GRAPH_PIPELINES:
            raise ValueError(
                f"pipeline_kind {kind!r} is not in admitted denoise-graph pipelines "
                f"{DEFAULT_DENOISE_GRAPH_PIPELINES}"
            )
        if kind == "wan2_2" and self.bucket.expert is None:
            raise ValueError(
                "wan2_2 single-bucket profile must name expert ('transformer' or 'transformer_2')"
            )
        revision = identifier(self.vllm_omni_revision)
        if revision != PINNED_VLLM_OMNI_REVISION:
            raise ValueError(
                f"DiT graph profile requires pinned vllm-omni revision "
                f"{PINNED_VLLM_OMNI_REVISION!r}, got {revision!r}"
            )
        prefix = identifier(self.device_prefix)
        if prefix != "npu":
            raise ValueError(
                f"DiT graph profile only admits device_prefix='npu' in this slice, got {prefix!r}"
            )
        if self.single_card_only is not True:
            raise ValueError(
                "DiT graph profile only admits single_card_only=True in this slice"
            )
        if self.graph_hook != "_denoise_graph_runner":
            raise ValueError("graph_hook must be '_denoise_graph_runner'")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "pipeline_kind": self.pipeline_kind,
            "bucket": self.bucket.to_dict(),
            "vllm_omni_revision": self.vllm_omni_revision,
            "device_prefix": self.device_prefix,
            "single_card_only": self.single_card_only,
            "graph_hook": self.graph_hook,
        }
        if self.key_shapes:
            data["key_shapes"] = [spec.to_dict() for spec in self.key_shapes]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DitGraphProfile:
        if not isinstance(data, Mapping):
            raise BoxError("invalid_request", "graph profile must be an object")
        try:
            return cls(
                pipeline_kind=data["pipeline_kind"],
                bucket=DitGraphBucket.from_dict(data["bucket"]),
                vllm_omni_revision=data.get("vllm_omni_revision", PINNED_VLLM_OMNI_REVISION),
                device_prefix=data.get("device_prefix", "npu"),
                single_card_only=data.get("single_card_only", True),
                graph_hook=data.get("graph_hook", "_denoise_graph_runner"),
                key_shapes=tuple(
                    DitGraphKeyShape.from_dict(item) for item in data.get("key_shapes", ())
                ),
            )
        except BoxError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise BoxError("invalid_request", f"invalid DitGraphProfile: {exc}") from exc


@runtime_checkable
class DenoiseGraphDeviceOps(Protocol):
    """Device-specific hooks for DiT denoise-graph pool allocation and teardown.

    Ascend implements this over ``torch.npu``; CUDA Graph can plug into the same
    interface later without changing ``DitDenoiseGraphController``.
    """

    device_prefix: str

    def allocate_pool(self, worker: Any) -> object: ...
    def synchronize(self, worker: Any) -> None: ...
    def empty_cache(self, worker: Any) -> None: ...
    def memory_snapshot(self, worker: Any) -> dict[str, int]: ...
    def is_capturing(self, worker: Any) -> bool: ...


class AscendDenoiseGraphOps:
    """Ascend NPU implementation of ``DenoiseGraphDeviceOps`` (injectable for CPU tests)."""

    device_prefix = "npu"

    def __init__(self, backend: Any):
        self.backend = backend

    def allocate_pool(self, worker: Any) -> object:
        with self.backend.device_context(worker):
            return self.backend.npu.graph_pool_handle()

    def synchronize(self, worker: Any) -> None:
        with self.backend.device_context(worker):
            self.backend.synchronize(worker)

    def empty_cache(self, worker: Any) -> None:
        with self.backend.device_context(worker):
            self.backend.npu.empty_cache()

    def memory_snapshot(self, worker: Any) -> dict[str, int]:
        with self.backend.device_context(worker):
            npu = self.backend.npu
            return {
                "allocated": int(npu.memory_allocated(worker.device)),
                "reserved": int(npu.memory_reserved(worker.device)),
            }

    def is_capturing(self, worker: Any) -> bool:
        with self.backend.device_context(worker):
            checker = getattr(self.backend.npu, "is_current_stream_capturing", None)
            return bool(checker()) if callable(checker) else False


@dataclass(frozen=True)
class _BucketDescriptor:
    """Descriptor adapter matching ``GraphReplayGuard``'s ``num_tokens`` attribute."""

    bucket_id: str
    num_tokens: str = field(init=False)
    cg_mode: str = "dit_denoise"

    def __post_init__(self) -> None:
        object.__setattr__(self, "num_tokens", self.bucket_id)


@dataclass(frozen=True)
class DitReplayWitness:
    """Witness for DiT graph execution during one observation window.

    ``state`` separates:
    - ``flag_requested_no_runner`` / ``flag_requested_runner_disabled``: graph execution
      was requested at load time, but no enabled ``_denoise_graph_runner`` exists
      (e.g. ``warn_if_denoise_graph_unsupported``).
    - ``eager_fallback``: an enabled runner exists, but the window recorded eager
      steps without real graph replays (or a non-zero eager fallback).
    - ``graph_replayed``: an enabled runner replayed captured denoise graph(s)
      for the declared bucket on the active fresh pool epoch.
    - ``unverified``: the replays are real, but the key attesting them was bound by a
      caller and proves no bucket evidence, so this bucket cannot be credited with them
      (see ``_caller_bound_key_unverified``).
    - ``no_graph_replay`` / ``no_denoise_window`` / ``pool_drifted``: no replay of the
      enrolled bucket entry, no denoise step in the window, or a pool that changed
      during the window.
    """

    state: str
    passed: bool
    bucket_id: str
    diffusion_use_graph: bool
    runner_present: bool
    runner_enabled: bool
    replays: int
    captures: int
    eager_calls: int
    pool_epoch: int
    pool_id: str | int | list[Any] | None
    code_epoch: int
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "passed": self.passed,
            "bucket_id": self.bucket_id,
            "diffusion_use_graph": self.diffusion_use_graph,
            "runner_present": self.runner_present,
            "runner_enabled": self.runner_enabled,
            "replays": self.replays,
            "captures": self.captures,
            "eager_calls": self.eager_calls,
            "pool_epoch": self.pool_epoch,
            "pool_id": self.pool_id,
            "code_epoch": self.code_epoch,
            "reason": self.reason,
        }


def inspect_denoise_graph_load_state(worker: Any, profile: DitGraphProfile) -> dict[str, Any]:
    """Classify load-time graph readiness so silent no-runner eager runs are never masked."""
    od_config = getattr(worker, "od_config", None)
    requested = bool(getattr(od_config, "diffusion_use_graph", False))
    runner = getattr(worker, "model_runner", None)
    pipeline = getattr(runner, "pipeline", None)
    graph_runner = getattr(pipeline, profile.graph_hook, None) if pipeline is not None else None
    runner_present = graph_runner is not None
    runner_enabled = bool(getattr(graph_runner, "enabled", False)) if runner_present else False
    if not requested:
        state = "graph_disabled"
        reason = "diffusion_use_graph is false"
    elif not runner_present:
        state = "flag_requested_no_runner"
        reason = (
            f"diffusion_use_graph=True but pipeline.{profile.graph_hook} is missing or None "
            "(load-time unsupported/refused runner)"
        )
    elif not runner_enabled:
        state = "flag_requested_runner_disabled"
        reason = f"diffusion_use_graph=True but pipeline.{profile.graph_hook}.enabled is False"
    else:
        state = "runner_ready"
        reason = None
    return {
        "state": state,
        "diffusion_use_graph": requested,
        "runner_present": runner_present,
        "runner_enabled": runner_enabled,
        "reason": reason,
    }


def _upstream_graph_module() -> Any | None:
    return sys.modules.get("vllm_omni.diffusion.graph")


def _runner_entries(graph_runner: Any) -> dict[Any, Any]:
    entries = getattr(graph_runner, "_entries", None)
    if isinstance(entries, Mapping):
        return entries
    graphs = getattr(graph_runner, "graphs", None)
    if isinstance(graphs, Mapping):
        return graphs
    return {}


def _unwrap_sig_value(value: Any) -> Any:
    """Unwrap scalar values from upstream ``cuda_graph.kwargs_signature``."""
    if isinstance(value, tuple):
        if len(value) == 3 and value[0] == "value":
            return value[2]
        if len(value) == 2 and isinstance(value[0], str):
            tag, inner = value
            if tag in {"str", "int", "float", "bool", "literal"}:
                return inner
    return value


def _extract_sig_fields(node: Any, out: dict[str, Any]) -> None:
    """Collect named fields from nested ``kwargs_signature`` dict/tuple structures."""
    if isinstance(node, Mapping):
        for k, v in node.items():
            if isinstance(k, str):
                out[k] = _unwrap_sig_value(v)
            _extract_sig_fields(v, out)
        return
    if not isinstance(node, tuple):
        return
    if (
        len(node) == 2
        and node[0] == "dict"
        and isinstance(node[1], (tuple, list))
    ):
        for pair in node[1]:
            if isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], str):
                k, v = pair
                out[k] = _unwrap_sig_value(v)
                _extract_sig_fields(v, out)
        return
    for item in node:
        _extract_sig_fields(item, out)


def _bucket_dim_prefix(bucket: DitGraphBucket) -> str:
    return f"{bucket.height}x{bucket.width}x{bucket.num_frames}@{bucket.num_inference_steps}"


def _tensor_sig_shape(node: Any) -> tuple[int, ...] | None:
    """Return the shape of an upstream ``kwargs_signature`` tensor node, else ``None``."""
    if (
        isinstance(node, tuple)
        and len(node) >= 2
        and node[0] == "tensor"
        and isinstance(node[1], tuple)
        and node[1]
        and all(type(dim) is int for dim in node[1])
    ):
        return tuple(node[1])
    return None


def _collect_key_tensor_shapes(
    node: Any, field_name: str | None, out: dict[str, list[tuple[int, ...]]]
) -> None:
    """Record every tensor shape in a runner cache key under its nearest named field."""
    if isinstance(node, Mapping):
        for name, value in node.items():
            _collect_key_tensor_shapes(value, name if isinstance(name, str) else field_name, out)
        return
    if not isinstance(node, tuple):
        return
    shape = _tensor_sig_shape(node)
    if shape is not None:
        if field_name is not None:
            out.setdefault(field_name, []).append(shape)
        return
    if len(node) == 2 and node[0] == "dict" and isinstance(node[1], (tuple, list)):
        for pair in node[1]:
            if isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], str):
                _collect_key_tensor_shapes(pair[1], pair[0], out)
        return
    for item in node:
        _collect_key_tensor_shapes(item, field_name, out)


def _observed_key_tensor_shapes(key: Any) -> dict[str, list[tuple[int, ...]]]:
    observed: dict[str, list[tuple[int, ...]]] = {}
    _collect_key_tensor_shapes(key, None, observed)
    return observed


def _key_bucket_dimension_state(key: Any) -> str:
    """Classify the bucket dimensions ``key`` states: ``"complete"``, ``"partial"``, ``"none"``.

    ``"complete"`` means every dimension of the declared bucket is stated, so
    ``_validate_bound_key_expert`` compares the whole bucket against ``profile.bucket``:
    a canonical bucket-ID string, a flat dimension tuple, a ``bucket_id`` field, or all
    four dimension fields. ``"partial"`` means only some of them are stated, which proves
    nothing about the unstated ones. ``"none"`` means the key states no dimension at all.
    """
    if isinstance(key, str):
        return "complete"
    if (
        isinstance(key, tuple)
        and len(key) in (4, 5)
        and all(isinstance(v, int) and not isinstance(v, bool) for v in key[:4])
        and (len(key) == 4 or isinstance(key[4], str))
    ):
        return "complete"
    fields: dict[str, Any] = {}
    _extract_sig_fields(key, fields)
    if "bucket_id" in fields:
        return "complete"
    dims = ("height", "width", "num_frames", "num_inference_steps")
    stated = [name for name in dims if name in fields]
    if len(stated) == len(dims):
        return "complete"
    return "partial" if stated else "none"


def _validate_declared_key_shapes(key: Any, profile: DitGraphProfile) -> None:
    """Refuse a cache key whose observed tensor shapes disagree with ``profile.key_shapes``."""
    observed = _observed_key_tensor_shapes(key)
    for declared in profile.key_shapes:
        shapes = observed.get(declared.field)
        if not shapes:
            raise BoxError(
                "restart_required",
                f"cache key carries no tensor shape for declared field {declared.field!r} "
                f"of bucket {profile.bucket.bucket_id!r}",
            )
        if any(shape != declared.shape for shape in shapes):
            raise BoxError(
                "restart_required",
                f"cache key field {declared.field!r} shapes {shapes} do not match declared "
                f"shape {declared.shape} for bucket {profile.bucket.bucket_id!r}",
            )


def _validate_expected_cache_key_shape(
    key: Any, profile: DitGraphProfile, *, hint: str = ""
) -> None:
    """Refuse an externally supplied expected cache key that does not prove the declared bucket.

    ``DitDenoiseGraphController`` resolves ``expected_cache_key`` by identity, so an
    unprovenanced key captured for another bucket would enroll silently. Such a key must
    therefore carry checkable bucket evidence. Only *complete* bucket dimensions may skip
    the declared shape contract, because ``_validate_bound_key_expert`` then compares every
    dimension against ``profile.bucket``; *partial* dimensions leave the unstated ones
    unproven, so such a key must still satisfy ``profile.key_shapes``. Keys that this
    adapter derived itself are unaffected: ``capture_dit_profile_key`` binds the key a
    capture it performed produced, and ``DitDenoiseGraphController`` binds the key it
    resolved from the live runner.
    """
    state = _key_bucket_dimension_state(key)
    if state == "complete":
        return
    if profile.key_shapes:
        _validate_declared_key_shapes(key, profile)
        return
    raise BoxError(
        "restart_required",
        f"expected cache key does not prove declared bucket {profile.bucket.bucket_id!r} "
        f"(bucket dimensions: {state}); declare profile.key_shapes"
        + (f", or {hint}" if hint else ""),
    )


def _validate_caller_bound_cache_key(key: Any, profile: DitGraphProfile) -> None:
    """Refuse a cache key a caller binds on its own when it cannot prove ``profile.bucket``.

    ``capture_dit_profile_key`` binds the key a capture it performed produced, so that key
    carries its own provenance. A key a caller hands to ``bind_dit_profile_cache_key`` does
    not: whatever it binds becomes ``effective_expected`` on every later
    ``_resolve_profile_entry``, and ``_validate_bound_key_expert`` compares only the fields
    that are present. A key that states *some* bucket dimensions therefore reads as bucket
    evidence while leaving the rest unproven, so it must satisfy
    ``_validate_expected_cache_key_shape``. Complete keys are already compared dimension by
    dimension, and dimension-free keys keep their existing behaviour: real upstream Wan2.2
    and Z-Image ``kwargs_signature`` keys state no bucket dimension at all, and refusing
    them here would withdraw the caller-bound provenance contract the Wan2.2 tests pin.
    """
    if _key_bucket_dimension_state(key) == "partial":
        # The caller is already inside bind_dit_profile_cache_key, so the migration that
        # exists here is capturing the key for the frozen request, not binding it again.
        _validate_expected_cache_key_shape(
            key, profile, hint="capture the key through capture_dit_profile_key"
        )


def _bind_profile_cache_key(
    graph_runner: Any, profile: DitGraphProfile, cache_key: Any, *, source: str
) -> Any:
    """Bind a key, after the presence and expert checks, recording where it came from.

    ``source`` is ``"capture"`` for a key a capture this adapter ran produced,
    ``"controller"`` for a key the controller resolved from the live runner, and
    ``"caller"`` for a key an external caller handed to ``bind_dit_profile_cache_key``.
    Only the first two are trusted to attest a replay for a key that carries no bucket
    evidence of its own; see ``_caller_bound_key_unverified``.
    """
    entries = _runner_entries(graph_runner)
    if cache_key not in entries:
        raise BoxError(
            "restart_required",
            f"cache key {cache_key!r} is not present in pipeline.{profile.graph_hook}",
        )
    _validate_bound_key_expert(cache_key, profile)
    bound = getattr(graph_runner, "_inferrsi_bound_keys", None)
    if not isinstance(bound, dict):
        bound = {}
        setattr(graph_runner, "_inferrsi_bound_keys", bound)
    bucket_id = profile.bucket.bucket_id
    previous_key = bound.get(bucket_id)
    sources = getattr(graph_runner, "_inferrsi_bound_key_sources", None)
    if not isinstance(sources, dict):
        sources = {}
        setattr(graph_runner, "_inferrsi_bound_key_sources", sources)
    if previous_key == cache_key and sources.get(bucket_id) == "caller" and source != "capture":
        # The controller resolved this key from the caller's own binding, so binding it
        # again adds no bucket evidence: provenance is not upgraded by re-binding.
        source = "caller"
    bound[bucket_id] = cache_key
    sources[bucket_id] = source
    return cache_key


def bind_dit_profile_cache_key(
    graph_runner: Any, profile: DitGraphProfile, cache_key: Any
) -> Any:
    """Bind a caller-supplied runner cache key to ``profile`` after verifying bucket and expert.

    Unlike ``capture_dit_profile_key`` this key was not produced by a capture this adapter
    performed, so a key that states only some bucket dimensions must first satisfy
    ``profile.key_shapes``; see ``_validate_caller_bound_cache_key``.
    """
    _validate_caller_bound_cache_key(cache_key, profile)
    return _bind_profile_cache_key(graph_runner, profile, cache_key, source="caller")


def _key_matches_profile(
    key: Any, profile: DitGraphProfile, *, expected_cache_key: Any = None
) -> bool:
    """Return True when a runner cache key matches the declared bucket and expert."""
    if expected_cache_key is not None:
        return key == expected_cache_key
    bucket = profile.bucket
    if isinstance(key, str):
        # Canonical string keys must match the full declared bucket ID (dimensions + expert).
        return key == bucket.bucket_id
    if not isinstance(key, tuple):
        return False

    expected_dims = (
        bucket.height,
        bucket.width,
        bucket.num_frames,
        bucket.num_inference_steps,
    )
    expected_flat = (
        (*expected_dims, bucket.expert) if bucket.expert is not None else expected_dims
    )
    if key == expected_flat:
        return True

    # Upstream GraphedForward.__call__ key: (kwargs_signature(variant), kwargs_signature(kwargs)).
    fields: dict[str, Any] = {}
    _extract_sig_fields(key, fields)
    if not fields:
        return False

    if bucket.expert is not None:
        component = fields.get("component", fields.get("expert"))
        if component != bucket.expert:
            return False

    if "bucket_id" in fields:
        return fields["bucket_id"] == bucket.bucket_id

    dim_specs = (
        ("height", bucket.height),
        ("width", bucket.width),
        ("num_frames", bucket.num_frames),
        ("num_inference_steps", bucket.num_inference_steps),
    )
    present_dims = 0
    for name, expected in dim_specs:
        if name in fields:
            if fields[name] != expected:
                return False
            present_dims += 1
    if present_dims == len(dim_specs):
        return True

    # Allow variant element to carry the canonical dimension prefix or dimension tuple.
    variant = _unwrap_sig_value(key[0]) if key else None
    if variant in (_bucket_dim_prefix(bucket), bucket.bucket_id, expected_dims):
        return True
    return False


def _validate_bound_key_expert(key: Any, profile: DitGraphProfile) -> None:
    """Refuse a bound cache key whose dimensions or expert disagree with ``profile.bucket``."""
    bucket = profile.bucket
    expert = bucket.expert
    expected_dims = (
        bucket.height,
        bucket.width,
        bucket.num_frames,
        bucket.num_inference_steps,
    )
    expected_flat = (*expected_dims, expert) if expert is not None else expected_dims
    if isinstance(key, str):
        if key != bucket.bucket_id:
            raise BoxError(
                "restart_required",
                f"bound cache key {key!r} does not match declared bucket {bucket.bucket_id!r}",
            )
        return
    if (
        isinstance(key, tuple)
        and len(key) in (4, 5)
        and all(isinstance(v, int) and not isinstance(v, bool) for v in key[:4])
        and (len(key) == 4 or isinstance(key[4], str))
    ):
        if key != expected_flat:
            raise BoxError(
                "restart_required",
                f"bound flat cache key {key!r} does not match declared bucket {expected_flat!r}",
            )
        return
    fields: dict[str, Any] = {}
    _extract_sig_fields(key, fields)
    if expert is not None:
        component = fields.get("component", fields.get("expert"))
        if component != expert:
            raise BoxError(
                "restart_required",
                f"bound cache key component {component!r} does not match "
                f"declared expert {expert!r}",
            )
    if "bucket_id" in fields and fields["bucket_id"] != bucket.bucket_id:
        raise BoxError(
            "restart_required",
            f"bound cache key bucket_id {fields['bucket_id']!r} does not match "
            f"declared bucket {bucket.bucket_id!r}",
        )
    for name, expected_val in (
        ("height", bucket.height),
        ("width", bucket.width),
        ("num_frames", bucket.num_frames),
        ("num_inference_steps", bucket.num_inference_steps),
    ):
        if name in fields and fields[name] != expected_val:
            raise BoxError(
                "restart_required",
                f"bound cache key {name}={fields[name]!r} does not match "
                f"declared bucket {name}={expected_val!r}",
            )


def capture_dit_profile_key(
    worker: Any,
    profile: DitGraphProfile,
    capture_fn: Callable[[Any, DitGraphProfile], Any],
) -> Any:
    """Run ``capture_fn`` for the frozen request and bind the single newly captured cache key."""
    load_state = inspect_denoise_graph_load_state(worker, profile)
    if load_state["state"] != "runner_ready":
        raise BoxError("restart_required", load_state["reason"])
    graph_runner = getattr(worker.model_runner.pipeline, profile.graph_hook)
    before_keys = list(_runner_entries(graph_runner).keys())
    returned = capture_fn(worker, profile)
    after_keys = list(_runner_entries(graph_runner).keys())
    added = [k for k in after_keys if k not in before_keys]
    if returned is not None and returned in _runner_entries(graph_runner):
        chosen = returned
    elif len(added) == 1:
        chosen = added[0]
    else:
        raise BoxError(
            "restart_required",
            f"capture for bucket {profile.bucket.bucket_id!r} must produce one identifiable "
            f"cache key (added={len(added)})",
        )
    # The key came from a capture this adapter ran for the declared frozen request, so it
    # needs no further bucket proof: bind it through the trusted binder.
    return _bind_profile_cache_key(graph_runner, profile, chosen, source="capture")


def _bound_cache_key(graph_runner: Any, profile: DitGraphProfile) -> Any | None:
    bound = getattr(graph_runner, "_inferrsi_bound_keys", None)
    if isinstance(bound, Mapping):
        return bound.get(profile.bucket.bucket_id)
    return None


def _bound_key_source(graph_runner: Any, profile: DitGraphProfile) -> str | None:
    sources = getattr(graph_runner, "_inferrsi_bound_key_sources", None)
    if isinstance(sources, Mapping):
        source = sources.get(profile.bucket.bucket_id)
        if isinstance(source, str):
            return source
    return None


def _caller_bound_key_unverified(
    graph_runner: Any, profile: DitGraphProfile, cache_key: Any
) -> str | None:
    """Return why a caller-bound key cannot attest a replay, or ``None`` when it can.

    A key bound through ``bind_dit_profile_cache_key`` was not produced by a capture this
    adapter ran, so it proves the bucket only when it states every bucket dimension or
    satisfies ``profile.key_shapes``. A caller-bound key that proves neither still binds —
    that keeps read and diagnostic callers working — but it may not manufacture a
    ``graph_replayed`` witness: otherwise an external caller could attest a graph it never
    captured under this profile's bucket id.
    """
    if _bound_key_source(graph_runner, profile) != "caller":
        return None
    if cache_key != _bound_cache_key(graph_runner, profile):
        return None
    dimension_state = _key_bucket_dimension_state(cache_key)
    if dimension_state == "complete":
        return None
    if profile.key_shapes:
        try:
            _validate_declared_key_shapes(cache_key, profile)
        except BoxError:
            pass
        else:
            return None
    return (
        "cache key was bound by a caller and proves no bucket evidence "
        f"(bucket dimensions: {dimension_state}); a capture-established "
        "binding is required to attest a replay: declare profile.key_shapes, or capture the "
        "key through capture_dit_profile_key"
    )


def _resolve_profile_entry(
    graph_runner: Any,
    profile: DitGraphProfile,
    *,
    expected_cache_key: Any = None,
) -> tuple[Any, Any, object]:
    """Find the single captured graph entry matching ``profile.bucket``; fail closed otherwise."""
    effective_expected = (
        expected_cache_key
        if expected_cache_key is not None
        else _bound_cache_key(graph_runner, profile)
    )
    if effective_expected is not None:
        _validate_bound_key_expert(effective_expected, profile)
    entries = _runner_entries(graph_runner)
    matches: list[tuple[Any, Any, object]] = []
    for key, entry in entries.items():
        if not _key_matches_profile(key, profile, expected_cache_key=effective_expected):
            continue
        graph = getattr(entry, "graph", entry)
        if graph is not None:
            matches.append((key, entry, graph))
    if not matches:
        raise BoxError(
            "restart_required",
            f"pipeline.{profile.graph_hook} has no captured denoise graph matching "
            f"bucket {profile.bucket.bucket_id!r} (present keys: {list(entries)})",
        )
    if len(matches) > 1:
        raise BoxError(
            "restart_required",
            f"pipeline.{profile.graph_hook} has ambiguous entries for bucket "
            f"{profile.bucket.bucket_id!r}: {[k for k, _, _ in matches]}",
        )
    return matches[0]


class _GuardedGraphProxy:
    """Proxy wrapping a read-only (e.g. pybind) graph handle so replay goes through the guard."""

    def __init__(self, graph: object, guarded_replay: Callable[[], Any]):
        self._inferrsi_wrapped_graph = graph
        self._inferrsi_guarded = True
        self._guarded_replay = guarded_replay

    def replay(self) -> Any:
        return self._guarded_replay()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inferrsi_wrapped_graph, name)


def _runner_graphs(graph_runner: Any) -> list[object]:
    collected: list[object] = []
    for entry in _runner_entries(graph_runner).values():
        graph = getattr(entry, "graph", entry)
        if graph is not None:
            collected.append(graph)
    return collected


def _runner_pool(graph_runner: Any) -> object | None:
    if hasattr(graph_runner, "_pool"):
        return graph_runner._pool
    return getattr(graph_runner, "pool", None)


def _set_runner_pool(graph_runner: Any, pool: object | None) -> None:
    if hasattr(graph_runner, "_pool"):
        graph_runner._pool = pool
    elif hasattr(graph_runner, "pool"):
        graph_runner.pool = pool
    else:
        graph_runner._pool = pool


def _reset_graph_objects(graphs: Iterable[object]) -> int:
    pending = list(graphs)
    count = len(pending)
    while pending:
        graph = pending.pop()
        for attr in ("tasks", "provider_sizes", "capture_resources"):
            container = getattr(graph, attr, None)
            clear = getattr(container, "clear", None)
            if callable(clear):
                clear()
            container = clear = None
        reset = getattr(graph, "reset", None)
        if callable(reset):
            reset()
        graph = reset = None
    return count


def _pool_fingerprint(pool: object | None) -> Any | None:
    """Return a stable, non-reusable identity token for a graph pool handle.

    Real PyTorch/torch_npu ``graph_pool_handle()`` returns a ``(device_id, pool_id)``
    tuple whose value stays unique across the process even after Python frees the
    prior tuple object (whereas ``id(pool)`` can be recycled by CPython's allocator
    after ``gc.collect()``). For plain test/stub objects that expose ``pool_id`` or
    are custom handles, fall back cleanly to their explicit attribute or ``id()``.
    """
    if pool is None:
        return None
    if isinstance(pool, (tuple, int, str)):
        return pool
    explicit = getattr(pool, "pool_id", None)
    if explicit is not None:
        return explicit
    return id(pool)


def _pool_token_json(token: Any | None) -> str | int | list[Any] | None:
    if token is None:
        return None
    if isinstance(token, (tuple, list)):
        return list(token)
    if isinstance(token, (int, str)):
        return token
    return repr(token)


def _drop_runner_graphs_and_pool(
    graph_runner: Any,
    *,
    od_config: Any,
    reason: str,
    use_upstream_invalidation: bool = True,
) -> tuple[list[object], object | None, str]:
    """Release captured denoise graphs via the real upstream surface and drop the pool handle.

    ``GraphedForward.clear()`` at pinned ``vllm-omni`` ``06a28821`` clears ``_entries``
    without clearing ``_pool``. Under ``#1173`` (unconditional fresh pool, never
    ``reuse_graph_pool``), Box explicitly clears the pool reference after invoking
    the upstream release surface so the next capture always binds a fresh pool.
    """
    prior_graphs = _runner_graphs(graph_runner)
    prior_pool = _runner_pool(graph_runner)
    surface = "runner.clear"

    upstream = _upstream_graph_module() if use_upstream_invalidation else None
    if upstream is not None:
        release_after = getattr(upstream, "release_denoise_graphs_after_denoise", None)
        invalidate = getattr(upstream, "invalidate_denoise_graphs", None)
        runners = getattr(upstream, "_RUNNERS", None)
        in_registry = runners is not None and any(item is graph_runner for item in tuple(runners))
        if (
            callable(release_after)
            and bool(getattr(od_config, "diffusion_graph_release_after_denoise", False))
            and getattr(graph_runner, "num_graphs", len(prior_graphs)) > 0
        ):
            release_after(od_config, graph_runner)
            surface = "release_denoise_graphs_after_denoise"
        elif callable(invalidate) and in_registry:
            invalidate(reason)
            surface = "invalidate_denoise_graphs"
        elif callable(getattr(graph_runner, "clear", None)):
            graph_runner.clear()
        else:
            _runner_entries(graph_runner).clear()
    elif callable(getattr(graph_runner, "clear", None)):
        graph_runner.clear()
    else:
        _runner_entries(graph_runner).clear()

    if _runner_entries(graph_runner):
        _runner_entries(graph_runner).clear()
    _set_runner_pool(graph_runner, None)
    return prior_graphs, prior_pool, surface


@dataclass(frozen=True)
class DitReplayWindowStart:
    """Counters captured when an observation window is armed."""

    replays: int
    captures: int
    eager_calls: int
    guard_replays: int
    pool_epoch: int
    pool_id: Any | None
    code_epoch: int
    guard_id: int | None = None


class DitDenoiseGraphController:
    """Own selective DiT denoise-graph release, fresh-pool recapture, rollback, and witness.

    Lifecycle invariants:
    - ``prepare()`` never drops or mutates the live captured graph or its pool.
    - Every recapture tears down the old graph(s) and old pool unconditionally
      (``#1173`` — ``reuse_graph_pool`` is refused) before allocating a fresh pool.
    - Discarded graph references are released immediately during teardown rather
      than deferred until ``group_finalize`` (no ``#1117`` regression).
    - On recapture failure after teardown, rollback either restores the previous
      code binding and proves fresh-pool recapture + replay, or fails closed
      with ``in_doubt`` / ``restart_required`` instead of claiming a torn-down
      pool was restored.
    """

    def __init__(
        self,
        worker: Any,
        profile: DitGraphProfile,
        device_ops: DenoiseGraphDeviceOps,
        *,
        recapture_bucket: Callable[[Any, DitGraphProfile], Any] | None = None,
        verify_replay: Callable[[Any, DitGraphProfile], Any] | None = None,
        expected_cache_key: Any = None,
        allow_reuse_graph_pool: Any = None,
    ):
        if allow_reuse_graph_pool is not None:
            raise BoxError(
                "invalid_request",
                "reuse_graph_pool is not supported; DiT graph recapture always allocates a "
                "fresh pool",
            )
        if device_ops.device_prefix != profile.device_prefix:
            raise BoxError(
                "restart_required",
                f"DiT graph device_ops prefix {device_ops.device_prefix!r} != profile "
                f"{profile.device_prefix!r}",
            )
        if not callable(recapture_bucket) or not callable(verify_replay):
            raise BoxError(
                "restart_required",
                "DiT graph profile requires both recapture_bucket and verify_replay callbacks",
            )
        if expected_cache_key is not None:
            # Validate before touching the runner: a refused key must leave no enrollment
            # side effects (no bound key, no replay guard, no stamped graph).
            _validate_expected_cache_key_shape(expected_cache_key, profile)
        self.worker = worker
        self.profile = profile
        self.device_ops = device_ops
        self._recapture_bucket = recapture_bucket
        self._verify_replay = verify_replay
        self._expected_cache_key = expected_cache_key
        self.descriptor = _BucketDescriptor(profile.bucket.bucket_id)
        self.guard = GraphReplayGuard()
        self.pool_epoch = 0
        self._retired_pool_ids: set[Any] = set()
        self._active_pool: object | None = None
        self._active_pool_id: Any | None = None
        self._active_key: Any | None = None
        self._active_graph: object | None = None
        self._torn_down = False
        self._attached_runner: Any = None

        load_state = inspect_denoise_graph_load_state(worker, profile)
        if load_state["state"] != "runner_ready":
            raise BoxError("restart_required", load_state["reason"])
        self.graph_runner = getattr(worker.model_runner.pipeline, profile.graph_hook)
        self._enroll_live_runner()

    @property
    def active_pool_id(self) -> str | int | list[Any] | None:
        return _pool_token_json(self._active_pool_id)

    @property
    def retired_pool_ids(self) -> frozenset[Any]:
        return frozenset(self._retired_pool_ids)

    @property
    def torn_down(self) -> bool:
        return self._torn_down

    def _enroll_live_runner(self) -> None:
        key, entry, graph = _resolve_profile_entry(
            self.graph_runner,
            self.profile,
            expected_cache_key=self._expected_cache_key,
        )
        pool = _runner_pool(self.graph_runner)
        if pool is None:
            raise BoxError(
                "restart_required",
                f"pipeline.{self.profile.graph_hook} has no live graph pool handle",
            )
        self._active_pool = pool
        self._active_pool_id = _pool_fingerprint(pool)
        self._active_key = key
        self._expected_cache_key = key
        # The key was resolved from the live runner by this adapter (and any caller-supplied
        # key already passed the constructor gate), so bind it through the trusted binder.
        _bind_profile_cache_key(self.graph_runner, self.profile, key, source="controller")
        self._active_graph = self._install_entry_replay_wrapper(self.graph_runner, entry, graph)
        self.guard.stamp(self.descriptor.cg_mode, self.descriptor, self._active_graph)
        self._attached_runner = self.graph_runner
        self._register_runner_guard(self.graph_runner)

    def _register_runner_guard(self, runner: Any) -> None:
        guards = getattr(runner, "_inferrsi_dit_guards", None)
        if not isinstance(guards, dict):
            try:
                guards = {}
                setattr(runner, "_inferrsi_dit_guards", guards)
            except Exception:
                return
        guards[self.profile.bucket.bucket_id] = self.guard

    def _install_entry_replay_wrapper(self, runner: Any, entry: Any, graph: object) -> object:
        if getattr(graph, "_inferrsi_guarded", False):
            return graph
        replay_fn = getattr(graph, "replay", None)
        if not callable(replay_fn):
            raise BoxError(
                "restart_required",
                "enrolled DiT denoise graph handle has no callable replay() method",
            )
        # Stamp target is either the graph itself (writable) or the proxy (read-only/pybind).
        target_ref: list[object] = [graph]

        def _guarded_replay(_orig=replay_fn, _runner=runner):
            if _runner_pool(_runner) is not self._active_pool:
                raise StaleGraphReplayError(
                    "DiT denoise graph pool changed or was torn down before replay"
                )
            return self.guard.replay(
                self.descriptor.cg_mode,
                self.descriptor,
                target_ref[0],
                _orig,
            )

        try:
            graph.replay = _guarded_replay
            graph._inferrsi_guarded = True
            return graph
        except (AttributeError, TypeError):
            proxy = _GuardedGraphProxy(graph, _guarded_replay)
            target_ref[0] = proxy
            if entry is not graph and hasattr(entry, "graph"):
                try:
                    entry.graph = proxy
                    return proxy
                except (AttributeError, TypeError) as exc:
                    raise BoxError(
                        "restart_required",
                        f"cannot attach replay guard to read-only DiT graph entry: {exc}",
                    ) from exc
            raise BoxError(
                "restart_required",
                "cannot attach replay guard to read-only DiT graph handle without entry wrapper",
            ) from None

    def verify_runtime(self) -> None:
        """Fail closed if the enrolled runner, pool, or process-wide registry drifted."""
        load_state = inspect_denoise_graph_load_state(self.worker, self.profile)
        if load_state["state"] != "runner_ready":
            raise BoxError("in_doubt", load_state["reason"])
        pipeline = self.worker.model_runner.pipeline
        current_runner = getattr(pipeline, self.profile.graph_hook, None)
        if current_runner is not self.graph_runner:
            raise BoxError("in_doubt", f"pipeline.{self.profile.graph_hook} instance changed")
        upstream = _upstream_graph_module()
        if upstream is not None:
            for item in tuple(getattr(upstream, "_RUNNERS", ()) or ()):
                if item is not self.graph_runner and getattr(item, "num_graphs", 0):
                    raise BoxError(
                        "restart_required",
                        "unmanaged denoise graph runner holds active captured graphs in _RUNNERS",
                    )
        if self._torn_down:
            raise BoxError(
                "in_doubt", "DiT denoise graph controller is torn down without recapture"
            )
        current_pool = _runner_pool(self.graph_runner)
        if current_pool is None or current_pool is not self._active_pool:
            raise BoxError("in_doubt", "DiT denoise graph pool drifted from enrolled pool")
        if _pool_fingerprint(current_pool) in self._retired_pool_ids:
            raise BoxError("in_doubt", "DiT denoise graph reused a retired graph pool")
        try:
            key, _entry, graph = _resolve_profile_entry(
                self.graph_runner,
                self.profile,
                expected_cache_key=self._expected_cache_key,
            )
        except BoxError as exc:
            raise BoxError("in_doubt", str(exc)) from exc
        if key != self._active_key or graph is not self._active_graph:
            raise BoxError("in_doubt", "DiT denoise captured graph drifted from enrolled handle")
        self.guard.check_before_replay(
            self.descriptor.cg_mode, self.descriptor, self._active_graph
        )

    def prepare(self) -> dict[str, Any]:
        """Validate readiness without mutating or releasing live captured graphs."""
        self.verify_runtime()
        return {
            "bucket_id": self.profile.bucket.bucket_id,
            "pipeline_kind": self.profile.pipeline_kind,
            "live_pool_id": self.active_pool_id,
            "live_graphs": len(_runner_graphs(self.graph_runner)),
            "pool_epoch": self.pool_epoch,
        }

    def _teardown_active(self, *, reason: str) -> dict[str, Any]:
        self.device_ops.synchronize(self.worker)
        mem_before = self.device_ops.memory_snapshot(self.worker)
        self.guard.advance({self.descriptor.cg_mode})
        prior_graphs, prior_pool, surface = _drop_runner_graphs_and_pool(
            self.graph_runner,
            od_config=getattr(self.worker, "od_config", None),
            reason=reason,
        )
        if prior_pool is not None:
            self._retired_pool_ids.add(_pool_fingerprint(prior_pool))
        self._active_pool = None
        self._active_pool_id = None
        self._active_key = None
        self._active_graph = None
        self._torn_down = True
        freed_count = _reset_graph_objects(prior_graphs)
        prior_graphs.clear()
        prior_pool = None
        gc.collect()
        self.device_ops.empty_cache(self.worker)
        self.device_ops.synchronize(self.worker)
        mem_after = self.device_ops.memory_snapshot(self.worker)
        return {
            "release_surface": surface,
            "freed_graphs_count": freed_count,
            "teardown_memory_before": mem_before,
            "teardown_memory_after": mem_after,
            "deferred_release_count": 0,
        }

    def _recapture_on_fresh_pool(
        self,
        *,
        targets: tuple[str, ...],
        reason: str,
        old_pool_id: Any | None,
    ) -> dict[str, Any]:
        if self._recapture_bucket is None:
            raise BoxError("rebuild_failed", "no DiT bucket recapture hook is configured")
        fresh_pool = self.device_ops.allocate_pool(self.worker)
        if fresh_pool is None:
            raise BoxError("rebuild_failed", "device_ops.allocate_pool returned None")
        fresh_pool_id = _pool_fingerprint(fresh_pool)
        if fresh_pool_id == old_pool_id or fresh_pool_id in self._retired_pool_ids:
            raise BoxError(
                "in_doubt",
                "fresh-pool allocation reused a retired or contaminated graph pool",
            )
        _set_runner_pool(self.graph_runner, fresh_pool)
        mem_before = self.device_ops.memory_snapshot(self.worker)
        before_capture = capture_snapshot(targets)
        before_recorded = capture_snapshot(targets, recorded=True)
        try:
            with capture_scope(lambda: self.device_ops.is_capturing(self.worker)):
                self._recapture_bucket(self.worker, self.profile)
            self.device_ops.synchronize(self.worker)
        except BoxError:
            raise
        except Exception as exc:
            raise BoxError("rebuild_failed", f"DiT denoise graph recapture failed: {exc}") from exc

        after_capture = capture_snapshot(targets)
        after_recorded = capture_snapshot(targets, recorded=True)
        capture_calls = {key: after_capture[key] - before_capture[key] for key in targets}
        recorded_calls = {key: after_recorded[key] - before_recorded[key] for key in targets}
        entered = tuple(key for key in targets if recorded_calls[key] > 0)

        # Ensure the runner actually bound the newly allocated fresh pool and did not reuse old one.
        bound_pool = _runner_pool(self.graph_runner)
        bound_pool_id = _pool_fingerprint(bound_pool)
        if bound_pool is not fresh_pool:
            if (
                bound_pool is None
                or bound_pool_id == old_pool_id
                or bound_pool_id in self._retired_pool_ids
            ):
                raise BoxError(
                    "in_doubt",
                    "DiT graph recapture bound a contaminated or retired pool instead of the "
                    "fresh pool",
                )
            fresh_pool = bound_pool
            fresh_pool_id = bound_pool_id

        try:
            new_key, new_entry, new_graph = _resolve_profile_entry(
                self.graph_runner,
                self.profile,
                expected_cache_key=self._expected_cache_key,
            )
        except BoxError as exc:
            raise BoxError("rebuild_failed", str(exc)) from exc
        self.pool_epoch += 1
        self._active_pool = fresh_pool
        self._active_pool_id = fresh_pool_id
        self._active_key = new_key
        # The teardown above force-cleared every runner entry, so the only captured graph this
        # resolve can find was produced by the recapture hook just run for this profile: the key
        # now carries this adapter's own capture evidence and may attest, even when it started as
        # a caller binding. Binding it as "controller" would keep a caller-bound key unverified
        # and fail the verification window below.
        _bind_profile_cache_key(
            self.graph_runner, self.profile, new_key, source="capture"
        )
        self._active_graph = self._install_entry_replay_wrapper(
            self.graph_runner, new_entry, new_graph
        )
        self._torn_down = False
        self.guard.stamp(self.descriptor.cg_mode, self.descriptor, self._active_graph, entered)
        mem_after = self.device_ops.memory_snapshot(self.worker)

        replay_proof: dict[str, Any] | None = None
        if self._verify_replay is not None:
            window = self.begin_replay_window()
            try:
                self._verify_replay(self.worker, self.profile)
                self.device_ops.synchronize(self.worker)
            except Exception as exc:
                raise BoxError(
                    "rebuild_failed", f"DiT replay verification after recapture failed: {exc}"
                ) from exc
            witness = self.finish_replay_window(window)
            replay_proof = witness.to_dict()
            if not witness.passed:
                raise BoxError(
                    "rebuild_failed",
                    f"DiT recapture replay verification failed ({witness.state}): {witness.reason}",
                )

        return {
            "bucket_id": self.profile.bucket.bucket_id,
            "pipeline_kind": self.profile.pipeline_kind,
            "reason": reason,
            "old_pool_id": _pool_token_json(old_pool_id),
            "new_pool_id": _pool_token_json(fresh_pool_id),
            "fresh_pool_allocated": old_pool_id != fresh_pool_id,
            "pool_epoch": self.pool_epoch,
            "code_epoch": self.guard.code_epoch,
            "capture_calls": capture_calls,
            "recorded_capture_calls": recorded_calls,
            "memory_before": mem_before,
            "memory_after": mem_after,
            "replay_verification": replay_proof,
        }

    def release_and_recapture(
        self,
        *,
        targets: tuple[str, ...],
        swap_code: Callable[[], Any],
        reason: str = "box_install",
    ) -> tuple[Any, dict[str, Any]]:
        """Execute the ordered DiT lifecycle: teardown -> swap -> fresh-pool recapture.

        Teardown happens unconditionally before swapping and recapturing on a
        fresh pool so old graph references are freed immediately (no ``#1117``
        deferral) and old pools are never reused (``#1173``).
        """
        old_pool_id = self._active_pool_id
        teardown = self._teardown_active(reason=reason)
        swap_result = swap_code()
        recapture = self._recapture_on_fresh_pool(
            targets=targets, reason=reason, old_pool_id=old_pool_id
        )
        return swap_result, {**teardown, **recapture}

    def rollback_after_teardown(
        self,
        *,
        targets: tuple[str, ...],
        restore_code: Callable[[], Any],
        reason: str = "box_rollback",
    ) -> tuple[Any, dict[str, Any]]:
        """Restore previous code binding and recapture on a fresh pool, or fail closed.

        Never claims a torn-down pool was restored: if fresh-pool recapture or
        replay verification fails, tears down any partial state and raises
        ``BoxError("in_doubt", ...)`` so the worker is isolated and respawned.
        """
        old_pool_id = self._active_pool_id
        teardown = self._teardown_active(reason=reason)
        restored = restore_code()
        try:
            recapture = self._recapture_on_fresh_pool(
                targets=targets, reason=reason, old_pool_id=old_pool_id
            )
        except BoxError as exc:
            # Clean any partial graph/pool state and isolate rather than claiming restoration.
            try:
                self._teardown_active(reason=f"{reason}_unrecoverable")
            except BaseException:
                self._torn_down = True
            raise BoxError(
                "in_doubt",
                f"DiT rollback could not recapture restored binding on a fresh pool: {exc}",
            ) from exc
        return restored, {**teardown, **recapture, "rollback_fresh_pool_recaptured": True}

    def finalize(self) -> dict[str, Any]:
        """Confirm no discarded graph references were deferred to ``group_finalize`` (#1117)."""
        return {"deferred_release_count": 0, "pool_epoch": self.pool_epoch}

    def begin_replay_window(self) -> DitReplayWindowStart:
        return DitReplayWindowStart(
            replays=int(getattr(self.graph_runner, "replays", 0)),
            captures=int(getattr(self.graph_runner, "captures", 0)),
            eager_calls=int(getattr(self.graph_runner, "eager_calls", 0)),
            guard_replays=int(self.guard.replay_buckets.get(self.profile.bucket.bucket_id, 0)),
            pool_epoch=self.pool_epoch,
            pool_id=self._active_pool_id,
            code_epoch=self.guard.code_epoch,
            guard_id=id(self.guard),
        )

    def finish_replay_window(
        self,
        start: DitReplayWindowStart,
        *,
        require_replay: bool = True,
    ) -> DitReplayWitness:
        load_state = inspect_denoise_graph_load_state(self.worker, self.profile)
        if load_state["state"] == "flag_requested_no_runner":
            return DitReplayWitness(
                state="flag_requested_no_runner",
                passed=False,
                bucket_id=self.profile.bucket.bucket_id,
                diffusion_use_graph=load_state["diffusion_use_graph"],
                runner_present=False,
                runner_enabled=False,
                replays=0,
                captures=0,
                eager_calls=0,
                pool_epoch=self.pool_epoch,
                pool_id=self.active_pool_id,
                code_epoch=self.guard.code_epoch,
                reason=load_state["reason"],
            )
        if load_state["state"] != "runner_ready":
            return DitReplayWitness(
                state=load_state["state"],
                passed=False,
                bucket_id=self.profile.bucket.bucket_id,
                diffusion_use_graph=load_state["diffusion_use_graph"],
                runner_present=load_state["runner_present"],
                runner_enabled=load_state["runner_enabled"],
                replays=0,
                captures=0,
                eager_calls=0,
                pool_epoch=self.pool_epoch,
                pool_id=self.active_pool_id,
                code_epoch=self.guard.code_epoch,
                reason=load_state["reason"],
            )

        captures = int(getattr(self.graph_runner, "captures", 0)) - start.captures
        eager_calls = int(getattr(self.graph_runner, "eager_calls", 0)) - start.eager_calls
        guard_replays = (
            int(self.guard.replay_buckets.get(self.profile.bucket.bucket_id, 0))
            - start.guard_replays
        )
        # Only replays of the enrolled bucket/expert entry count as verified replays;
        # runner.replays spans all cached keys (e.g. the other Wan2.2 expert).
        effective_replays = guard_replays

        if self._active_pool_id != start.pool_id or self.pool_epoch != start.pool_epoch:
            return DitReplayWitness(
                state="pool_drifted",
                passed=False,
                bucket_id=self.profile.bucket.bucket_id,
                diffusion_use_graph=True,
                runner_present=True,
                runner_enabled=True,
                replays=effective_replays,
                captures=captures,
                eager_calls=eager_calls,
                pool_epoch=self.pool_epoch,
                pool_id=self.active_pool_id,
                code_epoch=self.guard.code_epoch,
                reason="DiT graph pool changed during observation window",
            )
        if eager_calls > 0 and effective_replays <= 0:
            return DitReplayWitness(
                state="eager_fallback",
                passed=False,
                bucket_id=self.profile.bucket.bucket_id,
                diffusion_use_graph=True,
                runner_present=True,
                runner_enabled=True,
                replays=effective_replays,
                captures=captures,
                eager_calls=eager_calls,
                pool_epoch=self.pool_epoch,
                pool_id=self.active_pool_id,
                code_epoch=self.guard.code_epoch,
                reason="denoise steps fell back to eager execution without graph replay",
            )
        if effective_replays <= 0:
            if require_replay:
                return DitReplayWitness(
                    state="no_graph_replay",
                    passed=False,
                    bucket_id=self.profile.bucket.bucket_id,
                    diffusion_use_graph=True,
                    runner_present=True,
                    runner_enabled=True,
                    replays=effective_replays,
                    captures=captures,
                    eager_calls=eager_calls,
                    pool_epoch=self.pool_epoch,
                    pool_id=self.active_pool_id,
                    code_epoch=self.guard.code_epoch,
                    reason="observation window recorded zero denoise graph replays",
                )
            return DitReplayWitness(
                state="no_denoise_window",
                passed=False,
                bucket_id=self.profile.bucket.bucket_id,
                diffusion_use_graph=True,
                runner_present=True,
                runner_enabled=True,
                replays=effective_replays,
                captures=captures,
                eager_calls=eager_calls,
                pool_epoch=self.pool_epoch,
                pool_id=self.active_pool_id,
                code_epoch=self.guard.code_epoch,
                reason="control window executed no denoise steps; no drift observed",
            )
        if eager_calls > 0:
            return DitReplayWitness(
                state="eager_fallback",
                passed=False,
                bucket_id=self.profile.bucket.bucket_id,
                diffusion_use_graph=True,
                runner_present=True,
                runner_enabled=True,
                replays=effective_replays,
                captures=captures,
                eager_calls=eager_calls,
                pool_epoch=self.pool_epoch,
                pool_id=self.active_pool_id,
                code_epoch=self.guard.code_epoch,
                reason="mixed eager fallback occurred alongside graph replay",
            )
        # The replays are real, but the key attesting them must still prove this bucket.
        # Enrollment keeps a caller binding ``caller``, so a caller-supplied dimension-free
        # key may not be credited here any more than in the stateless witness.
        unverified_reason = (
            _caller_bound_key_unverified(self.graph_runner, self.profile, self._active_key)
            if self._active_key is not None
            else None
        )
        if unverified_reason is not None:
            return DitReplayWitness(
                state="unverified",
                passed=False,
                bucket_id=self.profile.bucket.bucket_id,
                diffusion_use_graph=True,
                runner_present=True,
                runner_enabled=True,
                replays=effective_replays,
                captures=captures,
                eager_calls=eager_calls,
                pool_epoch=self.pool_epoch,
                pool_id=self.active_pool_id,
                code_epoch=self.guard.code_epoch,
                reason=unverified_reason,
            )
        return DitReplayWitness(
            state="graph_replayed",
            passed=True,
            bucket_id=self.profile.bucket.bucket_id,
            diffusion_use_graph=True,
            runner_present=True,
            runner_enabled=True,
            replays=effective_replays,
            captures=captures,
            eager_calls=eager_calls,
            pool_epoch=self.pool_epoch,
            pool_id=self.active_pool_id,
            code_epoch=self.guard.code_epoch,
            reason=None,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "bucket_id": self.profile.bucket.bucket_id,
            "pipeline_kind": self.profile.pipeline_kind,
            "vllm_omni_revision": self.profile.vllm_omni_revision,
            "device_prefix": self.profile.device_prefix,
            "pool_epoch": self.pool_epoch,
            "pool_id": self.active_pool_id,
            "code_epoch": self.guard.code_epoch,
            "num_graphs": len(_runner_graphs(self.graph_runner)),
            "torn_down": self._torn_down,
        }


def evaluate_dit_replay_witness(
    worker: Any,
    profile: DitGraphProfile,
    *,
    before: Mapping[str, Any] | DitReplayWindowStart | None = None,
    require_replay: bool = True,
    expected_cache_key: Any = None,
) -> DitReplayWitness:
    """Stateless evaluator that requires per-entry replay attribution (never runner-wide deltas)."""
    load_state = inspect_denoise_graph_load_state(worker, profile)
    if load_state["state"] != "runner_ready":
        return DitReplayWitness(
            state=load_state["state"],
            passed=False,
            bucket_id=profile.bucket.bucket_id,
            diffusion_use_graph=load_state["diffusion_use_graph"],
            runner_present=load_state["runner_present"],
            runner_enabled=load_state["runner_enabled"],
            replays=0,
            captures=0,
            eager_calls=0,
            pool_epoch=0,
            pool_id=None,
            code_epoch=0,
            reason=load_state["reason"],
        )
    graph_runner = getattr(worker.model_runner.pipeline, profile.graph_hook)
    if isinstance(before, DitReplayWindowStart):
        base: Mapping[str, Any] = {
            "replays": before.replays,
            "captures": before.captures,
            "eager_calls": before.eager_calls,
            "guard_replays": before.guard_replays,
            "pool_epoch": before.pool_epoch,
            "pool_id": before.pool_id,
            "code_epoch": before.code_epoch,
            **({"guard_id": before.guard_id} if before.guard_id is not None else {}),
        }
    else:
        base = before or {}
    captures = int(getattr(graph_runner, "captures", 0)) - int(base.get("captures", 0))
    eager_calls = int(getattr(graph_runner, "eager_calls", 0)) - int(base.get("eager_calls", 0))
    pool = _runner_pool(graph_runner)
    pool_id = _pool_token_json(_pool_fingerprint(pool))
    try:
        # A caller-supplied key resolves by identity, so it must prove the declared bucket
        # unless it is the key already bound for this profile on this runner: binding is the
        # trust anchor ``_resolve_profile_entry`` itself falls back to. Otherwise a key from
        # another bucket would attest that bucket's graph under this profile's bucket_id.
        if (
            expected_cache_key is not None
            and expected_cache_key != _bound_cache_key(graph_runner, profile)
        ):
            _validate_expected_cache_key_shape(
                expected_cache_key,
                profile,
                hint="bind the key through bind_dit_profile_cache_key",
            )
        effective_expected = (
            expected_cache_key
            if expected_cache_key is not None
            else _bound_cache_key(graph_runner, profile)
        )
        unverified_reason: str | None = None
        if effective_expected is not None:
            unverified_reason = _caller_bound_key_unverified(
                graph_runner, profile, effective_expected
            )
        _key, entry, graph = _resolve_profile_entry(
            graph_runner, profile, expected_cache_key=expected_cache_key
        )
    except BoxError as exc:
        return DitReplayWitness(
            state="no_graph_replay",
            passed=False,
            bucket_id=profile.bucket.bucket_id,
            diffusion_use_graph=True,
            runner_present=True,
            runner_enabled=True,
            replays=0,
            captures=captures,
            eager_calls=eager_calls,
            pool_epoch=int(base.get("pool_epoch", 0)),
            pool_id=pool_id,
            code_epoch=int(base.get("code_epoch", 0)),
            reason=str(exc),
        )

    guards = getattr(graph_runner, "_inferrsi_dit_guards", None)
    enrolled_guard = (
        guards.get(profile.bucket.bucket_id) if isinstance(guards, Mapping) else None
    )
    entry_counter = getattr(entry, "replays", getattr(graph, "replays", None))
    unattributed_reason: str | None = None
    if "pool_id" in base and _pool_token_json(base["pool_id"]) != pool_id:
        replays = 0
        unattributed_reason = (
            "denoise graph pool identity changed during observation window"
        )
    elif enrolled_guard is not None:
        total_guard_replays = int(
            enrolled_guard.replay_buckets.get(profile.bucket.bucket_id, 0)
        )
        if "guard_id" in base and base["guard_id"] != id(enrolled_guard):
            replays = 0
            unattributed_reason = (
                "enrolled replay guard changed during observation window"
            )
        elif "guard_replays" in base or "bucket_replays" in base:
            start_replays = (
                int(base["guard_replays"])
                if "guard_replays" in base
                else int(base["bucket_replays"])
            )
            delta = total_guard_replays - start_replays
            if delta > 0 and (
                pool_id is None
                or base.get("pool_id") is None
                or base.get("guard_id") is None
            ):
                replays = 0
                unattributed_reason = (
                    "positive replay delta requires matching start pool_id and "
                    "guard_id in before baseline"
                )
            else:
                replays = delta
        elif total_guard_replays == 0:
            replays = 0
        else:
            replays = 0
            unattributed_reason = (
                "observation window requires a bound before baseline (guard_replays or "
                "bucket_replays); unbaselined lifetime count "
                f"({total_guard_replays}) cannot prove a new replay"
            )
    elif isinstance(entry_counter, int):
        if "entry_id" in base and base["entry_id"] != id(entry):
            replays = 0
            unattributed_reason = (
                "captured graph entry was evicted or replaced during observation window"
            )
        elif "bucket_replays" in base:
            delta = entry_counter - int(base["bucket_replays"])
            if delta > 0 and (
                pool_id is None
                or base.get("pool_id") is None
                or base.get("entry_id") is None
            ):
                replays = 0
                unattributed_reason = (
                    "positive replay delta requires matching start pool_id and "
                    "entry_id in before baseline"
                )
            else:
                replays = delta
        elif entry_counter == 0:
            replays = 0
        else:
            replays = 0
            unattributed_reason = (
                "observation window requires a bound before baseline (bucket_replays); "
                f"unbaselined lifetime count ({entry_counter}) cannot prove a new replay"
            )
    else:
        replays = 0
        unattributed_reason = (
            "denoise runner lacks per-entry replay attribution (enroll "
            "DitDenoiseGraphController or expose per-entry replays); runner-wide deltas "
            "cannot prove the declared bucket replayed across LRU evictions"
        )

    if eager_calls > 0:
        return DitReplayWitness(
            state="eager_fallback",
            passed=False,
            bucket_id=profile.bucket.bucket_id,
            diffusion_use_graph=True,
            runner_present=True,
            runner_enabled=True,
            replays=replays,
            captures=captures,
            eager_calls=eager_calls,
            pool_epoch=int(base.get("pool_epoch", 0)),
            pool_id=pool_id,
            code_epoch=int(base.get("code_epoch", 0)),
            reason="denoise steps fell back to eager execution",
        )
    if unattributed_reason is not None:
        return DitReplayWitness(
            state="no_graph_replay",
            passed=False,
            bucket_id=profile.bucket.bucket_id,
            diffusion_use_graph=True,
            runner_present=True,
            runner_enabled=True,
            replays=0,
            captures=captures,
            eager_calls=eager_calls,
            pool_epoch=int(base.get("pool_epoch", 0)),
            pool_id=pool_id,
            code_epoch=int(base.get("code_epoch", 0)),
            reason=unattributed_reason,
        )
    if replays <= 0:
        if require_replay:
            return DitReplayWitness(
                state="no_graph_replay",
                passed=False,
                bucket_id=profile.bucket.bucket_id,
                diffusion_use_graph=True,
                runner_present=True,
                runner_enabled=True,
                replays=replays,
                captures=captures,
                eager_calls=eager_calls,
                pool_epoch=int(base.get("pool_epoch", 0)),
                pool_id=pool_id,
                code_epoch=int(base.get("code_epoch", 0)),
                reason="zero denoise graph replays observed",
            )
        return DitReplayWitness(
            state="no_denoise_window",
            passed=False,
            bucket_id=profile.bucket.bucket_id,
            diffusion_use_graph=True,
            runner_present=True,
            runner_enabled=True,
            replays=replays,
            captures=captures,
            eager_calls=eager_calls,
            pool_epoch=int(base.get("pool_epoch", 0)),
            pool_id=pool_id,
            code_epoch=int(base.get("code_epoch", 0)),
            reason="control window executed no denoise steps; no drift observed",
        )
    if unverified_reason is not None:
        # The replays are real, but the key that mapped them to this bucket came from a
        # caller and proves no bucket evidence, so the witness reports unverified rather
        # than attesting a graph this profile never captured.
        return DitReplayWitness(
            state="unverified",
            passed=False,
            bucket_id=profile.bucket.bucket_id,
            diffusion_use_graph=True,
            runner_present=True,
            runner_enabled=True,
            replays=replays,
            captures=captures,
            eager_calls=eager_calls,
            pool_epoch=int(base.get("pool_epoch", 0)),
            pool_id=pool_id,
            code_epoch=int(base.get("code_epoch", 0)),
            reason=unverified_reason,
        )
    return DitReplayWitness(
        state="graph_replayed",
        passed=True,
        bucket_id=profile.bucket.bucket_id,
        diffusion_use_graph=True,
        runner_present=True,
        runner_enabled=True,
        replays=replays,
        captures=captures,
        eager_calls=eager_calls,
        pool_epoch=int(base.get("pool_epoch", 0)),
        pool_id=pool_id,
        code_epoch=int(base.get("code_epoch", 0)),
        reason=None,
    )


__all__ = [
    "AscendDenoiseGraphOps",
    "DEFAULT_DENOISE_GRAPH_PIPELINES",
    "DenoiseGraphDeviceOps",
    "DitDenoiseGraphController",
    "DitGraphBucket",
    "DitGraphKeyShape",
    "DitGraphProfile",
    "DitReplayWindowStart",
    "DitReplayWitness",
    "PINNED_VLLM_OMNI_REVISION",
    "bind_dit_profile_cache_key",
    "capture_dit_profile_key",
    "evaluate_dit_replay_witness",
    "inspect_denoise_graph_load_state",
]
