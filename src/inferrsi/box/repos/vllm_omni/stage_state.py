"""Per-rank stage state and residency proof produced inside a vLLM-Omni stage worker.

A multi-stage coordinator lives in the Box Lab process, so every value it needs
from an enrolled stage rank has to cross a process boundary. This module builds
that payload inside the rank itself, from the objects the rank actually owns:
its PID, its live model instance, and the storage its weights were allocated in.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict
from typing import Any

from ...protocol import BoxError, source_hash

# The weight holder a stage worker is admitted to prove residency for, in order.
# A diffusion rank keeps its model under ``model_runner.pipeline``; an AR rank
# keeps it under ``model_runner.model``.
WEIGHT_HOLDER_ATTRIBUTES = ("model", "pipeline")


def weight_holder(worker: Any) -> Any:
    """Return the object whose parameters carry this rank's model weights."""
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        raise BoxError("restart_required", "stage worker has no model_runner")
    for name in WEIGHT_HOLDER_ATTRIBUTES:
        holder = getattr(runner, name, None)
        if holder is not None and callable(getattr(holder, "named_parameters", None)):
            return holder
    raise BoxError(
        "restart_required",
        "stage worker model_runner exposes no weight holder with named_parameters()",
    )


def residency_fields(worker: Any) -> dict[str, Any]:
    """Return the compared residency values of one stage rank.

    ``model_instance_id`` and ``weight_storage_id`` are read from the live
    objects on every call, so a stage that respawned identically or reloaded its
    weights into fresh storage reports different values even when its PID is
    unchanged.
    """
    holder = weight_holder(worker)
    storage = hashlib.sha256()
    count = 0
    for name, parameter in sorted(holder.named_parameters()):
        data = getattr(parameter, "data", parameter)
        pointer = getattr(data, "data_ptr", None)
        if not callable(pointer):
            raise BoxError(
                "restart_required", f"stage weight parameter {name!r} exposes no storage pointer"
            )
        storage.update(
            f"{name}:{pointer()}:{parameter.numel()}:{parameter.dtype}|".encode("utf-8")
        )
        count += 1
    if not count:
        raise BoxError("restart_required", "stage weight holder exposes no parameters")
    return {
        "pid": os.getpid(),
        "model_instance_id": (
            f"{type(holder).__module__}.{type(holder).__qualname__}#{id(holder):x}"
        ),
        "weight_storage_id": storage.hexdigest(),
    }


def module_proof(managed: Any) -> dict[str, Any]:
    """Return the source, structure and binding proofs one managed module carries."""
    managed.verify()
    return {
        "module": managed.module.__name__,
        "source": managed.source,
        "source_hash": source_hash(managed.source),
        "structure_hash": managed.fingerprint(),
        "bindings": {
            name: binding.describe() for name, binding in managed.bindings.items()
        },
    }


def stage_state(service: Any, module: str | None = None) -> dict[str, Any]:
    """Return the full per-rank state a multi-stage coordinator consumes.

    ``module`` additionally resolves one module through the transaction log's
    read-only inspection path, which is how the coordinator proves a module the
    install created but the rank never registered.
    """
    worker = service.worker
    log = service.endpoint.log
    prepared = service.prepared
    reversal = service.pending_reversal
    state: dict[str, Any] = {
        "role": service.role,
        "stage_id": service.stage_id,
        "rank": worker.rank,
        "pid": os.getpid(),
        "device": str(worker.device),
        "identity": asdict(service.endpoint.identity),
        "prepared": prepared.transaction_id if prepared is not None else None,
        "pending_reversal": reversal[0].transaction_id if reversal is not None else None,
        "residency": residency_fields(worker),
        "modules": {name: module_proof(managed) for name, managed in log.modules.items()},
        "module": None,
    }
    if module is not None:
        state["module"] = module_proof(log.inspect_module(module))
    return state
