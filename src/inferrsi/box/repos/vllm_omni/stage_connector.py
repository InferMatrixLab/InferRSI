"""Bind a Box inter-stage connector id to a real vLLM-Omni connector instance.

The frozen pipeline's stages exchange payloads through an upstream connector
object that is created inside each stage process. Box addresses that edge by its
own ``connector_id`` (``shm_stage0_to_stage1``), which upstream never sees, so
the stage process records every connector the factory builds under the declared
Box id. The multi-stage Lab then drives the recorded instance, so the generation
guard in :class:`VersionedStageConnector` runs against the real connector's
``put`` / ``get`` / ``cleanup`` path instead of a private dict.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import Any

from ...protocol import BoxError

_LOCK = threading.Lock()
_INSTANCES: dict[str, Any] = {}


def register(connector_id: str, connector: Any) -> None:
    """Record one real connector instance under a declared Box connector id."""
    with _LOCK:
        _INSTANCES[connector_id] = connector


def resolve(connector_id: str) -> Any:
    """Return the recorded real connector, or fail closed when nothing bound it."""
    with _LOCK:
        connector = _INSTANCES.get(connector_id)
    if connector is None:
        raise BoxError(
            "restart_required",
            f"no real vLLM-Omni connector is bound to Box connector {connector_id!r}",
        )
    return connector


def install_factory_hook(bindings: Mapping[str, str]) -> None:
    """Record every connector the upstream factory builds under its declared Box id.

    ``bindings`` maps a Box ``connector_id`` to the upstream connector name the
    deploy configuration uses for that edge. The hook is installed once per
    stage process; a later call does not stack a second wrapper.
    """
    if not bindings:
        return
    from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory

    if getattr(OmniConnectorFactory, "_inferrsi_omni_box_connector_hook", False):
        return
    original = OmniConnectorFactory.create_connector

    def create_connector(spec):
        connector = original(spec)
        name = getattr(spec, "name", None)
        for connector_id, upstream_name in bindings.items():
            if name == upstream_name:
                register(connector_id, connector)
        return connector

    OmniConnectorFactory.create_connector = staticmethod(create_connector)
    OmniConnectorFactory._inferrsi_omni_box_connector_hook = True


def transport_call(connector_id: str, action: str, request: Mapping[str, Any]) -> Any:
    """Run one connector call inside the stage process that owns the instance.

    ``put`` and ``get`` return the upstream ``(payload, size)`` / ``(ok, size,
    metadata)`` tuples unchanged; ``cleanup`` returns the upstream boolean.
    """
    connector = resolve(connector_id)
    key = str(request["key"])
    if action == "cleanup":
        return bool(connector.cleanup(key))
    from_stage = str(request["from_stage"])
    to_stage = str(request["to_stage"])
    if action == "put":
        ok, size, metadata = connector.put(from_stage, to_stage, key, request["data"])
        return {"ok": bool(ok), "size": int(size), "metadata": metadata}
    if action == "get":
        result = connector.get(from_stage, to_stage, key)
        if result is None:
            return None
        data, size = result
        return {"data": data, "size": int(size)}
    raise BoxError("invalid_request", f"unknown stage connector action {action!r}")
