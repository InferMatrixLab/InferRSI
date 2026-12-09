"""Read-only runtime capabilities for native plugin adapters."""

from __future__ import annotations

import re

from ... import __version__
from .task_input import yaml_parser


def validate_capabilities(document: dict) -> None:
    """Check the v1 envelope; compatible minor versions may add fields/operations.

    Validation establishes the message shape, not host support or authorization.
    Callers must still recognize each operation's ID, schemas and effect.
    """
    if not isinstance(document, dict):
        raise ValueError("plugin capabilities must be an object")
    major = document.get("protocol_major")
    minor = document.get("protocol_minor")
    if type(major) is not int or major != 1:
        raise ValueError("unsupported plugin protocol major; expected 1")
    if type(minor) is not int or minor < 0:
        raise ValueError("plugin protocol minor must be a nonnegative integer")
    if not isinstance(document.get("runtime_version"), str) or not document["runtime_version"]:
        raise ValueError("plugin runtime_version must be a nonempty string")
    if "content_sha256" not in document:
        raise ValueError("plugin content_sha256 is required")
    digest = document["content_sha256"]
    if digest is not None and (
        not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise ValueError("plugin content_sha256 must be null or 64 lowercase hexadecimal digits")
    operations = document.get("operations")
    if not isinstance(operations, list):
        raise ValueError("plugin operations must be an array")
    identifiers = set()
    for operation in operations:
        if not isinstance(operation, dict):
            raise ValueError("each plugin operation must be an object")
        for field in ("id", "input_schema", "output_schema", "effect"):
            if not isinstance(operation.get(field), str) or not operation[field]:
                raise ValueError(f"plugin operation {field} must be a nonempty string")
        if operation["id"] in identifiers:
            raise ValueError("duplicate plugin operation ID")
        identifiers.add(operation["id"])
        if type(operation.get("available")) is not bool:
            raise ValueError("plugin operation available must be a boolean")
        if "reason_code" not in operation:
            raise ValueError("plugin operation reason_code is required")
        reason = operation["reason_code"]
        if operation["available"]:
            if reason is not None:
                raise ValueError("an available plugin operation must have null reason_code")
        elif not isinstance(reason, str) or not reason:
            raise ValueError("an unavailable plugin operation must have a nonempty reason_code")


def capabilities(bundle_identity: dict | None = None) -> dict:
    """Describe this interpreter/runtime, without project access or host probing."""
    digest = None
    if bundle_identity is not None:
        if bundle_identity.get("runtime_version") != __version__:
            raise ValueError("plugin bundle runtime version does not match the loaded runtime")
        digest = bundle_identity.get("content_sha256")
        if digest is None:
            raise ValueError("plugin bundle is missing its content_sha256")
    try:
        yaml_parser()
    except ImportError:
        available = False
    else:
        available = True
    result = {
        "protocol_major": 1,
        "protocol_minor": 0,
        "runtime_version": __version__,
        "content_sha256": digest,
        "operations": [{
            "id": "task.preview",
            "effect": "read_only",
            "input_schema": "inferrsi.task.v1",
            "output_schema": "inferrsi.task-preview.v1",
            "available": available,
            "reason_code": None if available else "missing_pyyaml",
        }],
    }
    validate_capabilities(result)
    return result
