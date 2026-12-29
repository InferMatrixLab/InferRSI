"""Bind device-time shares to the retained capture of one service reference."""

from __future__ import annotations

import logging
from contextlib import suppress

from ....records import service_io as io
from ....records.atomic_json import atomic_write_json
from ....records.profile_evidence import DecoderVersion, load_profile_receipt, read_retained_profile
from .anchor_calibrator import decode_kineto_hotspots


def profile_binding(execution, reference):
    """Keep the receipt identifiers needed to defer decoding beyond settlement."""
    profile = execution.get("profile") or {}
    capture = (profile.get("profile_evidence") or {}).get("capture_id")
    binding = execution.get("binding")
    if (
        capture
        and binding
        and profile.get("binding") == binding
        and profile.get("conditions") == reference["conditions"]
    ):
        return dict(
            capture_id=capture,
            attempt_id=reference["attempt_id"],
            revision=binding.get("revision"),
            service_id=binding.get("service_id"),
        )
    return None


def profile_shares(root, binding, *, cache=None):
    """Decode the bound capture once for all candidates sharing a parent."""
    if not binding:
        return None
    if cache:
        with suppress(OSError, ValueError, KeyError, TypeError):
            cached = io.read(cache)
            shares = cached["shares"]
            if cached["binding"] == binding and (shares is None or isinstance(shares, dict)):
                return shares
    try:
        receipt = load_profile_receipt(root, binding["capture_id"])
        if (
            receipt.attempt_id != binding["attempt_id"]
            or receipt.revision != binding["revision"]
            or receipt.service_id != binding["service_id"]
            or receipt.decoder_version
            not in (DecoderVersion.KINETO_SUMMARY, DecoderVersion.KINETO_DIRECTORY)
        ):
            return None
        shares = decode_kineto_hotspots(
            read_retained_profile(root, receipt), receipt.decoder_version
        )
    except (OSError, ValueError, TypeError):
        logging.getLogger(__name__).warning("GPU S1 skipped invalid retained profile")
        return None
    if cache:
        with suppress(OSError):
            cache.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            atomic_write_json(cache, dict(binding=binding, shares=shares))
    return shares
