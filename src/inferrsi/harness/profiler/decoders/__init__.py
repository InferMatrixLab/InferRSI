"""Offline decoders keyed by the version written in the immutable receipt."""

from functools import partial

from ...records.profile_evidence import DecoderVersion, ProfileReceipt, raw_limit
from ...records.profile_timeline import chrome_trace_overview
from .archive import (
    kineto_directory,
    msprof,
    torch_npu,
    torch_npu_directory,
    torch_npu_directory_v2,
    torch_npu_v2,
)
from .kineto import summarize
from .nsys import nsys, nsys_v2

_DECODERS = {
    DecoderVersion.CHROME_JSON: partial(chrome_trace_overview, compressed=False),
    DecoderVersion.CHROME_GZIP: partial(chrome_trace_overview, compressed=True),
    DecoderVersion.KINETO_SUMMARY: summarize,
    DecoderVersion.KINETO_DIRECTORY: kineto_directory,
    DecoderVersion.NSYS: nsys,
    DecoderVersion.NSYS_V2: nsys_v2,
    DecoderVersion.MSPROF: msprof,
    DecoderVersion.TORCH_NPU: torch_npu,
    DecoderVersion.TORCH_NPU_DIRECTORY: torch_npu_directory,
    DecoderVersion.TORCH_NPU_V2: torch_npu_v2,
    DecoderVersion.TORCH_NPU_DIRECTORY_V2: torch_npu_directory_v2,
}


def decode_profile(raw: bytes, receipt: ProfileReceipt) -> dict:
    """Decode exactly the format named by the retained receipt."""
    return decode_bytes(raw, receipt.decoder_version)


def decode_bytes(raw, version):
    version = DecoderVersion(version)
    if not 0 < len(raw) <= raw_limit(version):
        raise ValueError("empty or oversized raw profile")
    return _DECODERS[version](raw)
