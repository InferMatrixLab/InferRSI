"""Offline decoders keyed by the version written in the immutable receipt."""

from functools import partial

from ...records.profile_evidence import DecoderVersion, ProfileReceipt
from ...records.profile_timeline import chrome_trace_overview
from .kineto import summarize

_DECODERS = {
    DecoderVersion.CHROME_JSON: partial(chrome_trace_overview, compressed=False),
    DecoderVersion.CHROME_GZIP: partial(chrome_trace_overview, compressed=True),
    DecoderVersion.KINETO_SUMMARY: summarize,
}


def decode_profile(raw: bytes, receipt: ProfileReceipt) -> dict:
    """Decode exactly the format named by the retained receipt."""
    return _DECODERS[DecoderVersion(receipt.decoder_version)](raw)
