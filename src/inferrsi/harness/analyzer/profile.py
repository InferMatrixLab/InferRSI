"""Replay a completed profile from local, verified evidence."""

from __future__ import annotations

from pathlib import Path

from ..profiler import decode_profile
from ..records import ProfileReceipt, read_retained_profile


def replay_profile(root: Path, receipt: ProfileReceipt) -> dict:
    """Return the trace overview using the decoder recorded at capture time."""
    return decode_profile(read_retained_profile(root, receipt), receipt)
