"""Scoped checkout catalog reuse for static CLI tests."""

from contextlib import contextmanager
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic import _skill_build

LIBRARY = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"


@contextmanager
def reuse_checkout_catalog():
    """Reuse only the static checkout overlay during a read-only CLI operation."""
    checkout = _skill_build.checkout_catalog
    snapshot = None

    def read(root):
        nonlocal snapshot
        if root != LIBRARY:
            return checkout(root)
        if snapshot is None:
            snapshot = checkout(root)
        # Values are immutable JSON strings. Never share the mapping with a caller.
        return None if snapshot is None else snapshot.copy()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_skill_build, "checkout_catalog", read)
        yield
    if snapshot is not None and checkout(LIBRARY) != snapshot:
        raise AssertionError("Checkout catalog changed during a read-only CLI operation")
