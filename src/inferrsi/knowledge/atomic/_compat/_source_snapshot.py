"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import _source_snapshot

sys.modules[__name__] = _source_snapshot
