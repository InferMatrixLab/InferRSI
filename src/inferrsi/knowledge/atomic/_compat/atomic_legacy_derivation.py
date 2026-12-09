"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import legacy_derivation

sys.modules[__name__] = legacy_derivation
