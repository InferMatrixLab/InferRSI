"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import _skill_selection

sys.modules[__name__] = _skill_selection
