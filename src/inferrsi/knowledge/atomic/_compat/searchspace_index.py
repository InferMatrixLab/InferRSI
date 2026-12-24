"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import searchspace_index

sys.modules[__name__] = searchspace_index
