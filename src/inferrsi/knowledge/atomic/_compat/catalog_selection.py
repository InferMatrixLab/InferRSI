"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import catalog_selection

sys.modules[__name__] = catalog_selection
