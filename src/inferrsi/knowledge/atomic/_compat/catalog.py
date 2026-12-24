"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import source_catalog

sys.modules[__name__] = source_catalog
