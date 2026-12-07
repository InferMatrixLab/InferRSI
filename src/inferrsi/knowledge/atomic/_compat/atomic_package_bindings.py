"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import package_projection

sys.modules[__name__] = package_projection
