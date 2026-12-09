"""Compatibility import for the frozen package projection."""

import sys

from inferrsi.knowledge.atomic import package_projection

sys.modules[__name__] = package_projection
