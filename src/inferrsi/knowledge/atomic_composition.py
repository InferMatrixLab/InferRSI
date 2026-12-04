"""Compatibility import for the relocated Knowledge implementation."""

import sys

from .atomic import composition

sys.modules[__name__] = composition
