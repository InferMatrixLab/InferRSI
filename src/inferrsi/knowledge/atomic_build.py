"""Compatibility import for the relocated Knowledge implementation."""

import sys

from .atomic import build

sys.modules[__name__] = build
