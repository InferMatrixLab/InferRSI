"""Compatibility import for the relocated Knowledge implementation."""

import sys

from .atomic import reader

sys.modules[__name__] = reader
