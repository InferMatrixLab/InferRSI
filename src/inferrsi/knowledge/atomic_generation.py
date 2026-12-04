"""Compatibility import for the relocated Knowledge implementation."""

import sys

from .atomic import generation

sys.modules[__name__] = generation
