"""Compatibility import for the relocated Knowledge implementation."""

import sys

from .atomic import legacy_package

sys.modules[__name__] = legacy_package
