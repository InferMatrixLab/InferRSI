"""Compatibility import for the relocated Knowledge implementation."""

import sys

from .atomic import package_bindings

sys.modules[__name__] = package_bindings
