"""Compatibility import for the relocated Knowledge implementation."""

import sys

from .atomic import json

sys.modules[__name__] = json
