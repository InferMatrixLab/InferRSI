"""Compatibility import for the relocated Knowledge implementation."""

import sys

from .atomic import skill_directory

sys.modules[__name__] = skill_directory
