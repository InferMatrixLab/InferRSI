"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import skill_directory

sys.modules[__name__] = skill_directory
