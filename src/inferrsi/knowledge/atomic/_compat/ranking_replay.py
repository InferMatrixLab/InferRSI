"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import ranking_replay

sys.modules[__name__] = ranking_replay
