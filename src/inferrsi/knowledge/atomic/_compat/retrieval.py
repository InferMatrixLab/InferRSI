"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import delivery

sys.modules[__name__] = delivery
