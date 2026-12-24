"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import decision_cards

sys.modules[__name__] = decision_cards
