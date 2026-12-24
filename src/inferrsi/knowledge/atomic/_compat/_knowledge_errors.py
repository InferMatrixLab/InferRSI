"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import read_contract

sys.modules[__name__] = read_contract
