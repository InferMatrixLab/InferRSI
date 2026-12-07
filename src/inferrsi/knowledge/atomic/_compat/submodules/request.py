"""Compatibility import for the read contract."""

import sys

from inferrsi.knowledge.atomic import read_contract

sys.modules[__name__] = read_contract
