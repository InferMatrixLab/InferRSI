"""Compatibility import for the relocated Knowledge implementation."""

import sys

from inferrsi.knowledge.atomic import knowledge_store

sys.modules[__name__] = knowledge_store
