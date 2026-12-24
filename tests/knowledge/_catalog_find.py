"""Use Find over the exact package inventory for record content assertions."""

import sys
from copy import deepcopy

from inferrsi.knowledge.catalog import _catalog_corpus, list_knowledge
from inferrsi.knowledge.knowledge_find import find


def find_package_records(query, *, limit=10, **filters):
    inventory = list_knowledge(limit=sys.maxsize, **filters)
    return _find_in_inventory(query, inventory, limit)


def make_package_finder(**filters):
    """Take one snapshot for queries that share an unchanged package inventory."""
    inventory = list_knowledge(limit=sys.maxsize, **filters)

    def lookup(query, *, limit=10):
        return _find_in_inventory(query, deepcopy(inventory), limit)

    return lookup


def _find_in_inventory(query, inventory, limit):
    corpus, records = _catalog_corpus(inventory)
    by_ref = {doc.qualified: record for doc, record in zip(corpus.documents, records, strict=True)}
    hits = find(query, corpus, limit=limit)
    return [by_ref[f"{hit['authority']}:{hit['id']}"] for hit in hits["items"]]
