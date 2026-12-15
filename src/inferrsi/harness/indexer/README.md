# Indexer

Indexer prepares knowledge deliveries for managed Harness sessions and verifies
that round citations refer to retained evidence.

## Component boundary

- [Manager](../README.md#managed-optimization-loop) owns session state, locks,
  budgets and receipt persistence. Hosts submit scoped Find and Read requests
  through `manager.knowledge_operation`.
- Apps supplies the Knowledge reader, ranking resolver and configured provider
  clients. [Knowledge](../../knowledge/README.md) owns the catalog, retrieval,
  relevance scoring and pinned resource reads.
- [Records](../records/__init__.py) defines the capture formats and reads retained
  evidence. Indexer validates the evidence for deliveries and citations. Manager
  determines whether to commit a delivery or admit a candidate round.

## Implementation

- [find.py](find.py) prepares a Find delivery against the live or sealed catalog,
  checks the returned query and frozen ranking, and projects the eligible hits.
  It can also dispatch a configured external search within the session budget.
- [read.py](read.py) binds a Read to a registered Find hit using its `search_ref`,
  verifies the requested revision and source, and prepares the delivery. Sealed
  reads use the recorded generation. External reads verify the recorded locator,
  revision, page and content digest.
- [ranking.py](ranking.py) resolves the frozen policy and compares effective
  settings and retained ranking metadata with the session plan.
- [refs.py](refs.py) verifies that citations point to Read receipts from the same
  session. Service-reuse citations also bind to the current reference epoch and,
  when supplied, the evaluation stage.

Import `resolve_frozen_ranking` from `inferrsi.harness.indexer` to resolve the
ranking policy for a frozen plan. Harness and Apps import their other Indexer
dependencies from the modules above.
