"""Pure VATS candidate/evidence transitions; execution and durable CAS belong to the caller.

Inputs are trusted controller records, not authenticated executor messages. This module
neither starts work nor grants a claim, releases a lease, spends budget or promotes a
production version. See docs/guides/speculative-search.md for the adapter boundary.
"""

import weakref
from bisect import bisect_left
from dataclasses import dataclass, fields, replace
from math import isfinite
from sys import hash_info
from threading import RLock

from inferrsi.contracts.claim import Verdict


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Identity must be a nonempty string")


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("Expected a bounded nonnegative integer")


def _sha(value):
    if not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("Expected a lowercase SHA-256 digest")


@dataclass(frozen=True)
class Context:
    contract: str
    plan: str
    validator: str
    environment: str
    workload: str
    baseline: str
    quality_reference: str

    def __post_init__(self):
        for field in fields(self):
            _text(getattr(self, field.name))


@dataclass(frozen=True, order=True)
class Dependency:
    key: str
    epoch: int

    def __post_init__(self):
        _text(self.key)
        _integer(self.epoch)


def _dependencies(values):
    values = tuple(values)
    if any(not isinstance(value, Dependency) for value in values):
        raise ValueError("Expected dependency identities")
    if len({value.key for value in values}) != len(values):
        raise ValueError("Duplicate dependency key")
    return tuple(sorted(values))


@dataclass(frozen=True)
class Producer:
    snapshot: str
    revision: str
    context_digest: str
    history_digest: str

    def __post_init__(self):
        _text(self.snapshot)
        _text(self.revision)
        _sha(self.context_digest)
        _sha(self.history_digest)


@dataclass(frozen=True)
class Contract:
    search_id: str
    context: Context
    improver_snapshot: str
    checks: tuple[str, ...]
    objective_check: str
    direction: str
    max_candidates: int
    max_depth: int
    max_attempts: int

    def __post_init__(self):
        _text(self.search_id)
        _text(self.improver_snapshot)
        if not isinstance(self.context, Context):
            raise ValueError("Expected verification context")
        if not isinstance(self.checks, (tuple, list)):
            raise ValueError("Required checks must be an ordered sequence")
        checks = tuple(self.checks)
        for check in checks:
            _text(check)
        if not checks or len(set(checks)) != len(checks) or self.objective_check not in checks:
            raise ValueError("Required checks must be unique and include the objective")
        object.__setattr__(self, "checks", checks)
        if self.direction not in ("maximize", "minimize"):
            raise ValueError("Unknown objective direction")
        for value in (self.max_candidates, self.max_depth, self.max_attempts):
            _integer(value, 1)


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    artifact_digest: str
    parent_id: str | None
    producer: Producer
    dependencies: tuple[Dependency, ...] = ()

    def __post_init__(self):
        _text(self.candidate_id)
        _sha(self.artifact_digest)
        if self.parent_id is not None:
            _text(self.parent_id)
        if not isinstance(self.producer, Producer):
            raise ValueError("Expected producer identity")
        object.__setattr__(self, "dependencies", _dependencies(self.dependencies))


@dataclass(frozen=True)
class Attempt:
    attempt_id: str
    execution_key: str
    reservation_id: str
    lease_id: str
    search_id: str
    candidate_id: str
    artifact_digest: str
    check_id: str
    context: Context
    dependencies: tuple[Dependency, ...] = ()
    experiment_identity: str | None = None

    def __post_init__(self):
        for name in ("attempt_id", "execution_key", "reservation_id", "lease_id", "search_id",
                     "candidate_id", "check_id"):
            _text(getattr(self, name))
        if self.experiment_identity is not None:
            _text(self.experiment_identity)
        _sha(self.artifact_digest)
        if not isinstance(self.context, Context):
            raise ValueError("Expected verification context")
        object.__setattr__(self, "dependencies", _dependencies(self.dependencies))


@dataclass(frozen=True)
class Receipt:
    attempt: Attempt
    verdict: Verdict
    evidence_digest: str
    objective: float | None = None

    def __post_init__(self):
        if not isinstance(self.attempt, Attempt) or not isinstance(self.verdict, Verdict):
            raise ValueError("Expected bound attempt and verdict")
        _sha(self.evidence_digest)
        if self.objective is not None and (
            type(self.objective) not in (int, float) or not isfinite(self.objective)
        ):
            raise ValueError("Objective must be a finite number, not missing-value imputation")
        if self.verdict != Verdict.PASS and self.objective is not None:
            raise ValueError("Rejected or inconclusive evidence cannot supply an objective")


@dataclass(frozen=True)
class SearchState:
    contract: Contract
    root_id: str
    candidates: tuple[Candidate, ...]
    attempts: tuple[Attempt, ...]
    receipts: tuple[Receipt, ...]
    dependencies: tuple[Dependency, ...]
    revision: int = 0


_UNSET = object()
_INDEX_CACHE: dict[int, tuple[weakref.ref[SearchState], "_SearchIndex"]] = {}
_DEPTH_LOCK = RLock()


# Small tables are plain dicts. Above the leaf limit, route on successive
# hash digits. Published pages never change, even for the lazy depth cache.
_BITS = 5
_WIDTH = 1 << _BITS
_LEAF_SIZE = 8


class _Branch:
    __slots__ = ("pages",)

    def __init__(self, pages):
        self.pages = pages

    def _leaf(self, key):
        code = hash(key)
        page = self.pages[code & (_WIDTH - 1)]
        while type(page) is _Branch:
            code >>= _BITS
            page = page.pages[code & (_WIDTH - 1)]
        return page

    def __contains__(self, key):
        return key in self._leaf(key)

    def __getitem__(self, key):
        return self._leaf(key)[key]

    def get(self, key):
        return self._leaf(key).get(key)


def _partition(entries, shift=0):
    if len(entries) <= _LEAF_SIZE or shift >= hash_info.width:
        # Full-hash collisions still use dict equality, never key ordering.
        return entries
    # Empty leaves can share a single dict: all subsequent writes copy first.
    empty = {}
    pages = [empty] * _WIDTH
    for key, value in entries.items():
        slot = (hash(key) >> shift) & (_WIDTH - 1)
        if pages[slot] is empty:
            pages[slot] = {}
        pages[slot][key] = value
    for i, page in enumerate(pages):
        if len(page) > _LEAF_SIZE:
            pages[i] = _partition(page, shift + _BITS)
    return _Branch(pages)


def _with_item(table, key, value, shift=0):
    if type(table) is dict:
        result = table.copy()
        result[key] = value
        if len(result) <= _LEAF_SIZE:
            return result
        return _partition(result, shift)
    pages = table.pages.copy()
    slot = (hash(key) >> shift) & (_WIDTH - 1)
    pages[slot] = _with_item(pages[slot], key, value, shift + _BITS)
    return _Branch(pages)


@dataclass(frozen=True, slots=True)
class _CompletionInsert:
    """One deferred insertion into a materialized tuple, never a chain of edits."""

    previous: tuple[Candidate, ...]
    node: Candidate
    position: int

    def materialize(self, state, idx):
        if self.position == len(state.candidates) - 1:
            return self.previous + (self.node,)
        slot = bisect_left(
            self.previous, self.position, key=lambda item: idx.node_meta[item.candidate_id][2],
        )
        return self.previous[:slot] + (self.node,) + self.previous[slot:]


class _SearchIndex:
    __slots__ = (
        "epochs",
        "checks",
        "checks_set",
        "node_meta",
        "depths_by_id",
        "attempts_by_id",
        "execution_keys",
        "latest_attempts",
        "receipts_by_attempt_id",
        "ev_info",
        "complete_ids",
        "complete_tuple",
        "accepted",
        "unsettled_count",
        "has_dup_attempt_id",
        "has_dup_receipt_id",
    )

    def __init__(
        self,
        epochs,
        checks,
        checks_set,
        node_meta,
        depths_by_id,
        attempts_by_id,
        execution_keys,
        latest_attempts,
        receipts_by_attempt_id,
        ev_info,
        complete_ids,
        complete_tuple,
        accepted,
        unsettled_count,
        has_dup_attempt_id,
        has_dup_receipt_id,
    ):
        self.epochs = epochs
        self.checks = checks
        self.checks_set = checks_set
        self.node_meta = node_meta
        self.depths_by_id = depths_by_id
        self.attempts_by_id = attempts_by_id
        self.execution_keys = execution_keys
        self.latest_attempts = latest_attempts
        self.receipts_by_attempt_id = receipts_by_attempt_id
        self.ev_info = ev_info
        self.complete_ids = complete_ids
        self.complete_tuple = complete_tuple
        self.accepted = accepted
        self.unsettled_count = unsettled_count
        self.has_dup_attempt_id = has_dup_attempt_id
        self.has_dup_receipt_id = has_dup_receipt_id


def _deps_current(epochs, dependencies):
    if not dependencies:
        return True
    for item in dependencies:
        if epochs.get(item.key) != item.epoch:
            return False
    return True


def _is_cacheable(state):
    return (
        type(state) is SearchState
        and type(state.candidates) is tuple
        and type(state.attempts) is tuple
        and type(state.receipts) is tuple
        and type(state.dependencies) is tuple
    )


def _cache_put(state, index):
    if not _is_cacheable(state):
        return
    state_id = id(state)

    def _evict(ref, _key=state_id):
        entry = _INDEX_CACHE.get(_key)
        if entry is not None and entry[0] is ref:
            _INDEX_CACHE.pop(_key, None)

    try:
        ref = weakref.ref(state, _evict)
    except TypeError:
        return
    _INDEX_CACHE[state_id] = (ref, index)


def _build_index(state):
    epochs = {item.key: item.epoch for item in state.dependencies}
    checks = state.contract.checks
    checks_set = frozenset(checks)

    node_meta = {}
    for position, node in enumerate(state.candidates):
        cid = node.candidate_id
        if cid not in node_meta:
            node_meta[cid] = (node, _deps_current(epochs, node.dependencies), position)
    if len(node_meta) != len(state.candidates):
        # Replayed duplicate IDs need the original full scan, including repeats.
        node_meta = {cid: (node, valid, -1) for cid, (node, valid, _) in node_meta.items()}

    attempts_by_id = {}
    execution_keys = {}
    latest_attempts = {}
    has_dup_attempt_id = False
    for item in state.attempts:
        aid = item.attempt_id
        if aid in attempts_by_id:
            has_dup_attempt_id = True
        else:
            attempts_by_id[aid] = item
        execution_keys[item.execution_key] = True
        latest_attempts[(item.candidate_id, item.check_id)] = item

    receipts_by_attempt_id = {}
    has_dup_receipt_id = False
    for item in state.receipts:
        aid = item.attempt.attempt_id
        if aid in receipts_by_attempt_id:
            has_dup_receipt_id = True
        receipts_by_attempt_id[aid] = item

    unsettled_count = 0
    for item in state.attempts:
        if item.attempt_id not in receipts_by_attempt_id:
            unsettled_count += 1

    ev_info = {}
    complete_ids = {}
    n_checks = len(checks)
    for cid, (_, valid, _) in node_meta.items():
        if not valid:
            continue
        ev = {}
        missing = []
        has_fail = False
        all_pass = True
        for check in checks:
            att = latest_attempts.get((cid, check))
            if att is not None and _deps_current(epochs, att.dependencies):
                rec = receipts_by_attempt_id.get(att.attempt_id)
                if rec is not None and rec.verdict != Verdict.INCONCLUSIVE:
                    ev[check] = rec
                    if rec.verdict == Verdict.FAIL:
                        has_fail = True
                        all_pass = False
                    elif rec.verdict != Verdict.PASS:
                        all_pass = False
                    continue
            missing.append(check)
            all_pass = False
        if ev:
            ev_info[cid] = (ev, tuple(missing) if missing else (), has_fail)
            if all_pass and len(ev) == n_checks:
                complete_ids[cid] = True

    return _SearchIndex(
        epochs,
        checks,
        checks_set,
        _partition(node_meta),
        {},
        _partition(attempts_by_id),
        _partition(execution_keys),
        _partition(latest_attempts),
        _partition(receipts_by_attempt_id),
        _partition(ev_info),
        _partition(complete_ids),
        None,
        _UNSET,
        unsettled_count,
        has_dup_attempt_id,
        has_dup_receipt_id,
    )


def _index(state):
    entry = _INDEX_CACHE.get(id(state))
    if entry is not None and entry[0]() is state:
        return entry[1]
    try:
        index = _build_index(state)
    except TypeError:
        index = None
    _cache_put(state, index)
    return index


def _candidate_linear(state, candidate_id):
    for value in state.candidates:
        if value.candidate_id == candidate_id:
            return value
    raise ValueError("Unknown candidate")


def _current_linear(state, dependencies):
    epochs = {item.key: item.epoch for item in state.dependencies}
    return all(epochs.get(item.key) == item.epoch for item in dependencies)


def _candidate_valid_linear(state, candidate_id):
    return _current_linear(state, _candidate_linear(state, candidate_id).dependencies)


def _latest_attempt_linear(state, candidate_id, check_id):
    return next(
        (
            item
            for item in reversed(state.attempts)
            if (item.candidate_id, item.check_id) == (candidate_id, check_id)
        ),
        None,
    )


def _evidence_linear(state, candidate_id):
    if not _candidate_valid_linear(state, candidate_id):
        return {}
    receipts = {item.attempt.attempt_id: item for item in state.receipts}
    result = {}
    for check in state.contract.checks:
        attempt = _latest_attempt_linear(state, candidate_id, check)
        if attempt is None or not _current_linear(state, attempt.dependencies):
            continue
        receipt = receipts.get(attempt.attempt_id)
        if receipt is not None and receipt.verdict != Verdict.INCONCLUSIVE:
            result[check] = receipt
    return result


def _missing_checks_linear(state, candidate_id):
    observed = _evidence_linear(state, candidate_id)
    return tuple(check for check in state.contract.checks if check not in observed)


def _complete_candidates_linear(state):
    result = []
    for node in state.candidates:
        records = _evidence_linear(state, node.candidate_id)
        if len(records) == len(state.contract.checks) and all(
            record.verdict == Verdict.PASS for record in records.values()
        ):
            result.append(node)
    return tuple(result)


def _accept_linear(state):
    complete = _complete_candidates_linear(state)
    if state.root_id not in {item.candidate_id for item in complete}:
        raise ValueError("Search root no longer has complete admissible evidence")
    sign = -1 if state.contract.direction == "maximize" else 1
    return min(
        complete,
        key=lambda item: (
            sign
            * _evidence_linear(state, item.candidate_id)[state.contract.objective_check].objective,
            item.candidate_id != state.root_id,
            item.candidate_id,
        ),
    )


def _candidate_depth_linear(state, candidate_id):
    node = _candidate_linear(state, candidate_id)
    depth = 0
    limit = len(state.candidates)
    while node.parent_id is not None:
        depth += 1
        if depth > limit:
            raise ValueError("Cyclic candidate parent")
        node = _candidate_linear(state, node.parent_id)
    return depth


def _add_candidate_linear(state, node):
    if any(item.candidate_id == node.candidate_id for item in state.candidates):
        raise ValueError("Candidate identity is immutable")
    parent = _candidate_linear(state, node.parent_id)
    if (
        node.producer.snapshot != state.contract.improver_snapshot
        or not _current_linear(state, node.dependencies)
        or not set(parent.dependencies).issubset(node.dependencies)
    ):
        raise ValueError("Invalid generation dependencies or changed improver snapshot")
    depth = 1
    limit = len(state.candidates)
    while parent.parent_id is not None:
        if depth > limit:
            raise ValueError("Cyclic candidate parent")
        parent = _candidate_linear(state, parent.parent_id)
        depth += 1
    if depth > state.contract.max_depth:
        raise ValueError("Draft depth limit exhausted")
    return replace(state, candidates=(*state.candidates, node), revision=state.revision + 1)


def _register_attempt_linear(state, attempt):
    if not _current_linear(state, attempt.dependencies):
        raise ValueError("Attempt depends on invalidated evidence or generation sources")
    if len(state.attempts) >= state.contract.max_attempts:
        raise ValueError("Check attempt limit exhausted")
    if any(
        item.attempt_id == attempt.attempt_id or item.execution_key == attempt.execution_key
        for item in state.attempts
    ):
        raise ValueError("Attempt and execution identities cannot be reused")
    previous = _latest_attempt_linear(state, attempt.candidate_id, attempt.check_id)
    if previous is not None:
        receipt = next((item for item in state.receipts if item.attempt == previous), None)
        if receipt is None:
            raise ValueError("Unsettled attempt cannot be replaced or implicitly replayed")
        if (
            _current_linear(state, previous.dependencies)
            and receipt.verdict != Verdict.INCONCLUSIVE
        ):
            raise ValueError("A valid outcome cannot be retried until it passes")
    return replace(state, attempts=(*state.attempts, attempt), revision=state.revision + 1)


def _record_receipt_linear(state, receipt):
    if receipt.attempt not in state.attempts:
        raise ValueError("Receipt does not match a registered attempt")
    _receipt_shape(state, receipt)
    previous = next(
        (item for item in state.receipts if item.attempt.attempt_id == receipt.attempt.attempt_id),
        None,
    )
    if previous is not None:
        if previous != receipt:
            raise ValueError("Conflicting receipt for an immutable attempt")
        return state
    return replace(state, receipts=(*state.receipts, receipt), revision=state.revision + 1)


def _depth_of(idx, node):
    depths = idx.depths_by_id
    cid = node.candidate_id
    cached = depths.get(cid)
    if cached is not None:
        return cached

    chain = [cid]
    seen = {cid}
    curr = node
    while curr.parent_id is not None:
        pid = curr.parent_id
        pdepth = depths.get(pid)
        if pdepth is not None:
            depth = pdepth + 1
            break
        if pid in seen:
            raise ValueError("Cyclic candidate parent")
        meta = idx.node_meta.get(pid)
        if meta is None:
            raise ValueError("Unknown candidate")
        seen.add(pid)
        chain.append(pid)
        curr = meta[0]
    else:
        depth = 0

    # A concurrent reader can have cached a different path during the walk.
    # Merge into this index's current root without mutating any shared page.
    with _DEPTH_LOCK:
        depths = idx.depths_by_id
        if not depths:
            depths = _partition({key: i for i, key in enumerate(reversed(chain), depth)})
        else:
            for i, key in enumerate(reversed(chain), depth):
                depths = _with_item(depths, key, i)
        idx.depths_by_id = depths
    return depth + len(chain) - 1


def _candidate_depth(state, candidate_id):
    idx = _index(state)
    if idx is None:
        return _candidate_depth_linear(state, candidate_id)
    try:
        meta = idx.node_meta.get(candidate_id)
    except TypeError:
        return _candidate_depth_linear(state, candidate_id)
    if meta is None:
        raise ValueError("Unknown candidate")
    try:
        return _depth_of(idx, meta[0])
    except TypeError:
        return _candidate_depth_linear(state, candidate_id)


def _has_unsettled_attempts(state):
    idx = _index(state)
    if idx is None:
        receipts = {item.attempt.attempt_id for item in state.receipts}
        return any(item.attempt_id not in receipts for item in state.attempts)
    return idx.unsettled_count > 0


def _has_failed_evidence(state, candidate_id):
    idx = _index(state)
    if idx is None:
        return any(
            item.verdict == Verdict.FAIL for item in _evidence_linear(state, candidate_id).values()
        )
    try:
        meta = idx.node_meta.get(candidate_id)
    except TypeError:
        return any(
            item.verdict == Verdict.FAIL for item in _evidence_linear(state, candidate_id).values()
        )
    if meta is None:
        raise ValueError("Unknown candidate")
    info = idx.ev_info.get(candidate_id)
    return info[2] if info is not None else False


def candidate(state, candidate_id):
    idx = _index(state)
    if idx is None:
        return _candidate_linear(state, candidate_id)
    try:
        meta = idx.node_meta.get(candidate_id)
    except TypeError:
        return _candidate_linear(state, candidate_id)
    if meta is None:
        raise ValueError("Unknown candidate")
    return meta[0]


def _current(state, dependencies):
    idx = _index(state)
    if idx is None:
        return _current_linear(state, dependencies)
    return _deps_current(idx.epochs, dependencies)


def candidate_valid(state, candidate_id):
    idx = _index(state)
    if idx is None:
        return _candidate_valid_linear(state, candidate_id)
    try:
        meta = idx.node_meta.get(candidate_id)
    except TypeError:
        return _candidate_valid_linear(state, candidate_id)
    if meta is None:
        raise ValueError("Unknown candidate")
    return meta[1]


def _binding(state, attempt):
    idx = _index(state)
    if idx is None:
        node = _candidate_linear(state, attempt.candidate_id)
        check_missing = attempt.check_id not in state.contract.checks
    else:
        try:
            meta = idx.node_meta.get(attempt.candidate_id)
        except TypeError:
            node = _candidate_linear(state, attempt.candidate_id)
        else:
            if meta is None:
                raise ValueError("Unknown candidate")
            node = meta[0]
        try:
            check_missing = attempt.check_id not in idx.checks_set
        except TypeError:
            check_missing = attempt.check_id not in state.contract.checks
    if (
        attempt.search_id != state.contract.search_id
        or attempt.artifact_digest != node.artifact_digest
        or attempt.context != state.contract.context
        or check_missing
        or (node.dependencies and not set(node.dependencies).issubset(attempt.dependencies))
    ):
        raise ValueError("Attempt does not bind this candidate and verification contract")


def latest_attempt(state, candidate_id, check_id):
    idx = _index(state)
    if idx is None:
        return _latest_attempt_linear(state, candidate_id, check_id)
    try:
        return idx.latest_attempts.get((candidate_id, check_id))
    except TypeError:
        return _latest_attempt_linear(state, candidate_id, check_id)


def evidence(state, candidate_id):
    """Current, scoped outcomes, including FAIL; INCONCLUSIVE remains missing."""
    idx = _index(state)
    if idx is None:
        return _evidence_linear(state, candidate_id)
    try:
        meta = idx.node_meta.get(candidate_id)
    except TypeError:
        return _evidence_linear(state, candidate_id)
    if meta is None:
        raise ValueError("Unknown candidate")
    info = idx.ev_info.get(candidate_id)
    return info[0].copy() if info is not None else {}


def missing_checks(state, candidate_id):
    idx = _index(state)
    if idx is None:
        return _missing_checks_linear(state, candidate_id)
    try:
        meta = idx.node_meta.get(candidate_id)
    except TypeError:
        return _missing_checks_linear(state, candidate_id)
    if meta is None:
        raise ValueError("Unknown candidate")
    info = idx.ev_info.get(candidate_id)
    return info[1] if info is not None else idx.checks


def complete_candidates(state):
    idx = _index(state)
    if idx is None:
        return _complete_candidates_linear(state)
    result = idx.complete_tuple
    if isinstance(result, _CompletionInsert):
        result = result.materialize(state, idx)
        idx.complete_tuple = result
    elif result is None:
        complete_ids = idx.complete_ids
        result = tuple(node for node in state.candidates if node.candidate_id in complete_ids)
        idx.complete_tuple = result
    return result


def accept(state):
    """Select a development candidate only; the root wins ties, then stable ID order."""
    idx = _index(state)
    if idx is None:
        return _accept_linear(state)
    cached = idx.accepted
    if cached is not _UNSET:
        if cached is None:
            raise ValueError("Search root no longer has complete admissible evidence")
        return cached[0]
    if state.root_id not in idx.complete_ids:
        idx.accepted = None
        raise ValueError("Search root no longer has complete admissible evidence")
    complete = complete_candidates(state)
    sign = -1 if state.contract.direction == "maximize" else 1
    obj_check = state.contract.objective_check
    root_id = state.root_id
    ev_info = idx.ev_info
    best_node = None
    best_key = None
    for item in complete:
        cid = item.candidate_id
        key = (sign * ev_info[cid][0][obj_check].objective, cid != root_id, cid)
        if best_key is None or key < best_key:
            best_key = key
            best_node = item
    idx.accepted = (best_node, best_key)
    return best_node


def verified_gain(state):
    selected = accept(state)
    idx = _index(state)
    check = state.contract.objective_check
    if idx is None:
        gain = (
            _evidence_linear(state, selected.candidate_id)[check].objective
            - _evidence_linear(state, state.root_id)[check].objective
        )
    else:
        gain = (
            idx.ev_info[selected.candidate_id][0][check].objective
            - idx.ev_info[state.root_id][0][check].objective
        )
    if not isfinite(gain):
        raise ValueError("Verified gain exceeds the finite objective domain")
    return gain if state.contract.direction == "maximize" else -gain


def _receipt_shape(state, receipt):
    objective = receipt.attempt.check_id == state.contract.objective_check
    if (receipt.verdict == Verdict.PASS and objective) != (receipt.objective is not None):
        raise ValueError("Only a passing objective check must supply an objective")


def initialize(contract, root, receipts, *, dependencies=()):
    """Import previously acquired root evidence; its execution/cost remains caller-owned."""
    receipts = tuple(receipts)
    if root.parent_id is not None:
        raise ValueError("Search root cannot have an edit parent in this search")
    state = SearchState(contract, root.candidate_id, (root,),
                        tuple(item.attempt for item in receipts), receipts,
                        _dependencies(dependencies))
    if len(receipts) != len(contract.checks) or len(receipts) > contract.max_attempts:
        raise ValueError("Root requires exactly one receipt per required check within the cap")
    if len({item.attempt.check_id for item in receipts}) != len(receipts):
        raise ValueError("Duplicate root check")
    for field in ("attempt_id", "execution_key"):
        if len({getattr(item.attempt, field) for item in receipts}) != len(receipts):
            raise ValueError("Root execution identities must be unique")
    for receipt in receipts:
        _binding(state, receipt.attempt)
        _receipt_shape(state, receipt)
    accept(state)
    return state


def _guard(state, expected_revision, *, require_root=True):
    _integer(expected_revision)
    if state.revision != expected_revision:
        raise ValueError("Stale search revision; reread and recompute before storage CAS")
    if require_root:
        accept(state)


def add_candidate(state, node, *, expected_revision):
    _guard(state, expected_revision)
    if len(state.candidates) >= state.contract.max_candidates:
        raise ValueError("Candidate limit exhausted")
    idx = _index(state)
    if idx is None:
        return _add_candidate_linear(state, node)
    cid = node.candidate_id
    try:
        duplicate = cid in idx.node_meta
        parent_meta = idx.node_meta.get(node.parent_id)
    except TypeError:
        return _add_candidate_linear(state, node)
    if duplicate:
        raise ValueError("Candidate identity is immutable")
    if parent_meta is None:
        raise ValueError("Unknown candidate")
    parent = parent_meta[0]
    if (node.producer.snapshot != state.contract.improver_snapshot
            or not _deps_current(idx.epochs, node.dependencies)
            or (parent.dependencies and not set(parent.dependencies).issubset(node.dependencies))):
        raise ValueError("Invalid generation dependencies or changed improver snapshot")
    try:
        node_depth = _depth_of(idx, parent) + 1
    except TypeError:
        return _add_candidate_linear(state, node)
    if node_depth > state.contract.max_depth:
        raise ValueError("Draft depth limit exhausted")
    new_state = replace(state, candidates=(*state.candidates, node), revision=state.revision + 1)
    if (
        not idx.has_dup_attempt_id
        and not idx.has_dup_receipt_id
        and not any((cid, check) in idx.latest_attempts for check in idx.checks)
    ):
        new_node_meta = _with_item(idx.node_meta, cid, (node, True, len(state.candidates)))
        new_depths = _with_item(idx.depths_by_id, cid, node_depth)
        _cache_put(
            new_state,
            _SearchIndex(
                idx.epochs,
                idx.checks,
                idx.checks_set,
                new_node_meta,
                new_depths,
                idx.attempts_by_id,
                idx.execution_keys,
                idx.latest_attempts,
                idx.receipts_by_attempt_id,
                idx.ev_info,
                idx.complete_ids,
                idx.complete_tuple,
                idx.accepted,
                idx.unsettled_count,
                False,
                False,
            ),
        )
    return new_state


def register_attempt(state, attempt, *, expected_revision):
    """Record a caller-owned claim. A return value is NOT permission to execute."""
    _guard(state, expected_revision)
    _binding(state, attempt)
    idx = _index(state)
    if idx is None:
        return _register_attempt_linear(state, attempt)
    if not _deps_current(idx.epochs, attempt.dependencies):
        raise ValueError("Attempt depends on invalidated evidence or generation sources")
    if len(state.attempts) >= state.contract.max_attempts:
        raise ValueError("Check attempt limit exhausted")
    pair = (attempt.candidate_id, attempt.check_id)
    try:
        reused = (
            attempt.attempt_id in idx.attempts_by_id
            or attempt.execution_key in idx.execution_keys
        )
        previous = idx.latest_attempts.get(pair)
    except TypeError:
        return _register_attempt_linear(state, attempt)
    if reused:
        raise ValueError("Attempt and execution identities cannot be reused")
    if previous is not None:
        if not idx.has_dup_receipt_id:
            rec = idx.receipts_by_attempt_id.get(previous.attempt_id)
            receipt = rec if (rec is not None and rec.attempt == previous) else None
        else:
            receipt = next((item for item in state.receipts if item.attempt == previous), None)
        if receipt is None:
            raise ValueError("Unsettled attempt cannot be replaced or implicitly replayed")
        if (
            _deps_current(idx.epochs, previous.dependencies)
            and receipt.verdict != Verdict.INCONCLUSIVE
        ):
            raise ValueError("A valid outcome cannot be retried until it passes")
    new_state = replace(state, attempts=(*state.attempts, attempt), revision=state.revision + 1)
    if (
        not idx.has_dup_attempt_id
        and not idx.has_dup_receipt_id
        and attempt.attempt_id not in idx.receipts_by_attempt_id
    ):
        new_attempts_by_id = _with_item(idx.attempts_by_id, attempt.attempt_id, attempt)
        new_execution_keys = _with_item(idx.execution_keys, attempt.execution_key, True)
        new_latest = _with_item(idx.latest_attempts, pair, attempt)
        _cache_put(
            new_state,
            _SearchIndex(
                idx.epochs,
                idx.checks,
                idx.checks_set,
                idx.node_meta,
                idx.depths_by_id,
                new_attempts_by_id,
                new_execution_keys,
                new_latest,
                idx.receipts_by_attempt_id,
                idx.ev_info,
                idx.complete_ids,
                idx.complete_tuple,
                idx.accepted,
                idx.unsettled_count + 1,
                False,
                False,
            ),
        )
    return new_state


def record_receipt(state, receipt, *, expected_revision):
    """Retain late receipts as history; evidence() separately decides current admission."""
    _guard(state, expected_revision, require_root=False)
    idx = _index(state)
    if idx is None:
        return _record_receipt_linear(state, receipt)
    aid = receipt.attempt.attempt_id
    try:
        if not idx.has_dup_attempt_id:
            registered = idx.attempts_by_id.get(aid)
            found = registered is not None and registered == receipt.attempt
        else:
            found = receipt.attempt in state.attempts
    except TypeError:
        return _record_receipt_linear(state, receipt)
    if not found:
        raise ValueError("Receipt does not match a registered attempt")
    _receipt_shape(state, receipt)
    if not idx.has_dup_receipt_id:
        previous = idx.receipts_by_attempt_id.get(aid)
    else:
        previous = next((item for item in state.receipts if item.attempt.attempt_id == aid), None)
    if previous is not None:
        if previous != receipt:
            raise ValueError("Conflicting receipt for an immutable attempt")
        return state
    new_state = replace(state, receipts=(*state.receipts, receipt), revision=state.revision + 1)
    if not idx.has_dup_attempt_id and not idx.has_dup_receipt_id:
        new_receipts = _with_item(idx.receipts_by_attempt_id, aid, receipt)
        new_ev_info = idx.ev_info
        new_complete_ids = idx.complete_ids
        new_complete_tuple = idx.complete_tuple
        new_accepted = idx.accepted

        cid = registered.candidate_id
        check = registered.check_id
        meta = idx.node_meta.get(cid)
        latest = idx.latest_attempts.get((cid, check))
        if (
            receipt.verdict != Verdict.INCONCLUSIVE
            and check in idx.checks_set
            and meta is not None
            and meta[1]
            and latest is not None
            and latest.attempt_id == aid
            and _deps_current(idx.epochs, latest.dependencies)
        ):
            old_info = idx.ev_info.get(cid)
            old_ev = old_info[0] if old_info is not None else {}
            new_ev = {}
            new_missing = []
            has_fail = False
            all_pass = True
            for item_check in idx.checks:
                rec = receipt if item_check == check else old_ev.get(item_check)
                if rec is not None:
                    new_ev[item_check] = rec
                    if rec.verdict == Verdict.FAIL:
                        has_fail = True
                        all_pass = False
                    elif rec.verdict != Verdict.PASS:
                        all_pass = False
                else:
                    new_missing.append(item_check)
                    all_pass = False
            new_info = (new_ev, tuple(new_missing), has_fail)
            new_ev_info = _with_item(idx.ev_info, cid, new_info)
            if all_pass and len(new_ev) == len(idx.checks):
                new_complete_ids = _with_item(idx.complete_ids, cid, True)
                # This check had no receipt for its latest attempt, so the
                # candidate was absent from the cached complete tuple. If it
                # was the last gap, the public tuple is already the result.
                if type(new_complete_tuple) is tuple and meta[2] >= 0:
                    if len(new_complete_tuple) + 1 == len(state.candidates):
                        new_complete_tuple = state.candidates
                    else:
                        new_complete_tuple = _CompletionInsert(new_complete_tuple, meta[0], meta[2])
                else:
                    new_complete_tuple = None
                if idx.accepted is _UNSET:
                    new_accepted = _UNSET
                elif idx.accepted is None:
                    new_accepted = _UNSET if cid == state.root_id else None
                else:
                    obj = new_ev[state.contract.objective_check].objective
                    if obj is None:
                        new_accepted = _UNSET
                    else:
                        sign = -1 if state.contract.direction == "maximize" else 1
                        cand_key = (sign * obj, cid != state.root_id, cid)
                        if cand_key < idx.accepted[1]:
                            new_accepted = (meta[0], cand_key)
        _cache_put(
            new_state,
            _SearchIndex(
                idx.epochs,
                idx.checks,
                idx.checks_set,
                idx.node_meta,
                idx.depths_by_id,
                idx.attempts_by_id,
                idx.execution_keys,
                idx.latest_attempts,
                new_receipts,
                new_ev_info,
                new_complete_ids,
                new_complete_tuple,
                new_accepted,
                idx.unsettled_count - 1,
                False,
                False,
            ),
        )
    return new_state


def invalidate(state, dependency_key, *, expected_revision):
    """Invalidate a real source, not a parent quality outcome; no cancel/release is issued."""
    _guard(state, expected_revision, require_root=False)
    idx = _index(state)
    epochs = {item.key for item in state.dependencies} if idx is None else idx.epochs
    if dependency_key not in epochs:
        raise ValueError("Unknown dependency")
    dependencies = tuple(replace(item, epoch=item.epoch + 1) if item.key == dependency_key
                         else item for item in state.dependencies)
    return replace(state, dependencies=dependencies, revision=state.revision + 1)
