import copy
import gc
import hashlib
import json
import threading
import types
import weakref
from dataclasses import asdict, dataclass, fields, replace

import pytest

from inferrsi.contracts.claim import Verdict
from inferrsi.harness.manager.search import search_records as records
from inferrsi.harness.manager.search import search_tree as tree
from inferrsi.harness.manager.search import vats
from inferrsi.harness.manager.search.verification_plans import Job, completion_menu
from inferrsi.harness.records.artifact_primitives import digest

GOLDEN_N40_WORKLOAD_SHA256 = (
    "2faae4494cabe56e4d3cf6398a17cba7406d124ef598089aacf099410f197d90"
)
GOLDEN_SEARCH_RUNS_SHA256 = (
    "1cfe7e229136ff9c5c2ad7c2cdd42264d9b9bdb014f54fe1bb2378c4661d3ce0"
)


def _sha(tag):
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _canonical_sha256(payload):
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _base_state(
    *,
    search_id="parity",
    checks=("quality", "objective"),
    objective_check="objective",
    direction="maximize",
    root_id="root",
    root_score=5.0,
    max_candidates=64,
    max_depth=16,
    max_attempts=256,
    dependencies=(),
    root_dependencies=(),
):
    ctx = tree.Context("c", "p", "v", "e", "w", "b", "q")
    prod = tree.Producer("snap", "rev", _sha("ctx"), _sha("hist"))
    contract = tree.Contract(
        search_id,
        ctx,
        "snap",
        checks,
        objective_check,
        direction,
        max_candidates,
        max_depth,
        max_attempts,
    )
    root = tree.Candidate(root_id, _sha("root"), None, prod, root_dependencies)
    receipts = []
    for index, check in enumerate(checks):
        att = tree.Attempt(
            f"{search_id}-root-a-{index}",
            f"{search_id}-root-e-{index}",
            f"res-{index}",
            f"lease-{index}",
            search_id,
            root_id,
            _sha("root"),
            check,
            ctx,
            root_dependencies,
        )
        obj = root_score if check == objective_check else None
        receipts.append(tree.Receipt(att, Verdict.PASS, _sha(f"root-ev-{index}"), obj))
    state = tree.initialize(contract, root, receipts, dependencies=dependencies)
    return state, ctx, prod


def _add(state, prod, cid, parent_id="root", deps=()):
    node = tree.Candidate(cid, _sha(cid), parent_id, prod, deps)
    return tree.add_candidate(state, node, expected_revision=state.revision)


def _observe(state, ctx, cid, check, verdict=Verdict.PASS, objective=None, deps=(), tag="0"):
    node = tree.candidate(state, cid)
    aid = f"{cid}-{check}-{tag}"
    att = tree.Attempt(
        aid,
        f"exec-{aid}",
        f"res-{aid}",
        f"lease-{aid}",
        state.contract.search_id,
        cid,
        node.artifact_digest,
        check,
        ctx,
        deps or node.dependencies,
    )
    state = tree.register_attempt(state, att, expected_revision=state.revision)
    rec = tree.Receipt(att, verdict, _sha(f"ev-{aid}"), objective)
    return tree.record_receipt(state, rec, expected_revision=state.revision)


class _SpySnapshot:
    def __init__(self, weights):
        self.weights = weights
        self.calls = []

    def document(self):
        return {"weights": self.weights}

    def predict(self, vec):
        self.calls.append([round(x, 12) for x in vec])
        return sum(w * x for w, x in zip(self.weights, vec))

    def choose(
        self, role, keys, vectors, *, rng, context, collect, temperature=1.0, exploration=0.0
    ):
        @dataclass(frozen=True)
        class Choice:
            role: str
            selected: int
            sampled: bool = True

        scores = [sum(w * x for w, x in zip(self.weights, v)) for v in vectors]
        best = max(range(len(scores)), key=lambda i: (round(scores[i], 9), -i))
        if exploration > 0 and rng.random() < exploration:
            best = rng.randrange(len(vectors))
        return Choice(role, best, sampled=collect)


def test_index_cache_gc_eviction_and_zero_retained_refs():
    gc.collect()
    before = len(tree._INDEX_CACHE)
    refs = []

    def build_and_release():
        state, ctx, prod = _base_state(search_id="gc-evict", max_candidates=120, max_attempts=400)
        refs.append(weakref.ref(state))
        for i in range(1, 60):
            cid = f"c{i:03d}"
            state = _add(state, prod, cid, "root")
            refs.append(weakref.ref(state))
            state = _observe(state, ctx, cid, "quality", Verdict.PASS, tag=str(i))
            refs.append(weakref.ref(state))
            state = _observe(state, ctx, cid, "objective", Verdict.PASS, float(i), tag=str(i))
            refs.append(weakref.ref(state))
        assert tree.accept(state).candidate_id == "c059"
        assert id(state) in tree._INDEX_CACHE
        manual = replace(state, revision=999)
        refs.append(weakref.ref(manual))
        assert tree.accept(manual).candidate_id == "c059"
        assert id(manual) in tree._INDEX_CACHE

    build_and_release()
    gc.collect()
    assert sum(1 for ref in refs if ref() is not None) == 0
    assert len(tree._INDEX_CACHE) == before


def test_index_cache_aba_identity_guard_and_eviction_callback_safety():
    state, ctx, prod = _base_state(search_id="aba")
    state = _add(state, prod, "c1")
    state = _observe(state, ctx, "c1", "quality")
    state = _observe(state, ctx, "c1", "objective", objective=12.0)

    other, _, _ = _base_state(search_id="other", root_score=1.0)
    other_idx = tree._index(other)

    state_id = id(state)
    saved = tree._INDEX_CACHE.pop(state_id, None)
    try:
        tree._INDEX_CACHE[state_id] = (weakref.ref(other), other_idx)
        assert tree.accept(state).candidate_id == "c1"
        assert tree._INDEX_CACHE[state_id][0]() is state

        stale_holder = replace(other, revision=77)
        stale_id = id(stale_holder)
        tree._index(stale_holder)
        old_ref = tree._INDEX_CACHE[stale_id][0]
        live_entry = (weakref.ref(state), tree._index(state))
        tree._INDEX_CACHE[stale_id] = live_entry
        del stale_holder
        gc.collect()
        assert old_ref() is None
        assert tree._INDEX_CACHE.get(stale_id) is live_entry
        tree._INDEX_CACHE.pop(stale_id, None)
        assert tree.accept(state).candidate_id == "c1"
    finally:
        if saved is not None and id(state) not in tree._INDEX_CACHE:
            tree._INDEX_CACHE[state_id] = saved


def test_index_cache_eight_thread_concurrent_reads_and_forked_transitions():
    gc.collect()
    before = len(tree._INDEX_CACHE)
    errors = []
    barrier = threading.Barrier(8)

    def run_concurrent():
        base, ctx, prod = _base_state(search_id="threaded", max_candidates=100, max_attempts=300)
        for i in range(1, 16):
            cid = f"n{i:02d}"
            parent = "root" if i == 1 else f"n{i - 1:02d}"
            base = _add(base, prod, cid, parent)
            base = _observe(base, ctx, cid, "quality", tag=str(i))
            base = _observe(base, ctx, cid, "objective", objective=float(i), tag=str(i))

        def worker(tid):
            try:
                barrier.wait()
                local = base
                for step in range(25):
                    assert tree.accept(base).candidate_id == "n15"
                    assert tree.verified_gain(base) == 10.0
                    assert len(tree.complete_candidates(base)) == 16
                    assert vats.depth(base, tree.candidate(base, "n15")) == 15
                    cid = f"t{tid}-s{step}"
                    local = _add(local, prod, cid, "n15")
                    local = _observe(local, ctx, cid, "quality", tag=f"{tid}-{step}")
                    local = _observe(
                        local,
                        ctx,
                        cid,
                        "objective",
                        objective=100.0 + step,
                        tag=f"{tid}-{step}",
                    )
                    assert tree.accept(local).candidate_id == cid
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    run_concurrent()
    gc.collect()
    assert errors == []
    assert len(tree._INDEX_CACHE) == before


def test_evidence_copy_immunity_and_search_state_contract_preservation():
    assert tuple(f.name for f in fields(tree.SearchState)) == (
        "contract",
        "root_id",
        "candidates",
        "attempts",
        "receipts",
        "dependencies",
        "revision",
    )
    state, ctx, prod = _base_state(search_id="copy-safe")
    state = _add(state, prod, "a")
    state = _add(state, prod, "b")
    state = _observe(state, ctx, "b", "quality")
    state = _observe(state, ctx, "b", "objective", objective=9.0)
    state = _observe(state, ctx, "a", "quality")
    state = _observe(state, ctx, "a", "objective", objective=8.0)

    assert [n.candidate_id for n in tree.complete_candidates(state)] == ["root", "a", "b"]

    ev = tree.evidence(state, "b")
    assert list(ev.keys()) == ["quality", "objective"]
    ev.clear()
    ev["bogus"] = None
    assert list(tree.evidence(state, "b").keys()) == ["quality", "objective"]
    assert tree.missing_checks(state, "b") == ()
    assert tree.accept(state).candidate_id == "b"
    assert tree.verified_gain(state) == 4.0

    encoded = records.encode(state)
    decoded = records.decode(json.loads(json.dumps(encoded)))
    assert decoded == state
    assert hash(decoded) == hash(state)
    assert repr(decoded) == repr(state)
    assert records.encode(decoded) == encoded
    assert tree.accept(decoded) == tree.accept(state)


def test_pathological_manual_states_cache_bypass_and_cyclic_parents():
    dep = tree.Dependency("d0", 0)
    state0, ctx, prod = _base_state(
        search_id="manual", dependencies=(dep,), root_dependencies=(dep,)
    )

    valid_first = tree.Candidate("dup", _sha("d1"), "root", prod, (dep,))
    invalid_second = tree.Candidate("dup", _sha("d2"), "root", prod, (tree.Dependency("d0", 9),))
    s_vf = replace(state0, candidates=(*state0.candidates, valid_first, invalid_second))
    assert tree.candidate(s_vf, "dup") == valid_first
    assert tree.candidate_valid(s_vf, "dup") is True

    s_if = replace(state0, candidates=(*state0.candidates, invalid_second, valid_first))
    assert tree.candidate(s_if, "dup") == invalid_second
    assert tree.candidate_valid(s_if, "dup") is False

    orphan_att = tree.Attempt(
        "oa1", "oe1", "or1", "ol1", "manual", "future", _sha("future"), "quality", ctx, (dep,)
    )
    orphan_rec = tree.Receipt(orphan_att, Verdict.PASS, _sha("oev"))
    s_orphan_att = replace(
        state0, attempts=(*state0.attempts, orphan_att), receipts=(*state0.receipts, orphan_rec)
    )
    future_node = tree.Candidate("future", _sha("future"), "root", prod, (dep,))
    s_after_add = tree.add_candidate(
        s_orphan_att, future_node, expected_revision=s_orphan_att.revision
    )
    assert tree.evidence(s_after_add, "future") == {"quality": orphan_rec}
    assert tree.missing_checks(s_after_add, "future") == ("objective",)

    s_orphan_rec = replace(
        tree.add_candidate(state0, future_node, expected_revision=state0.revision),
        receipts=(*state0.receipts, orphan_rec),
    )
    s_after_reg = tree.register_attempt(
        s_orphan_rec, orphan_att, expected_revision=s_orphan_rec.revision
    )
    assert tree.evidence(s_after_reg, "future") == {"quality": orphan_rec}

    dup_att = replace(orphan_att, execution_key="oe2")
    dup_rec_fail = tree.Receipt(dup_att, Verdict.FAIL, _sha("oev2"))
    s_dup_rec = replace(
        state0,
        candidates=(*state0.candidates, future_node),
        attempts=(*state0.attempts, orphan_att, dup_att),
        receipts=(*state0.receipts, orphan_rec, dup_rec_fail),
    )
    assert tree.evidence(s_dup_rec, "future")["quality"].verdict == Verdict.FAIL
    assert (
        tree.record_receipt(s_dup_rec, orphan_rec, expected_revision=s_dup_rec.revision)
        is s_dup_rec
    )
    with pytest.raises(ValueError, match="Conflicting"):
        tree.record_receipt(
            s_dup_rec,
            replace(orphan_rec, evidence_digest=_sha("other")),
            expected_revision=s_dup_rec.revision,
        )

    dup_rec_inc = tree.Receipt(orphan_att, Verdict.INCONCLUSIVE, _sha("oev-inc"))
    s_dup_retry = replace(
        state0,
        candidates=(*state0.candidates, future_node),
        attempts=(*state0.attempts, orphan_att),
        receipts=(*state0.receipts, dup_rec_inc, orphan_rec),
    )
    retry_att = replace(orphan_att, attempt_id="oa-retry", execution_key="oe-retry")
    s_retried = tree.register_attempt(
        s_dup_retry, retry_att, expected_revision=s_dup_retry.revision
    )
    assert tree.latest_attempt(s_retried, "future", "quality") == retry_att

    mismatched_att = replace(orphan_att, lease_id="other-lease")
    s_base_fut = tree.add_candidate(state0, future_node, expected_revision=state0.revision)
    s_base_fut = tree.register_attempt(
        s_base_fut, orphan_att, expected_revision=s_base_fut.revision
    )
    with pytest.raises(ValueError, match="registered"):
        tree.record_receipt(
            s_base_fut,
            tree.Receipt(mismatched_att, Verdict.PASS, _sha("mis")),
            expected_revision=s_base_fut.revision,
        )

    mutable_state = replace(state0, candidates=list(state0.candidates))
    assert tree.accept(mutable_state).candidate_id == "root"
    assert id(mutable_state) not in tree._INDEX_CACHE
    mutable_state.candidates.append(future_node)
    assert tree.candidate(mutable_state, "future") == future_node

    for field_name in ("attempts", "receipts", "dependencies"):
        single_list = replace(state0, **{field_name: list(getattr(state0, field_name))})
        assert tree.accept(single_list).candidate_id == "root"
        assert id(single_list) not in tree._INDEX_CACHE

    class StateSubclass(tree.SearchState):
        pass

    sub_state = StateSubclass(
        state0.contract,
        state0.root_id,
        state0.candidates,
        state0.attempts,
        state0.receipts,
        state0.dependencies,
        0,
    )
    assert tree.accept(sub_state).candidate_id == "root"
    assert id(sub_state) not in tree._INDEX_CACHE

    for fn in (tree.candidate, tree.candidate_valid, tree.evidence, tree.missing_checks):
        with pytest.raises(ValueError, match="Unknown candidate"):
            fn(state0, [])
    assert tree.latest_attempt(state0, [], "quality") is None

    cyc_a = tree.Candidate("cyc-a", _sha("ca"), "cyc-b", prod, (dep,))
    cyc_b = tree.Candidate("cyc-b", _sha("cb"), "cyc-a", prod, (dep,))
    s_cyc = replace(state0, candidates=(*state0.candidates, cyc_a, cyc_b))
    with pytest.raises(ValueError, match="Cyclic candidate parent"):
        vats.depth(s_cyc, cyc_a)
    with pytest.raises(ValueError, match="Cyclic candidate parent"):
        tree.add_candidate(
            s_cyc,
            tree.Candidate("cyc-c", _sha("cc"), "cyc-a", prod, (dep,)),
            expected_revision=s_cyc.revision,
        )


def test_root_invalidation_cached_failure_recovery_and_error_precedence():
    dep = tree.Dependency("root-dep", 0)
    state, ctx, prod = _base_state(
        search_id="recover",
        checks=("objective",),
        objective_check="objective",
        root_score=10.0,
        dependencies=(dep,),
        root_dependencies=(dep,),
    )
    s_inv = tree.invalidate(state, "root-dep", expected_revision=state.revision)
    with pytest.raises(ValueError, match="Search root no longer has complete admissible evidence"):
        tree.accept(s_inv)
    assert tree._index(s_inv).accepted is None
    with pytest.raises(ValueError, match="Search root no longer has complete admissible evidence"):
        tree.accept(s_inv)

    new_dep = s_inv.dependencies[0]
    s_restored = replace(
        s_inv,
        candidates=(replace(s_inv.candidates[0], dependencies=(new_dep,)),),
    )
    s_att = tree.Attempt(
        "root-retry",
        "root-retry-exec",
        "r",
        "l",
        "recover",
        "root",
        _sha("root"),
        "objective",
        ctx,
        (new_dep,),
    )
    s_with_att = replace(s_restored, attempts=(*s_restored.attempts, s_att))
    with pytest.raises(ValueError, match="Search root"):
        tree.accept(s_with_att)
    assert tree._index(s_with_att).accepted is None
    s_done = tree.record_receipt(
        s_with_att,
        tree.Receipt(s_att, Verdict.PASS, _sha("root-retry-ev"), 12.0),
        expected_revision=s_with_att.revision,
    )
    assert tree.accept(s_done).candidate_id == "root"

    with pytest.raises(ValueError, match="Stale search revision"):
        tree.add_candidate(
            s_inv,
            tree.Candidate("bad", _sha("b"), "missing", prod),
            expected_revision=s_inv.revision + 5,
        )
    with pytest.raises(ValueError, match="Search root"):
        tree.add_candidate(
            s_inv,
            tree.Candidate("bad", _sha("b"), "missing", prod),
            expected_revision=s_inv.revision,
        )
    with pytest.raises(ValueError, match="Menu limits and available budget"):
        completion_menu(
            s_inv,
            (),
            available_budget=-1,
            available_jobs=1,
            max_targets=1,
            max_jobs=1,
        )
    with pytest.raises(ValueError, match="Search root"):
        completion_menu(
            s_inv,
            (Job("j", 1),),
            available_budget=10,
            available_jobs=1,
            max_targets=1,
            max_jobs=1,
        )


def test_score_ties_large_integers_signed_zero_and_root_tiebreak():
    state, ctx, prod = _base_state(
        search_id="ties-max",
        direction="maximize",
        root_id="m-root",
        root_score=10**20,
    )
    for cid, score in (("z-cand", 10**20), ("a-cand", 10**20), ("b-cand", 10**20 + 1)):
        state = _add(state, prod, cid, "m-root")
        state = _observe(state, ctx, cid, "quality", tag=cid)
        state = _observe(state, ctx, cid, "objective", objective=score, tag=cid)
    assert tree.accept(state).candidate_id == "b-cand"
    assert tree.verified_gain(state) == 1

    state_tie, ctx2, prod2 = _base_state(
        search_id="ties-zero",
        direction="minimize",
        root_id="z-root",
        root_score=0.0,
    )
    for cid, score in (("a-cand", -0.0), ("b-cand", 0)):
        state_tie = _add(state_tie, prod2, cid, "z-root")
        state_tie = _observe(state_tie, ctx2, cid, "quality", tag=cid)
        state_tie = _observe(state_tie, ctx2, cid, "objective", objective=score, tag=cid)
    assert tree.accept(state_tie).candidate_id == "z-root"
    assert tree.verified_gain(state_tie) == 0.0

    state_ovf, ctx3, prod3 = _base_state(
        search_id="ovf", direction="maximize", root_score=-1e308
    )
    state_ovf = _add(state_ovf, prod3, "huge")
    state_ovf = _observe(state_ovf, ctx3, "huge", "quality")
    state_ovf = _observe(state_ovf, ctx3, "huge", "objective", objective=1e308)
    with pytest.raises(ValueError, match="finite objective"):
        tree.verified_gain(state_ovf)


def test_completion_menu_wave_order_cross_prereqs_conflicts_and_size_four():
    state, _, prod = _base_state(search_id="dag-wave", max_candidates=20, max_attempts=80)
    for cid in ("a", "b", "c", "d"):
        state = _add(state, prod, cid)

    wave_jobs = (
        Job("z-prep", 1),
        Job("b-job", 2, "a", "objective", ("a-job",)),
        Job("c-job", 2, "b", "quality"),
        Job("a-job", 2, "a", "quality"),
        Job("d-job", 2, "b", "objective", ("c-job",)),
    )
    plans = completion_menu(
        state, wave_jobs, available_budget=20, available_jobs=10, max_targets=2, max_jobs=10
    )
    pair = next(p for p in plans if p.candidate_ids == ("a", "b"))
    assert pair.job_ids == ("a-job", "c-job", "b-job", "d-job")

    diamond_jobs = (
        Job("p0", 1),
        Job("p1", 1, prerequisites=("p0",)),
        Job("p2", 1, prerequisites=("p0",)),
        Job("p3", 1, prerequisites=("p1", "p2")),
        Job("b-q", 2, "b", "quality", ("p3",)),
        Job("b-o", 2, "b", "objective", ("b-q",)),
        Job("a-q", 2, "a", "quality", ("b-o",)),
        Job("a-o", 2, "a", "objective", ("a-q",)),
        Job("c-q", 2, "c", "quality", ("p1",), conflicts=("d-q",)),
        Job("c-o", 2, "c", "objective", ("c-q",)),
        Job("d-q", 2, "d", "quality", ("p2",)),
        Job("d-o", 2, "d", "objective", ("d-q",)),
    )
    for max_targets in (1, 2, 3, 4):
        forward = completion_menu(
            state,
            diamond_jobs,
            available_budget=30,
            available_jobs=20,
            max_targets=max_targets,
            max_jobs=20,
        )
        reversed_input = completion_menu(
            state,
            tuple(reversed(diamond_jobs)),
            available_budget=30,
            available_jobs=20,
            max_targets=max_targets,
            max_jobs=20,
        )
        assert forward == reversed_input
        assert all(not ({"c", "d"} <= set(p.candidate_ids)) for p in forward)

    singleton = completion_menu(
        state,
        diamond_jobs,
        available_budget=30,
        available_jobs=20,
        max_targets=1,
        max_jobs=20,
    )
    coupled = next(p for p in singleton if "a-o" in p.job_ids)
    assert coupled.candidate_ids == ("a", "b")
    assert coupled.cost == 12
    assert coupled.job_ids == ("p0", "p1", "p2", "p3", "b-q", "b-o", "a-q", "a-o")

    triples = completion_menu(
        state,
        diamond_jobs,
        available_budget=30,
        available_jobs=20,
        max_targets=4,
        max_jobs=20,
    )
    abc = next(p for p in triples if p.candidate_ids == ("a", "b", "c"))
    abd = next(p for p in triples if p.candidate_ids == ("a", "b", "d"))
    assert abc.cost == 16 and abd.cost == 16


@pytest.mark.parametrize("bundled", [True, False])
@pytest.mark.parametrize("draft_ahead", [True, False])
@pytest.mark.parametrize("refine_queries", [0, 1, 2, 6])
def test_vats_menu_bundled_unbundled_and_refine_queries_spy_parity(
    bundled, draft_ahead, refine_queries
):
    state, ctx, prod = _base_state(search_id="menu-parity", max_candidates=20, max_attempts=60)
    state = _add(state, prod, "a")
    state = _add(state, prod, "b")
    state = _add(state, prod, "c")
    state = _observe(state, ctx, "c", "quality", Verdict.FAIL)

    jobs = (
        Job("a:quality", 2, "a", "quality"),
        Job("a:objective", 4, "a", "objective"),
        Job("b:quality", 3, "b", "quality"),
        Job("b:objective", 5, "b", "objective"),
        Job("c:objective", 2, "c", "objective"),
    )
    settings = vats.Settings(
        10,
        2,
        2,
        2,
        10,
        64,
        1,
        3,
        100,
        refine_queries=refine_queries,
        draft_ahead=draft_ahead,
        bundled=bundled,
    )
    snap = _SpySnapshot([0.1, 0.5, 0.9, -0.1, 0.2, 0.3, -0.2, 0.4])
    actions = vats.menu(state, jobs, 40, settings, snap)

    assert actions[0] == vats.Action("accept")
    assert len({a.key for a in actions}) == len(actions)
    for action in actions:
        assert action.key == digest(asdict(action))

    if refine_queries >= 2:
        assert len(snap.calls) == 2
    else:
        assert snap.calls == []

    verify_jobs = [a.jobs for a in actions if a.kind == "verify"]
    if bundled:
        assert ("a:objective", "a:quality") in verify_jobs
        assert ("b:objective", "b:quality") in verify_jobs
        assert ("a:objective", "a:quality", "b:objective", "b:quality") in verify_jobs
        assert all("c:objective" not in j for j in verify_jobs)
    else:
        assert verify_jobs == [
            ("a:quality",),
            ("b:quality",),
            ("a:objective",),
            ("b:objective",),
        ]

    draft_parents = {a.parents for a in actions if a.kind == "draft"}
    if draft_ahead:
        assert ("a",) in draft_parents and ("b",) in draft_parents
    else:
        assert draft_parents == {("root",)}

    zero_actions = vats.menu(state, jobs, -5, settings, _SpySnapshot([0.0] * 8))
    assert zero_actions == (vats.Action("accept"),)


def _run_golden_n40_workload():
    ctx = tree.Context("c", "p", "v", "e", "w", "b", "q")
    prod = tree.Producer("snap", "rev", _sha("ctx"), _sha("hist"))
    dep_env = tree.Dependency("env", 0)
    dep_cache = tree.Dependency("cache", 0)
    contract = tree.Contract(
        "golden-n40",
        ctx,
        "snap",
        ("quality", "objective"),
        "objective",
        "maximize",
        max_candidates=60,
        max_depth=15,
        max_attempts=200,
    )
    root = tree.Candidate("root", _sha("root"), None, prod, (dep_env,))
    a0 = tree.Attempt(
        "a-root-0",
        "e-root-0",
        "r0",
        "l0",
        "golden-n40",
        "root",
        _sha("root"),
        "quality",
        ctx,
        (dep_env,),
    )
    a1 = tree.Attempt(
        "a-root-1",
        "e-root-1",
        "r1",
        "l1",
        "golden-n40",
        "root",
        _sha("root"),
        "objective",
        ctx,
        (dep_env,),
    )
    state = tree.initialize(
        contract,
        root,
        (
            tree.Receipt(a0, Verdict.PASS, _sha("r0")),
            tree.Receipt(a1, Verdict.PASS, _sha("r1"), 5.0),
        ),
        dependencies=(dep_env, dep_cache),
    )
    nodes = [root]
    late_att = None
    for i in range(1, 40):
        cid = f"c{i:02d}"
        parent_node = nodes[(i - 1) // 3]
        deps = tuple(
            dict.fromkeys((*parent_node.dependencies, *((dep_cache,) if i in (3, 7) else ())))
        )
        node = tree.Candidate(cid, _sha(cid), parent_node.candidate_id, prod, deps)
        state = tree.add_candidate(state, node, expected_revision=state.revision)
        nodes.append(node)
        if i <= 24:
            for k, chk in enumerate(("quality", "objective")):
                aid = f"att-{i}-{k}"
                att_deps = tuple(dict.fromkeys((*deps, *((dep_cache,) if i == 10 else ()))))
                att = tree.Attempt(
                    aid, aid, aid, aid, "golden-n40", cid, _sha(cid), chk, ctx, att_deps
                )
                state = tree.register_attempt(state, att, expected_revision=state.revision)
                if i == 10 and chk == "objective":
                    late_att = att
                    continue
                if i % 11 == 0 and chk == "quality":
                    state = tree.record_receipt(
                        state,
                        tree.Receipt(att, Verdict.FAIL, _sha(f"f-{i}")),
                        expected_revision=state.revision,
                    )
                    break
                if i == 14 and chk == "quality":
                    state = tree.record_receipt(
                        state,
                        tree.Receipt(att, Verdict.INCONCLUSIVE, _sha(f"inc-{i}")),
                        expected_revision=state.revision,
                    )
                    break
                score = float((i % 7) + 3) if chk == "objective" else None
                state = tree.record_receipt(
                    state,
                    tree.Receipt(att, Verdict.PASS, _sha(f"p-{i}-{k}"), score),
                    expected_revision=state.revision,
                )
    state = tree.invalidate(state, "cache", expected_revision=state.revision)
    state = tree.record_receipt(
        state,
        tree.Receipt(late_att, Verdict.PASS, _sha("late"), 99.0),
        expected_revision=state.revision,
    )

    jobs = [Job("setup", 2)]
    pending_cids = []
    for node in state.candidates:
        cid = node.candidate_id
        if not tree.candidate_valid(state, cid):
            continue
        if any(r.verdict == Verdict.FAIL for r in tree.evidence(state, cid).values()):
            continue
        missing = tree.missing_checks(state, cid)
        if not missing:
            continue
        pending_cids.append(cid)
        prev = "setup"
        for chk in missing:
            jid = f"{cid}:{chk}"
            prereqs = [prev]
            if len(pending_cids) == 3 and chk == missing[0]:
                prereqs.append(f"{pending_cids[0]}:objective")
            conflicts = (
                (f"{pending_cids[1]}:quality",)
                if len(pending_cids) == 4 and chk == missing[0]
                else ()
            )
            jobs.append(
                Job(jid, 2 if chk == "quality" else 4, cid, chk, tuple(prereqs), conflicts)
            )
            prev = jid
    jobs = tuple(jobs)

    plans = completion_menu(
        state, jobs, available_budget=50, available_jobs=120, max_targets=2, max_jobs=120
    )
    menus = {}
    weights = [0.1, 0.8, 0.9, -0.2, -0.1, 0.3, -0.05, 0.15]
    for da in (False, True):
        for bundled in (True, False):
            for rq in (0, 4):
                snap = _SpySnapshot(weights)
                settings = vats.Settings(
                    20,
                    2,
                    2,
                    2,
                    120,
                    128,
                    1,
                    2,
                    200,
                    refine_queries=rq,
                    draft_ahead=da,
                    bundled=bundled,
                )
                acts = vats.menu(state, jobs, 50, settings, snap)
                menus[f"da={da},b={bundled},rq={rq}"] = {
                    "actions": [
                        [a.kind, list(a.parents), a.depth, list(a.jobs), a.cost_ms, a.key]
                        for a in acts
                    ],
                    "calls": snap.calls,
                }
    return _canonical_sha256(
        {
            "state": records.encode(state),
            "accept": tree.accept(state).candidate_id,
            "gain": tree.verified_gain(state),
            "complete": [n.candidate_id for n in tree.complete_candidates(state)],
            "plans": [
                [list(p.candidate_ids), list(p.job_ids), p.cost, p.search_id, p.state_revision]
                for p in plans
            ],
            "menus": menus,
        }
    )


def _memory_control():
    class MemControl:
        def __init__(self):
            self.docs = {}

        def create(self, campaign, state):
            self.docs[campaign] = {
                "revision": 0,
                "state": copy.deepcopy(state),
                "cap_ms": 100000,
                "spent_ms": 0,
                "final_reserve_ms": 1000,
                "deadline": 1e18,
                "operations": {},
                "blocked": False,
                "final_claim": None,
                "final_result": None,
            }

        def read(self, campaign):
            return copy.deepcopy(self.docs[campaign])

        def recover_unstarted(self, campaign):
            return self.read(campaign)

        def available(self, doc):
            held = sum(
                op["cap_ms"] for op in doc["operations"].values() if op["status"] != "settled"
            )
            return doc["cap_ms"] - doc["spent_ms"] - held - doc["final_reserve_ms"]

        def update(self, campaign, revision, transition):
            doc = self.docs[campaign]
            doc["state"] = transition(doc["state"])
            doc["revision"] += 1

        def claim(
            self,
            campaign,
            revision,
            operation,
            *,
            category,
            cap_ms,
            domains=(),
            binding,
            transition=None,
        ):
            doc = self.docs[campaign]
            doc["operations"][operation] = {
                "category": category,
                "cap_ms": cap_ms,
                "binding": binding,
                "status": "claimed",
                "deadline": min(doc["deadline"], vats.time.time() + cap_ms / 1000),
            }
            if transition is not None:
                doc["state"] = transition(doc["state"])
            doc["revision"] += 1

        def launch(self, campaign, operation):
            op = self.docs[campaign]["operations"][operation]
            op["status"] = "launched"
            op["started_at"] = vats.time.time()
            return copy.deepcopy(op)

        def settle(
            self, campaign, operation, receipt, *, actual_ms, cleanup_verified,
            transition=None, on_expired=None,
        ):
            doc = self.docs[campaign]
            op = doc["operations"][operation]
            if op["status"] == "settled":
                return self.read(campaign)
            if vats.time.time() >= op["deadline"]:
                op["expired"] = True
            if actual_ms is not None and actual_ms > op["cap_ms"]:
                doc["blocked"] = True
            if actual_ms is None or cleanup_verified is not True:
                op["status"] = "unknown"
                doc["revision"] += 1
                return self.read(campaign)
            op["status"] = "settled"
            op["actual_ms"] = actual_ms
            op["receipt"] = receipt
            doc["spent_ms"] += actual_ms
            if op.get("expired") and on_expired is not None:
                transition = on_expired
            if transition is not None and not doc["blocked"]:
                doc["state"] = transition(doc["state"])
            doc["revision"] += 1
            return self.read(campaign)

    return MemControl()


@pytest.mark.parametrize("use_handler", [False, True])
def test_parity_control_keeps_expiry_across_unknown_and_replay(monkeypatch, use_handler):
    now = 1000.0
    monkeypatch.setattr(vats, "time", types.SimpleNamespace(time=lambda: now))
    control = _memory_control()
    control.create("camp", {"events": []})
    control.claim("camp", 0, "op", category="verify", cap_ms=1000, binding={})
    ticket = control.launch("camp", "op")
    now = ticket["deadline"]
    control.settle("camp", "op", {}, actual_ms=None, cleanup_verified=False)
    assert control.read("camp")["operations"]["op"]["status"] == "unknown"
    now -= 0.5

    def archive(state):
        return {"events": state["events"] + ["expired"]}

    for _ in range(2):
        control.settle(
            "camp", "op", {}, actual_ms=50, cleanup_verified=True,
            transition=lambda state: {"events": state["events"] + ["transition"]},
            on_expired=archive if use_handler else None,
        )
    doc = control.read("camp")
    assert doc["state"]["events"] == ["expired" if use_handler else "transition"]
    assert doc["spent_ms"] == 50


def _run_golden_search_configs(monkeypatch):
    class DetAdapter:
        identity = "golden-adapter-v1"

        def __init__(self):
            self.counter = 0

        def domains(self, kind, node, check):
            return ()

        def jobs(self, state):
            return tuple(
                Job(f"{n.candidate_id}:{chk}", 3 if chk == "q" else 5, n.candidate_id, chk)
                for n in state.candidates
                if tree.candidate_valid(state, n.candidate_id)
                and not any(
                    r.verdict == Verdict.FAIL for r in tree.evidence(state, n.candidate_id).values()
                )
                for chk in tree.missing_checks(state, n.candidate_id)
            )

        def draft(self, parent, state, snapshot, rng, operation, deadline):
            self.counter += 1
            cid = f"cand-{self.counter}"
            node = tree.Candidate(
                cid,
                _sha(cid),
                parent.candidate_id,
                tree.Producer(
                    state.contract.improver_snapshot, self.identity, _sha("c"), _sha("h")
                ),
                parent.dependencies,
            )
            return {
                "candidate": asdict(node),
                "choice": None,
                "cleanup_verified": True,
                "elapsed_ms": 2,
            }

        def verify(self, node, check, operation, deadline):
            h_int = int(node.artifact_digest[:4], 16)
            if check == "q":
                verdict = "FAIL" if (h_int % 5 == 0) else "PASS"
                return {
                    "verdict": verdict,
                    "objective": None,
                    "evidence_digest": _sha(f"{node.candidate_id}:q"),
                    "cleanup_verified": True,
                    "elapsed_ms": 3,
                }
            return {
                "verdict": "PASS",
                "objective": float((h_int % 30) - 5),
                "evidence_digest": _sha(f"{node.candidate_id}:obj"),
                "cleanup_verified": True,
                "elapsed_ms": 5,
            }

    monkeypatch.setattr(
        vats, "time", types.SimpleNamespace(monotonic=lambda: 0.0, time=lambda: 1000.0)
    )
    configs = [
        (True, True, 4, False),
        (True, False, 0, False),
        (False, True, 0, False),
        (False, False, 4, False),
        (True, True, 0, True),
    ]
    out = {}
    for bundled, da, rq, forced_accept in configs:
        seq = iter(range(1, 10000))
        monkeypatch.setattr(
            vats,
            "uuid",
            types.SimpleNamespace(
                uuid4=lambda s=seq: types.SimpleNamespace(hex=f"{next(s):032x}")
            ),
        )
        snap = _SpySnapshot([0.1, 0.8, 0.9, -0.2, -0.1, 0.3, -0.05, 0.15])
        snap_id = digest(snap.document())
        ctx = tree.Context("c", "p", "v", "e", "w", "b", "q")
        contract = tree.Contract(
            "s-golden", ctx, snap_id, ("q", "obj"), "obj", "maximize", 15, 4, 40
        )
        prod = tree.Producer(snap_id, "rev0", _sha("c"), _sha("h"))
        root = tree.Candidate("root", _sha("root"), None, prod)
        a0 = tree.Attempt("a0", "e0", "r0", "l0", "s-golden", "root", _sha("root"), "q", ctx)
        a1 = tree.Attempt("a1", "e1", "r1", "l1", "s-golden", "root", _sha("root"), "obj", ctx)
        init_state = tree.initialize(
            contract,
            root,
            (
                tree.Receipt(a0, Verdict.PASS, _sha("r0")),
                tree.Receipt(a1, Verdict.PASS, _sha("r1"), 5.0),
            ),
        )
        ctrl = _memory_control()
        ctrl.create("camp", {"searches": {}})
        settings = vats.Settings(
            8,
            2,
            2,
            2,
            40,
            64,
            1,
            2,
            500,
            refine_queries=rq,
            exploration=0.3,
            draft_ahead=da,
            bundled=bundled,
        )
        search = vats.Search(ctrl, "camp", "s-golden", snap, settings, DetAdapter())
        search.start(init_state, seed=42, collect=not forced_accept, forced=forced_accept)
        fa = vats.Action("accept").key if forced_accept else None
        rec = search.run(forced_action=fa)
        out[f"b={bundled},da={da},rq={rq},fa={forced_accept}"] = {
            "status": rec["status"],
            "stop_reason": rec["stop_reason"],
            "selected": rec["selected"],
            "gain": rec["gain"],
            "tree": rec["tree"],
            "trace_actions": [step["action"] for step in rec["trace"]],
            "trace_menus": [step["menu"] for step in rec["trace"]],
            "trace_features": [
                [round(x, 12) for x in step["features"]] for step in rec["trace"]
            ],
        }
    return _canonical_sha256(out)


class _UnhashableStr(str):
    __hash__ = None


def test_unhashable_str_subclass_attempt_id_matches_baseline_linear_behavior():
    gc.collect()
    before = len(tree._INDEX_CACHE)

    def run_case():
        dep = tree.Dependency("dep", 0)
        state0, ctx, prod = _base_state(
            search_id="unhash-att", dependencies=(dep,), root_dependencies=(dep,)
        )
        c1 = tree.Candidate("c1", _sha("c1"), "root", prod, (dep,))
        ua = tree.Attempt(
            _UnhashableStr("att-u"),
            "eu",
            "ru",
            "lu",
            "unhash-att",
            "root",
            _sha("root"),
            "check",
            ctx,
            (dep,),
        )
        state = replace(
            state0, candidates=(*state0.candidates, c1), attempts=(*state0.attempts, ua)
        )

        assert tree._index(state) is None
        assert tree.candidate(state, "root") == state0.candidates[0]
        assert tree.candidate(state, "c1") == c1
        assert tree.candidate(state, _UnhashableStr("root")) == state0.candidates[0]
        assert tree.candidate_valid(state, "root") is True
        assert tree.latest_attempt(state, "root", "check") == ua
        assert tree.latest_attempt(state, "root", "quality") == state0.attempts[0]
        assert list(tree.evidence(state, "root").keys()) == ["quality", "objective"]
        assert tree.missing_checks(state, "root") == ()
        assert tree.missing_checks(state, "c1") == ("quality", "objective")
        assert tree.complete_candidates(state) == (state0.candidates[0],)
        assert tree.accept(state) == state0.candidates[0]
        assert tree.verified_gain(state) == 0.0
        assert vats.depth(state, c1) == 1

        c2 = tree.Candidate("c2", _sha("c2"), "c1", prod, (dep,))
        s_added = tree.add_candidate(state, c2, expected_revision=state.revision)
        assert tree.candidate(s_added, "c2") == c2
        assert vats.depth(s_added, c2) == 2

        a_c1 = tree.Attempt(
            "a-c1", "e-c1", "r", "l", "unhash-att", "c1", _sha("c1"), "quality", ctx, (dep,)
        )
        s_reg = tree.register_attempt(state, a_c1, expected_revision=state.revision)
        assert tree.latest_attempt(s_reg, "c1", "quality") == a_c1

        u_rec = tree.Receipt(ua, Verdict.FAIL, _sha("u-fail"))
        s_rec = tree.record_receipt(state, u_rec, expected_revision=state.revision)
        assert u_rec in s_rec.receipts
        assert tree.record_receipt(s_rec, u_rec, expected_revision=s_rec.revision) is s_rec
        with pytest.raises(ValueError, match="Conflicting"):
            tree.record_receipt(
                s_rec,
                replace(u_rec, evidence_digest=_sha("u-conflict")),
                expected_revision=s_rec.revision,
            )

        with pytest.raises(TypeError):
            completion_menu(
                state, (), available_budget=10, available_jobs=5, max_targets=1, max_jobs=5
            )

    run_case()
    gc.collect()
    assert len(tree._INDEX_CACHE) == before


def test_unhashable_str_subclass_across_fields_queries_and_planning():
    dep = tree.Dependency("dep", 0)
    state0, ctx, prod = _base_state(
        search_id="unhash-all", dependencies=(dep,), root_dependencies=(dep,)
    )
    snap = _SpySnapshot([0.1] * 8)
    settings_da_f = vats.Settings(10, 2, 2, 2, 10, 32, 1, 2, 100, draft_ahead=False, bundled=True)
    settings_da_t = vats.Settings(10, 2, 2, 2, 10, 32, 1, 2, 100, draft_ahead=True, bundled=True)

    c1 = tree.Candidate("c1", _sha("c1"), "root", prod, (dep,))
    a_ek = tree.Attempt(
        "att-ek",
        _UnhashableStr("ek-u"),
        "r",
        "l",
        "unhash-all",
        "c1",
        _sha("c1"),
        "quality",
        ctx,
        (dep,),
    )
    r_ek = tree.Receipt(a_ek, Verdict.PASS, _sha("r-ek"))
    s_ek = replace(
        state0,
        candidates=(*state0.candidates, c1),
        attempts=(*state0.attempts, a_ek),
        receipts=(*state0.receipts, r_ek),
    )
    assert tree._index(s_ek) is None
    assert tree.evidence(s_ek, "c1") == {"quality": r_ek}
    assert tree.accept(s_ek) == state0.candidates[0]
    ek_jobs = (Job("c1:objective", 3, "c1", "objective"),)
    ek_plans = completion_menu(
        s_ek, ek_jobs, available_budget=10, available_jobs=5, max_targets=2, max_jobs=5
    )
    assert [p.candidate_ids for p in ek_plans] == [("c1",)]
    ek_menu = vats.menu(s_ek, ek_jobs, 10, settings_da_f, snap)
    assert ek_menu[0] == vats.Action("accept")
    assert any(a.kind == "verify" and a.jobs == ("c1:objective",) for a in ek_menu)

    c_u_inv = tree.Candidate(
        _UnhashableStr("c-inv"), _sha("ci"), "root", prod, (tree.Dependency("dep", 9),)
    )
    s_cid_inv = replace(state0, candidates=(*state0.candidates, c_u_inv))
    assert tree.candidate(s_cid_inv, "c-inv") == c_u_inv
    assert tree.candidate_valid(s_cid_inv, _UnhashableStr("c-inv")) is False
    assert completion_menu(
        s_cid_inv, (), available_budget=10, available_jobs=5, max_targets=1, max_jobs=5
    ) == ()
    assert vats.menu(s_cid_inv, (), 10, settings_da_t, snap)[0] == vats.Action("accept")

    c_u_fail = tree.Candidate(_UnhashableStr("c-fail"), _sha("cf"), "root", prod, (dep,))
    a_u_fail = tree.Attempt(
        "a-cf",
        "e-cf",
        "r",
        "l",
        "unhash-all",
        _UnhashableStr("c-fail"),
        _sha("cf"),
        "quality",
        ctx,
        (dep,),
    )
    r_u_fail = tree.Receipt(a_u_fail, Verdict.FAIL, _sha("rcf"))
    s_cid_fail = replace(
        state0,
        candidates=(*state0.candidates, c_u_fail),
        attempts=(*state0.attempts, a_u_fail),
        receipts=(*state0.receipts, r_u_fail),
    )
    menu_cf = vats.menu(s_cid_fail, (), 10, settings_da_t, snap)
    assert any(a.kind == "draft" and "c-fail" in a.parents for a in menu_cf)

    c_u_val = tree.Candidate(_UnhashableStr("c-val"), _sha("cv"), "root", prod, (dep,))
    s_cid_val = replace(state0, candidates=(*state0.candidates, c_u_val))
    assert tree.candidate(s_cid_val, "c-val") == c_u_val
    assert tree.accept(s_cid_val) == state0.candidates[0]
    with pytest.raises(TypeError):
        completion_menu(
            s_cid_val, (), available_budget=10, available_jobs=5, max_targets=1, max_jobs=5
        )

    c_up = tree.Candidate("c-up", _sha("cup"), _UnhashableStr("root"), prod, (dep,))
    c_up2 = tree.Candidate("c-up2", _sha("cup2"), "c-up", prod, (dep,))
    s_parent = replace(state0, candidates=(*state0.candidates, c_up, c_up2))
    assert vats.depth(s_parent, c_up) == 1
    assert vats.depth(s_parent, c_up2) == 2
    menu_pf = vats.menu(s_parent, (), 10, settings_da_f, snap)
    assert [a.parents for a in menu_pf if a.kind == "draft"] == [("root",), ("root",)]
    menu_pt = vats.menu(s_parent, (), 10, settings_da_t, snap)
    assert any(a.kind == "draft" and "c-up" in a.parents for a in menu_pt)

    s_root_u = replace(state0, root_id=_UnhashableStr("root"))
    assert tree.candidate(s_root_u, _UnhashableStr("root")) == state0.candidates[0]
    assert tree.complete_candidates(s_root_u) == (state0.candidates[0],)
    with pytest.raises(TypeError):
        tree.accept(s_root_u)

    a_chk = tree.Attempt(
        "att-chk",
        "ek-chk",
        "r",
        "l",
        "unhash-all",
        "root",
        _sha("root"),
        _UnhashableStr("extra"),
        ctx,
        (dep,),
    )
    s_chk = replace(state0, attempts=(*state0.attempts, a_chk))
    assert tree.latest_attempt(s_chk, "root", "extra") == a_chk
    assert tree.latest_attempt(s_chk, "root", _UnhashableStr("extra")) == a_chk
    assert tree.accept(s_chk) == state0.candidates[0]

    a_rec_u = tree.Attempt(
        _UnhashableStr("att-ru"),
        "ek-ru",
        "r",
        "l",
        "unhash-all",
        "c1",
        _sha("c1"),
        "quality",
        ctx,
        (dep,),
    )
    r_rec_u = tree.Receipt(a_rec_u, Verdict.PASS, _sha("r-ru"))
    s_rec_u = replace(
        state0,
        candidates=(*state0.candidates, c1),
        attempts=(*state0.attempts, a_rec_u),
        receipts=(*state0.receipts, r_rec_u),
    )
    assert tree.candidate(s_rec_u, "c1") == c1
    assert tree.latest_attempt(s_rec_u, "c1", "quality") == a_rec_u
    with pytest.raises(TypeError):
        tree.evidence(s_rec_u, "c1")

    s_dep_u = replace(
        state0, dependencies=(*state0.dependencies, tree.Dependency(_UnhashableStr("udep"), 0))
    )
    assert tree.candidate(s_dep_u, "root") == state0.candidates[0]
    assert tree.latest_attempt(s_dep_u, "root", "quality") == state0.attempts[0]
    with pytest.raises(TypeError):
        tree.candidate_valid(s_dep_u, "root")

    uprod = tree.Producer("snap", _UnhashableStr("rev-u"), _sha("c"), _sha("h"))
    c_uprod = tree.Candidate("c-up-prod", _sha("cuprod"), "root", uprod, (dep,))
    s_uprod = tree.add_candidate(state0, c_uprod, expected_revision=state0.revision)
    for idx_k, chk in enumerate(("quality", "objective")):
        att = tree.Attempt(
            f"up-{idx_k}",
            f"up-e-{idx_k}",
            "r",
            "l",
            "unhash-all",
            "c-up-prod",
            _sha("cuprod"),
            chk,
            ctx,
            (dep,),
        )
        s_uprod = tree.register_attempt(s_uprod, att, expected_revision=s_uprod.revision)
        obj = 9.0 if chk == "objective" else None
        s_uprod = tree.record_receipt(
            s_uprod,
            tree.Receipt(att, Verdict.PASS, _sha(f"up-{idx_k}"), obj),
            expected_revision=s_uprod.revision,
        )
    assert tree.accept(s_uprod) == c_uprod
    assert any(
        a.kind == "draft" and "c-up-prod" in a.parents
        for a in vats.menu(s_uprod, (), 10, settings_da_f, snap)
    )

    s_norm = tree.add_candidate(state0, c1, expected_revision=state0.revision)
    assert tree.candidate(s_norm, _UnhashableStr("root")) == state0.candidates[0]
    assert tree.candidate_valid(s_norm, _UnhashableStr("c1")) is True
    assert (
        tree.latest_attempt(s_norm, _UnhashableStr("root"), _UnhashableStr("quality"))
        == state0.attempts[0]
    )
    assert tree.missing_checks(s_norm, _UnhashableStr("c1")) == ("quality", "objective")

    s_norm_add = tree.add_candidate(
        s_norm,
        tree.Candidate(_UnhashableStr("c-new"), _sha("cn"), _UnhashableStr("root"), prod, (dep,)),
        expected_revision=s_norm.revision,
    )
    assert tree.candidate(s_norm_add, "c-new").candidate_id == "c-new"

    a_new_u = tree.Attempt(
        _UnhashableStr("a-new-u"),
        _UnhashableStr("e-new-u"),
        "r",
        "l",
        "unhash-all",
        _UnhashableStr("c1"),
        _sha("c1"),
        _UnhashableStr("quality"),
        ctx,
        (dep,),
    )
    s_norm_reg = tree.register_attempt(s_norm, a_new_u, expected_revision=s_norm.revision)
    assert tree.latest_attempt(s_norm_reg, "c1", "quality") == a_new_u
    r_new_u = tree.Receipt(a_new_u, Verdict.FAIL, _sha("rn"))
    s_norm_rec = tree.record_receipt(s_norm_reg, r_new_u, expected_revision=s_norm_reg.revision)
    assert r_new_u in s_norm_rec.receipts

    a_q = tree.Attempt(
        "ac1-q", "ec1-q", "r", "l", "unhash-all", "c1", _sha("c1"), "quality", ctx, (dep,)
    )
    a_o = tree.Attempt(
        "ac1-o", "ec1-o", "r", "l", "unhash-all", "c1", _sha("c1"), "objective", ctx, (dep,)
    )
    s_rr = tree.register_attempt(s_norm, a_q, expected_revision=s_norm.revision)
    s_rr = tree.record_receipt(
        s_rr,
        tree.Receipt(replace(a_q, candidate_id=_UnhashableStr("c1")), Verdict.PASS, _sha("rq")),
        expected_revision=s_rr.revision,
    )
    s_rr = tree.register_attempt(s_rr, a_o, expected_revision=s_rr.revision)
    s_rr = tree.record_receipt(
        s_rr,
        tree.Receipt(
            replace(a_o, check_id=_UnhashableStr("objective")), Verdict.PASS, _sha("ro"), 99.0
        ),
        expected_revision=s_rr.revision,
    )
    assert tree.accept(s_rr) == c1
    assert tree.verified_gain(s_rr) == 94.0

    bad_check_jobs = (Job("j-bad-chk", 2, "c1", _UnhashableStr("bad-check")),)
    with pytest.raises(ValueError, match="Unknown required check"):
        completion_menu(
            s_norm,
            bad_check_jobs,
            available_budget=10,
            available_jobs=5,
            max_targets=2,
            max_jobs=5,
        )
    for settings_chk in (
        settings_da_f,
        vats.Settings(10, 2, 2, 2, 10, 32, 1, 2, 100, draft_ahead=False, bundled=False),
    ):
        with pytest.raises(ValueError, match="Unknown required check"):
            vats.menu(s_norm, bad_check_jobs, 10, settings_chk, snap)

    cyc_u_a = tree.Candidate(_UnhashableStr("ua"), _sha("ua"), _UnhashableStr("ub"), prod, (dep,))
    cyc_u_b = tree.Candidate(_UnhashableStr("ub"), _sha("ub"), _UnhashableStr("ua"), prod, (dep,))
    s_cyc_u = replace(state0, candidates=(*state0.candidates, cyc_u_a, cyc_u_b))
    with pytest.raises(ValueError, match="Cyclic candidate parent"):
        vats.depth(s_cyc_u, cyc_u_a)


def test_golden_parity_against_pinned_baseline_a1972578_digests(monkeypatch):
    assert _run_golden_n40_workload() == GOLDEN_N40_WORKLOAD_SHA256
    assert _run_golden_search_configs(monkeypatch) == GOLDEN_SEARCH_RUNS_SHA256
