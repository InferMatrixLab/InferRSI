"""Bounded exact completion-menu construction for offline VATS controls.

Costs are caller-supplied conservative integer bounds in one declared unit. A plan
is a proposal against a budget view, never a resource reservation or execution grant.
"""

from dataclasses import dataclass

from .search_tree import (
    _has_failed_evidence,
    _has_unsettled_attempts,
    accept,
    candidate_valid,
    missing_checks,
)


@dataclass(frozen=True)
class Job:
    job_id: str
    cost: int
    candidate_id: str | None = None
    check_id: str | None = None
    prerequisites: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            raise ValueError("Job identity must be nonempty")
        if type(self.cost) is not int or self.cost <= 0:
            raise ValueError("Job cost must be a known positive integer upper bound")
        if (self.candidate_id is None) != (self.check_id is None):
            raise ValueError("A check job needs both candidate and check identities")
        for value in (self.candidate_id, self.check_id):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("Check identity must be nonempty")
        for name in ("prerequisites", "conflicts"):
            if not isinstance(getattr(self, name), (tuple, list)):
                raise ValueError("Job relations must be ordered sequences")
            values = tuple(getattr(self, name))
            if (any(not isinstance(value, str) or not value.strip() for value in values)
                    or len(set(values)) != len(values) or self.job_id in values):
                raise ValueError("Job relations must be unique, nonempty, non-self identities")
            object.__setattr__(self, name, values)


@dataclass(frozen=True)
class Plan:
    candidate_ids: tuple[str, ...]
    job_ids: tuple[str, ...]
    cost: int
    search_id: str
    state_revision: int


def _completion_menu_with_singletons(
    state, jobs, *, available_budget, available_jobs, max_targets, max_jobs
):
    for value, minimum in ((available_budget, 0), (available_jobs, 0),
                           (max_targets, 1), (max_jobs, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError("Menu limits and available budget must be known integers")
    accept(state)
    # An invalidated in-flight job is still real work; only its owner can settle it.
    if _has_unsettled_attempts(state):
        raise ValueError("Settle the current work block before constructing another menu")
    jobs = tuple(jobs)
    if len(jobs) > max_jobs:
        raise ValueError("Job menu exceeds the declared enumeration bound")
    by_id = {job.job_id: job for job in jobs}
    if len(by_id) != len(jobs):
        raise ValueError("Duplicate job identity")
    checks = {}
    checks_set = frozenset(state.contract.checks)
    for job in jobs:
        if (job.prerequisites and any(p not in by_id for p in job.prerequisites)) or (
            job.conflicts and any(c not in by_id for c in job.conflicts)
        ):
            raise ValueError("Unknown job relation")
        if job.candidate_id is not None:
            candidate_valid(state, job.candidate_id)  # Reject unknown candidate IDs.
            try:
                unknown_check = job.check_id not in checks_set
            except TypeError:
                unknown_check = job.check_id not in state.contract.checks
            if unknown_check:
                raise ValueError("Unknown required check")
            pair = (job.candidate_id, job.check_id)
            if pair in checks:
                raise ValueError("Ambiguous jobs for one candidate check")
            checks[pair] = job.job_id

    levels = {}
    visiting = set()

    def compute_level(job_id):
        if job_id in visiting:
            raise ValueError("Cyclic job prerequisites")
        level = levels.get(job_id)
        if level is None:
            visiting.add(job_id)
            prereqs = by_id[job_id].prerequisites
            level = 0 if not prereqs else 1 + max(compute_level(p) for p in prereqs)
            visiting.remove(job_id)
            levels[job_id] = level
        return level

    for job in jobs:
        compute_level(job.job_id)

    ordered_jobs = sorted(jobs, key=lambda job: (levels[job.job_id], job.job_id))
    job_ids = tuple(job.job_id for job in ordered_jobs)
    job_costs = tuple(job.cost for job in ordered_jobs)
    bit_of = {jid: i for i, jid in enumerate(job_ids)}

    closure_masks = [0] * len(ordered_jobs)
    conflict_masks = [0] * len(ordered_jobs)
    check_jobs_mask = 0
    illegal_mask = 0
    for i, job in enumerate(ordered_jobs):
        bit = 1 << i
        mask = bit
        for prereq in job.prerequisites:
            mask |= closure_masks[bit_of[prereq]]
        closure_masks[i] = mask
        if job.conflicts:
            cmask = 0
            for other in job.conflicts:
                j = bit_of[other]
                cmask |= 1 << j
                conflict_masks[j] |= bit
            conflict_masks[i] |= cmask
        if job.candidate_id is not None:
            check_jobs_mask |= bit
            if not candidate_valid(state, job.candidate_id) or (
                job.check_id not in missing_checks(state, job.candidate_id)
            ):
                illegal_mask |= bit

    def mask_cost(mask):
        total = 0
        m = mask
        while m:
            lsb = m & -m
            total += job_costs[lsb.bit_length() - 1]
            m ^= lsb
        return total

    def mask_conflicts(mask):
        cmask = 0
        m = mask
        while m:
            lsb = m & -m
            cmask |= conflict_masks[lsb.bit_length() - 1]
            m ^= lsb
        return cmask

    raw_seeds = {}
    for node in state.candidates:
        cid = node.candidate_id
        if not candidate_valid(state, cid) or _has_failed_evidence(state, cid):
            continue
        missing = missing_checks(state, cid)
        if not missing or any((cid, check) not in checks for check in missing):
            continue
        if cid in raw_seeds:
            continue
        mask = 0
        for check in missing:
            mask |= closure_masks[bit_of[checks[(cid, check)]]]
        raw_seeds[cid] = mask, checks[(cid, missing[0])]

    remaining_attempts = state.contract.max_attempts - len(state.attempts)
    feasible = []
    seen_check_bits = 0
    disjoint_seed_checks = True
    for cid in sorted(raw_seeds):
        smask, _ = raw_seeds[cid]
        if smask & illegal_mask:
            continue
        job_count = smask.bit_count()
        if job_count > available_jobs:
            continue
        check_bits = smask & check_jobs_mask
        check_count = check_bits.bit_count()
        if check_count > remaining_attempts:
            continue
        scmask = mask_conflicts(smask)
        if scmask & smask:
            continue
        scost = mask_cost(smask)
        if scost > available_budget:
            continue
        if seen_check_bits & check_bits:
            disjoint_seed_checks = False
        else:
            seen_check_bits |= check_bits
        feasible.append((cid, smask, scmask, scost, job_count, check_count))

    n_seeds = len(feasible)
    if n_seeds == 0:
        return (), ()

    search_id = state.contract.search_id
    revision = state.revision
    seen_masks = set()
    plans = []
    singleton_plans = []

    # A completed candidate must include its first missing check. Each such
    # job belongs to just one candidate, so visit at most one seed per output
    # job. Check the entire seed: two targets can supply different halves.
    rank_by_job = {}
    if not disjoint_seed_checks:
        for rank, (cid, *_) in enumerate(feasible):
            _, job_id = raw_seeds[cid]
            rank_by_job[job_id] = rank

    def make_plan(mask, cost, targets):
        ids = []
        m = mask
        while m:
            lsb = m & -m
            ids.append(job_ids[lsb.bit_length() - 1])
            m ^= lsb
        if rank_by_job:
            completed = []
            for job_id in ids:
                rank = rank_by_job.get(job_id)
                if rank is not None:
                    required = feasible[rank][1]
                    if (required & mask) == required:
                        completed.append(rank)
            # Preserve feasible order independently of the job order.
            targets = tuple(feasible[i][0] for i in sorted(completed))
        return Plan(targets, tuple(ids), cost, search_id, revision)

    for cid, smask, _, scost, _, _ in feasible:
        if smask in seen_masks:
            continue
        seen_masks.add(smask)
        plan = make_plan(smask, scost, (cid,))
        plans.append(plan)
        singleton_plans.append(plan)

    max_size = min(max_targets, n_seeds)
    if max_size >= 2:
        for i in range(n_seeds):
            cid1, m1, cm1, cost1, cnt1, ccnt1 = feasible[i]
            for j in range(i + 1, n_seeds):
                cid2, m2, _, cost2, cnt2, ccnt2 = feasible[j]
                if cm1 & m2:
                    continue
                overlap = m1 & m2
                if not overlap:
                    if cnt1 + cnt2 > available_jobs or ccnt1 + ccnt2 > remaining_attempts:
                        continue
                    cost = cost1 + cost2
                    if cost > available_budget:
                        continue
                    union_mask = m1 | m2
                else:
                    union_mask = m1 | m2
                    if union_mask.bit_count() > available_jobs:
                        continue
                    if (union_mask & check_jobs_mask).bit_count() > remaining_attempts:
                        continue
                    cost = cost1 + cost2 - mask_cost(overlap)
                    if cost > available_budget:
                        continue
                if union_mask in seen_masks:
                    continue
                seen_masks.add(union_mask)
                plans.append(make_plan(union_mask, cost, (cid1, cid2)))

    if max_size >= 3:
        def _extend(start, slots_left, union_mask, union_cmask, union_cost, targets):
            if slots_left == 0:
                if union_mask in seen_masks:
                    return
                seen_masks.add(union_mask)
                plans.append(make_plan(union_mask, union_cost, targets))
                return
            limit = n_seeds - slots_left + 1
            for idx in range(start, limit):
                cid, m, cm, cost, _, _ = feasible[idx]
                if union_cmask & m:
                    continue
                overlap = union_mask & m
                new_cost = union_cost + cost - (mask_cost(overlap) if overlap else 0)
                if new_cost > available_budget:
                    continue
                new_mask = union_mask | m
                if new_mask.bit_count() > available_jobs:
                    continue
                if (new_mask & check_jobs_mask).bit_count() > remaining_attempts:
                    continue
                _extend(
                    idx + 1,
                    slots_left - 1,
                    new_mask,
                    union_cmask | cm,
                    new_cost,
                    (*targets, cid),
                )

        for size in range(3, max_size + 1):
            _extend(0, size, 0, 0, 0, ())

    plans.sort(key=lambda plan: (plan.cost, plan.job_ids))
    if max_size == 1:
        sorted_plans = tuple(plans)
        return sorted_plans, sorted_plans
    singleton_plans.sort(key=lambda plan: (plan.cost, plan.job_ids))
    return tuple(plans), tuple(singleton_plans)


def completion_menu(state, jobs, *, available_budget, available_jobs, max_targets, max_jobs):
    """Enumerate unions of up to max_targets completion seeds, retaining every feasible seed.

The caller must settle a synchronous work block first. Preparation jobs have no
candidate/check pair. Shared prerequisites are charged once per proposed plan;
conflicts prohibit co-scheduling even when only one side declares the relation.
"""
    return _completion_menu_with_singletons(
        state,
        jobs,
        available_budget=available_budget,
        available_jobs=available_jobs,
        max_targets=max_targets,
        max_jobs=max_jobs,
    )[0]
