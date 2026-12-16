"""Run repeated, trusted A/B screens against a preloaded reference.

Tasks own the model, data, numerical policy and scoring. The manager controls
the dispatch lifetime, verification order and admission to result reuse.
"""

from ..records.verified_results import VerifiedResults


class ResidentStudy:
    def __init__(self, *, epoch, binding, activate, rank, gather, world_size):
        if type(world_size) is not int or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid rank or world size")
        self.results = VerifiedResults(epoch, binding)
        self.activate = activate
        self.rank = rank
        self.gather = gather
        self.world_size = world_size

    def run(self, request, *, check_state, load, screen, report):
        """Invoke a candidate under a reversible dispatch or return its original proof."""
        check_state()
        self.results.check_scope(request)
        fresh = request.get("fresh", False)
        if type(fresh) is not bool:
            raise ValueError("expected a boolean fresh flag")
        original = None if fresh or report is None else self.results.lookup(request)
        if original is not None:
            event = dict(event="result_reused", origin=original["request"]["job"])
            return dict(
                request=request,
                events=[event],
                reason=None,
                report=original["report"],
                origin=original,
            )

        events = []

        def emit(event, **facts):
            events.append(dict(event=event, **facts))

        with load() as candidate:
            check_state()
            with self.activate(candidate, request["sha256"], self.rank) as variant:
                reason, rows = screen(variant, emit)
            check_state()
            restored = self.gather(variant.restored)
            if len(restored) != self.world_size or not all(v is True for v in restored):
                raise RuntimeError("failed to restore all ranks")
            emit("rollback", ranks=restored)
        response = dict(request=request, events=events, reason=reason)
        if reason is None and report is None:
            # A diagnostic never earns a score and cannot satisfy a later screen.
            response["diagnostic"] = rows
        elif reason is None:
            result = report(rows)
            if result.get("candidate_sha256") != request["sha256"]:
                raise ValueError("misbound success report")
            if not fresh:
                self.results.retain(request, events, result)
            response["report"] = result
        return response


def paired_sweep(reference, candidate, *, sizes, pairs, seed, warmup, measure, compare, emit):
    """Alternate reference/candidate order. A failed pair discards the partial sweep."""
    if type(pairs) is not int or pairs < 2 or pairs % 2 or not sizes:
        raise ValueError("expected non-empty sizes and an even positive pair count")
    rows = []
    for n in sizes:
        for function in (reference, candidate):
            warmup(function, n, seed + n - 1)
        for i in range(pairs):
            order = "AB" if i % 2 == 0 else "BA"
            offset = seed + n + i
            results = {
                key: measure(reference if key == "A" else candidate, n, offset) for key in order
            }
            baseline, proposed = results["A"], results["B"]
            ok, metrics = compare(n, i, baseline[0], proposed[0])
            if not ok:
                emit("numerical_gate", size=n, trial=i)
                return "numerical_gate", []
            rows.append(
                dict(
                    n=n,
                    trial=i,
                    order=order,
                    seed=offset,
                    baseline_ms=baseline[1],
                    candidate_ms=proposed[1],
                    **metrics,
                )
            )
        emit("sweep_size", size=n, pairs=pairs)
    return None, rows
