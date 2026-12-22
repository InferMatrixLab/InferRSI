"""One review-only case contract for session, campaign and checkout dashboards."""
from __future__ import annotations

import math
from collections import Counter

LIMITS = {"allowed_use": "review_only", "eligible_for_evolver": False}
ROW_FIELDS = ("round", "candidate_id", "phase", "status", "decision", "verdict",
              "performance_verdict", "quality_verdict", "hypothesis", "rationale",
              "reason", "next_step", "ref")
SOURCES = ("managed", "campaign", "reconstructed", "simulated", "campaign-trace",
           "vats", "qwen-a2", "inkling", "profile", "native", "protocol", "example",
           "diagnostic", "exploratory")


def metric(name, value, unit, *, ref=None, **details):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite metric")
    return {"name": name, "value": value, "unit": unit, "ref": ref, "extensions": details}


def attempt(attempt_id, *, metrics=(), option_ids=(), knowledge_refs=(), **fields):
    """IDs identify occurrences. Repeated candidates may share a source or round."""
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ValueError("Missing attempt identity")
    core = {k: fields.pop(k, None) for k in ROW_FIELDS}
    return {"attempt_id": attempt_id, **core, "metrics": list(metrics),
            "option_ids": list(option_ids), "knowledge_refs": list(knowledge_refs),
            "extensions": fields}


def make_case(case_id, name, source, *, root=None, attempts=(), controls=(), search_path=None,
              profile=None, feedback=None, verification="unverified", verdict=None,
              split=None, exclusion_reasons=(), **details):
    if not case_id or source not in SOURCES:
        raise ValueError("Unknown case or source")
    attempts, controls = list(attempts), list(controls)
    ids = [r["attempt_id"] for r in attempts + controls]
    if len(ids) != len(set(ids)):
        raise ValueError("Ambiguous attempt identity")
    coverage = {
        "search": search_path["search_space"]["state"] if search_path else "unavailable",
        "profile": profile["source"] if profile else "unavailable",
        "attempts": len(attempts), "controls": len(controls),
        "measured_attempts": sum(bool(row["metrics"]) for row in attempts),
    }
    return {
        "kind": "case_trace", "schema_version": 1, "case_id": case_id, "name": name,
        "source": source, "root": root, **LIMITS, "split": split,
        "verification": verification, "verdict": verdict, "coverage": coverage,
        "exclusion_reasons": list(exclusion_reasons), "attempts": attempts, "controls": controls,
        "search_path": search_path, "profile": profile, "feedback": feedback,
        "extensions": details,
    }


def review(cases, *, sources=(), audit=None, checkout_head="local", prefer_search=False, **fields):
    """Never merge unrelated clocks and searches just because their positions match."""
    if not cases or len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Expected distinct case IDs. Select each case only once.")
    return {"schema_version": 2, "kind": "trace_review", **LIMITS, "cases": cases,
            "sources": list(sources), "audit": audit or {}, "checkout_head": checkout_head,
            "prefer_search": prefer_search, **fields}


def _attach_evaluations(attempts, evaluations):
    """Attach unique runs to proposals and retain every other evaluation separately."""
    counts = Counter(r["candidate_id"] for r in evaluations)
    runs = Counter(r["extensions"]["run_id"] for r in evaluations)
    proposals = {(r["round"], r["candidate_id"]): r for r in attempts}
    for row in evaluations:
        key = row["round"], row["candidate_id"]
        entry = proposals.get(key)
        run = row["extensions"]["run_id"]
        if entry is not None and run and runs[run] == counts[row["candidate_id"]] == 1:
            for field in ("metrics", "verdict", "quality_verdict", "status"):
                entry[field] = row[field]
            entry["extensions"]["run_id"] = run
            continue
        if entry is not None:
            # The native decision belongs to the proposal, not to each retry.
            row = {**row, "decision": None,
                   "extensions": {**row["extensions"], "binding": "ambiguous"}}
        attempts.append(row)


def from_search(path, *, profile=None, feedback=None, evaluations=()):
    source, campaign = path["source"], path["campaign_id"]
    rows = []
    for step in path["iterations"]:
        decision = step["decision"]
        for candidate in step["candidates"]:
            cid = candidate["candidate_id"]
            selected = cid is not None and decision.get("candidate_id") == cid
            aid = step.get("attempt_id") or f"round-{step['round']}:{cid}"
            scores = []
            if selected and decision.get("score") is not None:
                scores.append(metric("task_score", decision["score"], None, ref=aid))
            rows.append(attempt(
                aid, metrics=scores, status=decision.get("status") if selected else None,
                candidate_id=cid, round=step["round"], phase="search",
                decision=decision.get("outcome") if selected else None,
                verdict=decision.get("verdict") if selected else None,
                hypothesis=step.get("hypothesis"), rationale=step.get("rationale"),
                reason=decision.get("reason") if selected else None,
                next_step=step.get("next_step"),
                option_ids=candidate["option_ids"], knowledge_refs=step.get("knowledge_refs", []),
                why=candidate.get("why"), retry_of=step.get("retry_of"),
            ))
    if evaluations:
        _attach_evaluations(rows, evaluations)
    return make_case(
        f"{source}:{campaign}", campaign, source, search_path=path, attempts=rows,
        profile=profile, feedback=feedback, verification="simulated" if source == "simulated"
        else "retained", verdict=(path.get("final") or {}).get("verdict"),
        exclusion_reasons=["review_only"],
    )


def from_profile(profile):
    return make_case(f"profile:{profile['task_id']}", profile["label"], "profile",
                     profile=profile, verification=profile["source"],
                     exclusion_reasons=["timing_only"])


def _native_search(view):
    """Project the validated story without bodies, observations or measured annotations."""
    from .managed_search_path import _text

    story = view.get("story") or {}
    if story.get("state") != "present":
        return None

    def pick(row, *fields):
        return {k: row[k] for k in fields if k in row}

    captures, finds, reads = [], {}, []
    for row in story["retrievals"]:
        cid = row["context_id"]
        capture = {"context_id": cid, "state": row["state"], "query": None, "items": []}
        captures.append(capture)
        if row["state"] != "verified":
            continue
        request, retrieval = row.get("request") or {}, row.get("retrieval") or {}
        op = retrieval.get("entrypoint") if isinstance(retrieval, dict) else None
        if op not in ("find", "read", "collect", "knowledge search", "campaign capture-context"):
            op = "unknown"
        delivered = {(c["ref"], c["revision"]) for c in row.get("contexts", [])
                     if any(resource.get("bytes", 0) > 0 for resource in c["resources"])}
        rejected = {r["ref"]: _text(r["reason"]) for r in row.get("rejected_refs", [])}
        items = {}
        for item in row.get("items", []):
            ref, rev = item.get("ref"), item.get("revision")
            if (not isinstance(ref, str) or _text(ref) != ref or ref in items
                    or rev is not None and (not isinstance(rev, str) or _text(rev) != rev)):
                capture["state"] = "ambiguous"
                break
            items[ref] = {"ref": ref, "revision": rev, "title": _text(item.get("title")),
                          "delivered": (ref, rev) in delivered,
                          "declared_used": ref in row.get("used_refs", []),
                          "rejected_reason": rejected.get(ref)}
        if capture["state"] != "verified":
            continue
        pins = {(ref, hit["revision"]) for ref, hit in items.items() if hit["revision"]}
        link = request.get("search_ref")
        if not delivered <= pins or (op == "find" and (delivered or link is not None)):
            capture["state"] = "identity_mismatch"
            continue
        if op == "find":
            finds[f"knowledge/{cid}.json"] = (cid, pins)
        elif op == "read" or link is not None:
            reads.append((capture, link, pins))
        capture.update(entrypoint=op, query=_text(request.get("query")),
                       relevance=_text(request.get("relevance")), purpose=_text(row.get("purpose")),
                       items=list(items.values()))
    for capture, link, pins in reads:
        parent = finds.get(link) if isinstance(link, str) else None
        if (capture["entrypoint"] == "read" and parent and len(capture["items"]) == 1
                and pins and pins <= parent[1]):
            capture["search_context_id"] = parent[0]
        else:
            cid = capture["context_id"]
            capture.clear()
            capture.update(context_id=cid, state="search_binding_mismatch", query=None, items=[])

    space = story["search_space"]
    dims = []
    if space["state"] != "redacted":
        for dim in space["dimensions"]:
            options = [pick(o, "id", "description", "status", "reason", "source_refs")
                       for o in dim["options"]]
            dims.append({**pick(dim, "id", "name", "rationale"), "options": options})
    steps = []
    for step in story["iterations"]:
        candidates = [pick(c, "candidate_id", "option_ids", "why", "expected")
                      for c in step["candidates"]]
        if space["state"] == "redacted":
            for candidate in candidates:
                candidate["option_ids"] = []
        decision = pick(step["decision"], "outcome", "candidate_id", "reason")
        if ("candidate_id" in decision
                and decision["candidate_id"] not in {c["candidate_id"] for c in candidates}):
            return None
        steps.append({**pick(step, "round", "hypothesis", "rationale", "context_ids",
                             "knowledge_refs", "next_step"),
                      "candidates": candidates, "decision": decision})
    return {"campaign_id": view["campaign_id"], "goal": story["goal"]["statement"],
            "source": "simulated" if view.get("synthetic") else "campaign", **LIMITS,
            "search_space": {**pick(space, "state", "missing_reason"), "dimensions": dims},
            "retrievals": captures, "iterations": steps}


def native_review(source, view):
    """Convert a native dashboard snapshot into the same case envelope as the CLI."""
    managed = any(key in view for key in (
        "optimization_session", "service_optimization", "sequential_optimization"))
    if managed:
        from .managed_search_path import managed_path
        from .trace_review import managed_case

        try:
            path = managed_path(source)
            if path["campaign_id"] != view.get("campaign_id"):
                raise ValueError("Managed session changed during dashboard refresh")
            case = managed_case(source, path)
            return review([case], prefer_search=True)
        except (ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError):
            # A damaged session must not hide the native evidence diagnostics.
            pass
    name = view.get("campaign_id") or "Session"
    rows = []
    for i, row in enumerate(view.get("candidates", []), 1):
        metrics = []
        for key in ("baseline_median", "candidate_median", "improvement_pct"):
            value = row.get(key)
            if type(value) in (float, int) and math.isfinite(value):
                metrics.append(metric(key, value, "%" if key == "improvement_pct"
                                      else row.get("metric_unit")))
        rows.append(attempt(
            f"entry-{i}", round=row.get("round"), candidate_id=row.get("candidate_id"),
            status=row.get("state"), phase="evaluation", decision=row.get("decision"),
            verdict=row.get("verdict"), quality_verdict=row.get("quality"),
            hypothesis=row.get("title"), metrics=metrics, run_id=row.get("run_id"),
        ))
    if not managed:
        try:
            path = _native_search(view)
            case = from_search(path, evaluations=rows) if path else None
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            # Ambiguous narrative choices cannot suppress independent recorded runs.
            case = None
        if case:
            return review([case], prefer_search=True)
    case = make_case("native:" + name, name, "native", attempts=rows,
                     exclusion_reasons=["review_only"], synthetic=view.get("synthetic", False))
    return review([case])
