"""Offline Continuous Lane primitives (sibling of sync parallel_round).

Caller-driven open / claim / serve / status / drain — no round barrier.
Trunk HEAD advances only through a durable merge receipt, then a projected
head.json (contract: receipt is the sole promote commit point).

CPU / directory-digest substrate for #1197 M0. Device lease + confinement
binding is deferred; synthetic file metrics are not campaign evidence.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from fnmatch import fnmatch
from pathlib import Path

DIRECTIONS = {"lower", "higher"}


class CampaignPlanError(ValueError):
    """Campaign plan is inconsistent or unusable."""


def write_json(path: Path | str, value: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _tree_digest(root: Path) -> str:
    """Stable sha256 over relative paths + file bytes (skips __pycache__)."""
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.name.endswith(".pyc"):
            continue
        rel = path.relative_to(root).as_posix()
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
        files[rel] = hasher.hexdigest()
    return digest({"files": files})


def _refusal(**fields) -> dict:
    body = {"ok": False}
    body.update(fields)
    return body


def _segment(value: object) -> bool:
    return (
        isinstance(value, str)
        and value not in {"", ".", ".."}
        and not any(char in value for char in "/\\")
    )


def _match(path: str, patterns: list[str]) -> bool:
    return any(fnmatch(path, pattern) for pattern in patterns)


def _plan_path(campaign_dir: Path) -> Path:
    return campaign_dir / "campaign-plan.json"


def _head_path(campaign_dir: Path) -> Path:
    return campaign_dir / "head.json"


def _queue_path(campaign_dir: Path) -> Path:
    return campaign_dir / "merge-queue.json"


def _budget_path(campaign_dir: Path) -> Path:
    return campaign_dir / "budget.json"


def _ticket_path(campaign_dir: Path, ticket_id: str) -> Path:
    return campaign_dir / "tickets" / f"{ticket_id}.json"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_plan(campaign_dir: Path) -> dict:
    path = _plan_path(campaign_dir)
    if not path.is_file():
        raise CampaignPlanError("campaign-plan.json missing")
    return _read_json(path)


def _load_head(campaign_dir: Path) -> dict:
    path = _head_path(campaign_dir)
    if not path.is_file():
        raise CampaignPlanError("head.json missing")
    return _read_json(path)


def _load_queue(campaign_dir: Path) -> list[str]:
    path = _queue_path(campaign_dir)
    if not path.is_file():
        return []
    raw = _read_json(path)
    items = raw.get("tickets", [])
    if not isinstance(items, list):
        return []
    return [str(item) for item in items]


def _save_queue(campaign_dir: Path, tickets: list[str]) -> None:
    write_json(_queue_path(campaign_dir), {"tickets": tickets})


def _load_budget(campaign_dir: Path) -> dict:
    path = _budget_path(campaign_dir)
    if not path.is_file():
        return {"attempts": {}, "attempt_count": 0, "merge_count": 0}
    return _read_json(path)


def _save_budget(campaign_dir: Path, budget: dict) -> None:
    write_json(_budget_path(campaign_dir), budget)


def _lane(plan: dict, lane_id: str) -> dict:
    matches = [lane for lane in plan["lanes"] if lane["id"] == lane_id]
    if len(matches) != 1:
        raise CampaignPlanError(f"unknown lane: {lane_id}")
    return matches[0]


def _lane_busy(campaign_dir: Path, lane_id: str) -> bool:
    tickets_dir = campaign_dir / "tickets"
    if not tickets_dir.is_dir():
        return False
    for path in tickets_dir.glob("*.json"):
        ticket = _read_json(path)
        if ticket.get("lane_id") != lane_id:
            continue
        if ticket.get("status") in {"claimed", "measuring"}:
            return True
    return False


def read_tree_metric(tree: Path, metric_file: str) -> float:
    """Read a finite numeric metric from a relative file (CPU substrate)."""
    path = tree / metric_file
    if not path.is_file():
        raise ValueError(f"missing metric file: {metric_file}")
    text = path.read_text(encoding="utf-8").strip()
    value = float(text.splitlines()[0])
    if value != value:  # NaN
        raise ValueError("metric is NaN")
    return value


def _changed_relpaths(work: Path, base: Path, globs: list[str]) -> dict[str, Path]:
    """Map relative path -> work file for in-glob files that differ from base."""
    out: dict[str, Path] = {}
    for path in work.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(work).as_posix()
        if not _match(rel, globs):
            continue
        other = base / rel
        if other.is_file() and other.read_bytes() == path.read_bytes():
            continue
        out[rel] = path
    return out


def _stack_ticket_onto_head(
    head_tree: Path,
    base_tree: Path,
    work_tree: Path,
    globs: list[str],
    dest: Path,
) -> tuple[Path, list[str]]:
    """Copy HEAD, apply in-glob diffs from work vs claim base. Returns (dest, conflicts)."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(head_tree, dest, ignore=shutil.ignore_patterns("__pycache__"))
    changes = _changed_relpaths(work_tree, base_tree, globs)
    conflicts: list[str] = []
    # Conflict if HEAD already diverged on a path we also change and bytes differ
    # from both base and work in a way that two writers touched — for M0 single
    # ticket, conflict if head file differs from base and from work for same rel.
    for rel, src in changes.items():
        head_file = head_tree / rel
        base_file = base_tree / rel
        if head_file.is_file() and base_file.is_file():
            if (
                head_file.read_bytes() != base_file.read_bytes()
                and head_file.read_bytes() != src.read_bytes()
            ):
                conflicts.append(rel)
                continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    return dest, sorted(set(conflicts))


def _globs_overlap(left: list[str], right: list[str]) -> bool:
    for a in left:
        for b in right:
            if a == b:
                return True
            a_pref = a.rstrip("*").rstrip("/")
            b_pref = b.rstrip("*").rstrip("/")
            if a_pref and b_pref and (a_pref.startswith(b_pref) or b_pref.startswith(a_pref)):
                return True
    return False


def open_continuous_lane(
    spec: dict,
    seed: Path,
    campaign_dir: Path,
) -> dict:
    """Validate lanes, snapshot seed as HEAD gen 0, write campaign-plan.json."""
    if not isinstance(spec, dict):
        raise CampaignPlanError("campaign spec must be an object")
    if not seed.is_dir():
        raise CampaignPlanError(f"seed is not a directory: {seed}")
    lanes = spec.get("lanes")
    if not isinstance(lanes, list) or not lanes:
        raise CampaignPlanError("campaign needs at least one lane")
    metric = spec.get("metric")
    if (
        not isinstance(metric, dict)
        or metric.get("better") not in DIRECTIONS
        or not isinstance(metric.get("name"), str)
        or not metric["name"]
        or not isinstance(metric.get("file"), str)
        or not metric["file"]
    ):
        raise CampaignPlanError(
            "metric needs name, better (lower|higher), and file (relative path)"
        )
    threshold = float(metric.get("min_improvement_pct", 0))
    budget_total = spec.get("budget_total", 12)
    if type(budget_total) is not int or budget_total < 1:
        raise CampaignPlanError("budget_total must be a positive int")
    max_batch_size = int(spec.get("max_batch_size", 1))
    if max_batch_size < 1:
        raise CampaignPlanError("max_batch_size must be >= 1")

    seen: set[str] = set()
    normalized = []
    for lane in lanes:
        lane_id = lane.get("id")
        globs = lane.get("globs")
        if not _segment(lane_id) or lane_id in seen:
            raise CampaignPlanError("each lane needs a distinct id")
        if not isinstance(globs, list) or not globs or any(type(g) is not str for g in globs):
            raise CampaignPlanError(f"{lane_id} needs path globs")
        seen.add(lane_id)
        normalized.append({"id": lane_id, "globs": list(globs)})
    for index, lane in enumerate(normalized):
        for other in normalized[index + 1 :]:
            if _globs_overlap(lane["globs"], other["globs"]):
                raise CampaignPlanError(f"{lane['id']} overlaps {other['id']}")

    campaign_dir = campaign_dir.resolve()
    if campaign_dir.exists() and any(campaign_dir.iterdir()):
        raise CampaignPlanError(f"campaign_dir is not empty: {campaign_dir}")
    campaign_dir.mkdir(parents=True, exist_ok=True)
    (campaign_dir / "tickets").mkdir()
    (campaign_dir / "merges").mkdir()
    (campaign_dir / "work").mkdir()
    heads = campaign_dir / "heads"
    heads.mkdir()
    head0 = heads / "head_0000"
    shutil.copytree(seed, head0, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    head_digest = _tree_digest(head0)
    head_metric = read_tree_metric(head0, metric["file"])

    plan = {
        "campaign_id": spec.get("campaign_id") or f"cl-{uuid.uuid4().hex[:8]}",
        "metric": {
            "name": metric["name"],
            "better": metric["better"],
            "file": metric["file"],
            "min_improvement_pct": threshold,
        },
        "budget_total": budget_total,
        "max_batch_size": max_batch_size,
        "lanes": normalized,
        "seed_digest": head_digest,
    }
    plan["campaign_digest"] = digest(plan)
    write_json(_plan_path(campaign_dir), plan)
    write_json(
        _head_path(campaign_dir),
        {
            "digest": head_digest,
            "tree": str(head0.resolve()),
            "gen": 0,
            "metric": head_metric,
            "note": "seed",
        },
    )
    _save_queue(campaign_dir, [])
    _save_budget(campaign_dir, {"attempts": {}, "attempt_count": 0, "merge_count": 0})
    return {"ok": True, "plan": plan, "head": _load_head(campaign_dir)}


def claim_continuous_lane_ticket(campaign_dir: Path, lane_id: str) -> dict:
    """Fork current HEAD for an idle lane; bind base_digest at claim time."""
    campaign_dir = campaign_dir.resolve()
    plan = _load_plan(campaign_dir)
    head = _load_head(campaign_dir)
    lane = _lane(plan, lane_id)
    if _lane_busy(campaign_dir, lane_id):
        return _refusal(reason="lane busy", lane_id=lane_id)
    budget = _load_budget(campaign_dir)
    if budget["attempt_count"] >= plan["budget_total"]:
        # Allow claim only if we still have room for measure_budget_started later;
        # claim itself does not charge. Soft-stop when attempts already at cap.
        return _refusal(reason="budget exhausted", lane_id=lane_id)

    ticket_id = f"{lane_id}-{uuid.uuid4().hex[:8]}"
    work = campaign_dir / "work" / ticket_id
    base = campaign_dir / "work" / f"{ticket_id}.base"
    head_tree = Path(head["tree"])
    shutil.copytree(head_tree, work, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    shutil.copytree(head_tree, base, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    ticket = {
        "ticket_id": ticket_id,
        "lane_id": lane_id,
        "globs": list(lane["globs"]),
        "base_digest": head["digest"],
        "baseline_metric": head["metric"],
        "work_tree": str(work.resolve()),
        "base_tree": str(base.resolve()),
        "status": "claimed",
        "measure_budget_started": False,
        "metric": None,
        "result": None,
        "batch_id": None,
        "claimed_at": time.time(),
    }
    write_json(_ticket_path(campaign_dir, ticket_id), ticket)
    return {"ok": True, "ticket": ticket, "head": head}


def mark_measure_budget_started(campaign_dir: Path, ticket_id: str) -> dict:
    """Durable attempt charge point (lease held / about to measure)."""
    campaign_dir = campaign_dir.resolve()
    path = _ticket_path(campaign_dir, ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    ticket = _read_json(path)
    if ticket.get("measure_budget_started"):
        return {"ok": True, "ticket": ticket, "charged": False}
    plan = _load_plan(campaign_dir)
    budget = _load_budget(campaign_dir)
    if budget["attempt_count"] >= plan["budget_total"]:
        return _refusal(reason="budget exhausted", ticket_id=ticket_id)
    ticket["measure_budget_started"] = True
    ticket["status"] = "measuring"
    budget["attempts"][ticket_id] = True
    budget["attempt_count"] = len(budget["attempts"])
    write_json(path, ticket)
    _save_budget(campaign_dir, budget)
    return {"ok": True, "ticket": ticket, "charged": True, "budget": budget}


def serve_continuous_lane_ticket(campaign_dir: Path, ticket_id: str) -> dict:
    """Measure work tree vs claim-bound baseline; PASS enqueues for merge."""
    campaign_dir = campaign_dir.resolve()
    plan = _load_plan(campaign_dir)
    path = _ticket_path(campaign_dir, ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    ticket = _read_json(path)
    if ticket.get("status") not in {"claimed", "measuring"}:
        return _refusal(reason=f"ticket not servable: {ticket.get('status')}", ticket=ticket)

    if not ticket.get("measure_budget_started"):
        started = mark_measure_budget_started(campaign_dir, ticket_id)
        if not started.get("ok"):
            return started
        ticket = started["ticket"]

    metric_file = plan["metric"]["file"]
    better = plan["metric"]["better"]
    threshold = float(plan["metric"]["min_improvement_pct"])
    work = Path(ticket["work_tree"])
    try:
        metric = read_tree_metric(work, metric_file)
    except ValueError as exc:
        ticket["status"] = "failed"
        ticket["result"] = "failed"
        ticket["error"] = str(exc)
        write_json(path, ticket)
        return {"ok": True, "ticket": ticket, "enqueued": False}

    baseline = float(ticket["baseline_metric"])
    if baseline == 0:
        delta_pct = 0.0 if metric == 0 else float("-inf")
    elif better == "lower":
        delta_pct = (metric - baseline) / abs(baseline) * 100.0
    else:
        delta_pct = (baseline - metric) / abs(baseline) * 100.0
    # Strictly better than claim baseline by at least threshold (0 ⇒ any improvement).
    passed = delta_pct < -abs(threshold)
    ticket["metric"] = metric
    ticket["delta_pct"] = delta_pct
    if passed:
        ticket["status"] = "queued_merge"
        ticket["result"] = "pass"
        queue = _load_queue(campaign_dir)
        if ticket_id not in queue:
            queue.append(ticket_id)
            _save_queue(campaign_dir, queue)
        enqueued = True
    else:
        ticket["status"] = "retain"
        ticket["result"] = "retain"
        enqueued = False
    write_json(path, ticket)
    return {"ok": True, "ticket": ticket, "enqueued": enqueued}


def continuous_lane_ticket_status(campaign_dir: Path, ticket_id: str) -> dict:
    path = _ticket_path(campaign_dir.resolve(), ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    return {"ok": True, "ticket": _read_json(path)}


def cancel_continuous_lane_ticket(campaign_dir: Path, ticket_id: str) -> dict:
    """Cancel before measure_budget_started → 0 attempt charge."""
    campaign_dir = campaign_dir.resolve()
    path = _ticket_path(campaign_dir, ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    ticket = _read_json(path)
    if ticket.get("measure_budget_started"):
        return _refusal(reason="already charged", ticket=ticket)
    if ticket.get("status") not in {"claimed"}:
        return _refusal(reason=f"cannot cancel: {ticket.get('status')}", ticket=ticket)
    ticket["status"] = "discarded"
    ticket["result"] = "cancelled"
    write_json(path, ticket)
    return {"ok": True, "ticket": ticket, "attempt_charged": False}


def _beats_head(metric: float, head_metric: float, better: str, threshold: float) -> bool:
    if head_metric == 0:
        delta = 0.0 if metric == 0 else float("-inf")
    elif better == "lower":
        delta = (metric - head_metric) / abs(head_metric) * 100.0
    else:
        delta = (head_metric - metric) / abs(head_metric) * 100.0
    return delta < -abs(threshold)


def drain_continuous_lane_merge(
    campaign_dir: Path,
    *,
    max_batch_size: int | None = None,
) -> dict:
    """Drain merge queue: apply, stack_measure, receipt first, then project HEAD."""
    campaign_dir = campaign_dir.resolve()
    plan = _load_plan(campaign_dir)
    head = _load_head(campaign_dir)
    queue = _load_queue(campaign_dir)
    if not queue:
        return {"ok": True, "drained": False, "reason": "empty", "head": head}

    batch_limit = int(plan.get("max_batch_size", 1) if max_batch_size is None else max_batch_size)
    if batch_limit < 1:
        batch_limit = 1

    chosen: list[dict] = []
    deferred: list[str] = []
    for ticket_id in queue:
        path = _ticket_path(campaign_dir, ticket_id)
        if not path.is_file():
            continue
        ticket = _read_json(path)
        if ticket.get("status") != "queued_merge":
            continue
        if any(_globs_overlap(ticket["globs"], c["globs"]) for c in chosen):
            deferred.append(ticket_id)
            continue
        chosen.append(ticket)
        if len(chosen) >= batch_limit:
            # remainder stay deferred
            rest = [t for t in queue if t not in {c["ticket_id"] for c in chosen} and t not in deferred]
            deferred.extend(rest)
            break
    else:
        rest = [t for t in queue if t not in {c["ticket_id"] for c in chosen} and t not in deferred]
        deferred.extend(rest)

    if not chosen:
        return {"ok": True, "drained": False, "reason": "no_compatible", "head": head}

    merge_seq = f"m{int(time.time() * 1000):x}"
    head_tree = Path(head["tree"])
    work_root = campaign_dir / "work"
    stacked = work_root / f"stack_{merge_seq}"
    if stacked.exists():
        shutil.rmtree(stacked)
    shutil.copytree(head_tree, stacked, ignore=shutil.ignore_patterns("__pycache__", ".git"))
    conflicts: list[str] = []
    for ticket in chosen:
        changes = _changed_relpaths(
            Path(ticket["work_tree"]), Path(ticket["base_tree"]), list(ticket["globs"])
        )
        for rel, src in changes.items():
            head_file = head_tree / rel
            base_file = Path(ticket["base_tree"]) / rel
            if head_file.is_file() and base_file.is_file():
                if (
                    head_file.read_bytes() != base_file.read_bytes()
                    and head_file.read_bytes() != src.read_bytes()
                ):
                    conflicts.append(rel)
                    continue
            target = stacked / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
    conflicts = sorted(set(conflicts))

    member_ids = [t["ticket_id"] for t in chosen]
    if conflicts:
        receipt = {
            "merge_seq": merge_seq,
            "target_head_digest": head["digest"],
            "members": member_ids,
            "verdict": "discard_members",
            "close_metric_source": None,
            "new_head_digest": None,
            "conflicts": conflicts,
            "reason": f"apply_failed:{','.join(conflicts)}",
        }
        write_json(campaign_dir / "merges" / f"{merge_seq}.json", receipt)
        for ticket in chosen:
            ticket["status"] = "apply_failed"
            ticket["result"] = "apply_failed"
            ticket["batch_id"] = merge_seq
            write_json(_ticket_path(campaign_dir, ticket["ticket_id"]), ticket)
        remaining = deferred
        _save_queue(campaign_dir, remaining)
        return {
            "ok": True,
            "drained": True,
            "promoted": False,
            "receipt": receipt,
            "head": head,
        }

    metric_file = plan["metric"]["file"]
    better = plan["metric"]["better"]
    threshold = float(plan["metric"]["min_improvement_pct"])
    close_metric = read_tree_metric(stacked, metric_file)
    promoted = _beats_head(close_metric, float(head["metric"]), better, threshold)
    new_digest = _tree_digest(stacked) if promoted else None

    receipt = {
        "merge_seq": merge_seq,
        "target_head_digest": head["digest"],
        "members": member_ids,
        "close_metric": close_metric,
        "close_metric_source": "stack_measure",
        "stacked_delta_vs_head": None,
        "verdict": "promote" if promoted else "retain",
        "new_head_digest": new_digest,
        "conflicts": [],
        "reason": "promoted" if promoted else "stack_not_better",
    }
    # Durable commit point: receipt before HEAD projection.
    write_json(campaign_dir / "merges" / f"{merge_seq}.json", receipt)

    if promoted and new_digest is not None:
        gen = int(head["gen"]) + 1
        dest = campaign_dir / "heads" / f"head_{gen:04d}"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(stacked, dest, ignore=shutil.ignore_patterns("__pycache__"))
        head = {
            "digest": new_digest,
            "tree": str(dest.resolve()),
            "gen": gen,
            "metric": close_metric,
            "note": f"merge:{merge_seq}",
            "merge_seq": merge_seq,
        }
        write_json(_head_path(campaign_dir), head)
        budget = _load_budget(campaign_dir)
        budget["merge_count"] = int(budget.get("merge_count", 0)) + 1
        _save_budget(campaign_dir, budget)
        for ticket in chosen:
            ticket["status"] = "merged"
            ticket["result"] = "merged"
            ticket["batch_id"] = merge_seq
            write_json(_ticket_path(campaign_dir, ticket["ticket_id"]), ticket)
    else:
        for ticket in chosen:
            ticket["status"] = "discarded"
            ticket["result"] = "discarded"
            ticket["batch_id"] = merge_seq
            write_json(_ticket_path(campaign_dir, ticket["ticket_id"]), ticket)

    _save_queue(campaign_dir, deferred)
    return {
        "ok": True,
        "drained": True,
        "promoted": promoted,
        "receipt": receipt,
        "head": _load_head(campaign_dir),
        "deferred": deferred,
    }
