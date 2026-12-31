"""Offline Continuous Lane primitives (sibling of sync parallel_round).

Caller-driven open / claim / narrow / serve / status / drain — no round barrier.
Trunk HEAD advances only through a durable merge receipt, then a projected
head.json (contract: receipt is the sole promote commit point).

CPU / directory-digest substrate for #1197 M0. Device lease + confinement
binding is deferred; synthetic file metrics are not campaign evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
import uuid
from contextlib import contextmanager
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl

DIRECTIONS = {"lower", "higher"}
# Finite sentinel for zero-baseline deltas (JSON-safe; never ±inf/NaN).
_ZERO_BASE_DELTA = 1.0e12


class CampaignPlanError(ValueError):
    """Campaign plan is inconsistent or unusable."""


def write_json(path: Path | str, value: object) -> None:
    """Atomic JSON write (temp file + os.replace) to avoid torn concurrent reads."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, target)


def digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _tree_noise(path: Path, root: Path) -> bool:
    """Skip ephemeral / VCS paths consistently across digest, scan, and copy."""
    if "__pycache__" in path.parts or path.name.endswith(".pyc"):
        return True
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    return ".git" in parts or path.name == ".git"


def _tree_copy_ignore(directory: str, names: list[str]) -> set[str]:
    """shutil.copytree ignore: match ``_tree_noise`` (``__pycache__`` / ``.git``)."""
    ignored = set(shutil.ignore_patterns("__pycache__", ".git", "*.pyc")(directory, names))
    return ignored


def _tree_digest(root: Path) -> str:
    """Stable sha256 over relative paths + file bytes (skips ``_tree_noise``)."""
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or _tree_noise(path, root):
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


def _ticket_attempt_charged(campaign_dir: Path, ticket_id: str, ticket: dict | None = None) -> bool:
    if ticket and ticket.get("measure_budget_started"):
        return True
    return ticket_id in _load_budget(campaign_dir).get("attempts", {})


def _segment(value: object) -> bool:
    return (
        isinstance(value, str)
        and value not in {"", ".", ".."}
        and not any(char in value for char in "/\\")
    )


def _match(path: str, patterns: list[str]) -> bool:
    return any(fnmatch(path, pattern) for pattern in patterns)


def _ticket_globs_are_literal(ticket: dict) -> bool:
    """Narrowed ownership stores exact relative paths, not fnmatch patterns."""
    return bool(ticket.get("globs_narrowed"))


def _path_in_scope(path: str, globs: list[str], *, literal: bool) -> bool:
    if literal:
        return path in globs
    return _match(path, globs)


def _plan_path(campaign_dir: Path) -> Path:
    return campaign_dir / "campaign-plan.json"


def _head_path(campaign_dir: Path) -> Path:
    return campaign_dir / "head.json"


def _queue_path(campaign_dir: Path) -> Path:
    return campaign_dir / "merge-queue.json"


def _budget_path(campaign_dir: Path) -> Path:
    return campaign_dir / "budget.json"


def _lock_path(campaign_dir: Path) -> Path:
    return campaign_dir / ".campaign.lock"


def _drain_lease_path(campaign_dir: Path, merge_seq: int) -> Path:
    return campaign_dir / "work" / f"drain_m{int(merge_seq):04d}.lease"


def _claim_lease_path(campaign_dir: Path, ticket_id: str) -> Path:
    return campaign_dir / "work" / f"claim_{ticket_id}.lease"


def _fd_lock_exclusive(fd: int, *, non_blocking: bool = False) -> None:
    """Platform flock / msvcrt exclusive lock (raises OSError if NB + contended)."""
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        if non_blocking:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.01)
    flags = fcntl.LOCK_EX | fcntl.LOCK_NB if non_blocking else fcntl.LOCK_EX
    fcntl.flock(fd, flags)


def _fd_unlock(fd: int) -> None:
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _drain_lease_live(campaign_dir: Path, merge_seq: int) -> bool:
    """True if another process holds the exclusive drain lease for merge_seq."""
    path = _drain_lease_path(campaign_dir, merge_seq)
    if not path.is_file():
        return False
    with path.open("a+", encoding="utf-8") as handle:
        try:
            _fd_lock_exclusive(handle.fileno(), non_blocking=True)
        except (BlockingIOError, OSError):
            return True
        _fd_unlock(handle.fileno())
        return False


def _claim_lease_live(campaign_dir: Path, ticket_id: str) -> bool:
    """True if another process holds the exclusive claim-fork lease."""
    path = _claim_lease_path(campaign_dir, ticket_id)
    if not path.is_file():
        return False
    with path.open("a+", encoding="utf-8") as handle:
        try:
            _fd_lock_exclusive(handle.fileno(), non_blocking=True)
        except (BlockingIOError, OSError):
            return True
        _fd_unlock(handle.fileno())
        return False


def _cleanup_abandoned_claim_trees(campaign_dir: Path, ticket: dict, ticket_id: str) -> None:
    """Remove only the managed trees of an abandoned claim."""
    managed = _managed_claim_trees(campaign_dir, ticket_id)
    if managed is None:
        return
    work, base = managed
    for key, expected in (("work_tree", work), ("base_tree", base)):
        raw = ticket.get(key)
        if not raw:
            continue
        try:
            if Path(os.path.abspath(raw)) != expected:
                return
        except OSError:
            return
    if _path_is_dir_alias(work) or _path_is_dir_alias(base):
        return
    lease = _claim_lease_path(campaign_dir, ticket_id)
    if lease.is_file():
        lease.unlink(missing_ok=True)
    for tree in (work, base):
        if tree.exists() and not tree.is_symlink():
            shutil.rmtree(tree, ignore_errors=True)


def _managed_claim_trees(campaign_dir: Path, ticket_id: str) -> tuple[Path, Path] | None:
    """Derive lexical work/base paths from ticket_id under resolved work/."""
    if not ticket_id or ticket_id != Path(ticket_id).name or "/" in ticket_id or "\\" in ticket_id:
        return None
    work_root = (campaign_dir / "work").resolve()
    work = work_root / ticket_id
    base = work_root / f"{ticket_id}.base"
    return work, base


def _path_is_dir_alias(path: Path) -> bool:
    """True if path is a symlink or resolves to a different directory."""
    if path.is_symlink():
        return True
    if not path.exists():
        return False
    try:
        return Path(os.path.realpath(path)) != path
    except OSError:
        return True


def _reclaim_orphan_claim_placeholders(campaign_dir: Path) -> int:
    """Drop unbound claim placeholders whose claim lease is gone.

    ``claim`` releases the lease when it returns, so a bound ``claimed`` ticket
    is owned by the live caller even with no lease. Recovery must not drop that
    ticket by age: a long edit would otherwise lose the work tree. A crash after
    ``base_digest`` is written leaves the lane busy until the caller cancels.
    A charged ticket whose baseline was never bound is failed once its claim
    lease is gone, so recovery can free the lane without measuring.
    """
    tickets_dir = campaign_dir / "tickets"
    if not tickets_dir.is_dir():
        return 0
    reclaimed = 0
    for path in list(tickets_dir.glob("*.json")):
        ticket = _read_json(path)
        tid = str(ticket.get("ticket_id") or "")
        if (
            not ticket.get("base_digest")
            and ticket.get("status") in {"claimed", "measuring"}
            and tid
            and not _claim_lease_live(campaign_dir, tid)
            and _ticket_attempt_charged(campaign_dir, tid, ticket)
        ):
            expected_ticket = tickets_dir / f"{tid}.json"
            if path.resolve() != expected_ticket.resolve():
                # A stray copy must not fail or delete the ticket it names.
                ticket["status"] = "discarded"
                ticket["result"] = "reclaim_ticket_file_mismatch"
                write_json(path, ticket)
                reclaimed += 1
                continue
            _fail_charged_ticket(
                path,
                ticket,
                "charged claim baseline was never bound",
                attempt_charged=True,
            )
            _cleanup_abandoned_claim_trees(campaign_dir, ticket, tid)
            reclaimed += 1
            continue
        if ticket.get("status") != "claimed" or ticket.get("base_digest"):
            continue
        if not tid or _claim_lease_live(campaign_dir, tid):
            continue
        expected_ticket = tickets_dir / f"{tid}.json"
        if path.resolve() != expected_ticket.resolve():
            ticket["status"] = "discarded"
            ticket["result"] = "reclaim_ticket_file_mismatch"
            write_json(path, ticket)
            reclaimed += 1
            continue
        managed = _managed_claim_trees(campaign_dir, tid)
        if managed is None:
            ticket["status"] = "discarded"
            ticket["result"] = "reclaim_bad_ticket_id"
            write_json(path, ticket)
            reclaimed += 1
            continue
        work, base = managed
        mismatch = False
        for key, expected in (("work_tree", work), ("base_tree", base)):
            raw = ticket.get(key)
            if not raw:
                continue
            try:
                recorded_path = Path(os.path.abspath(raw))
            except OSError:
                mismatch = True
                break
            if recorded_path != expected:
                mismatch = True
                break
        if mismatch:
            ticket["status"] = "discarded"
            ticket["result"] = "reclaim_path_mismatch"
            write_json(path, ticket)
            reclaimed += 1
            continue
        if _path_is_dir_alias(work) or _path_is_dir_alias(base):
            # Ambiguous ownership — free lane, delete nothing.
            ticket["status"] = "discarded"
            ticket["result"] = "reclaim_path_alias"
            write_json(path, ticket)
            reclaimed += 1
            continue
        path.unlink(missing_ok=True)
        lease = _claim_lease_path(campaign_dir, tid)
        if lease.is_file():
            lease.unlink(missing_ok=True)
        for tree in (work, base):
            if tree.exists() and not tree.is_symlink():
                shutil.rmtree(tree, ignore_errors=True)
        reclaimed += 1
    return reclaimed


def _ticket_path(campaign_dir: Path, ticket_id: str) -> Path:
    return campaign_dir / "tickets" / f"{ticket_id}.json"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _campaign_lock(campaign_dir: Path) -> Iterator[None]:
    """Exclusive lock for budget / queue / merge_seq mutations."""
    path = _lock_path(campaign_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        _fd_lock_exclusive(handle.fileno())
        try:
            yield
        finally:
            _fd_unlock(handle.fileno())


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
        return {
            "attempts": {},
            "attempt_count": 0,
            "merge_count": 0,
            "next_merge_seq": 1,
        }
    data = _read_json(path)
    data.setdefault("next_merge_seq", 1)
    return data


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
        if ticket.get("status") in {"claimed", "measuring", "merging"}:
            return True
    return False


def read_tree_metric(tree: Path, metric_file: str) -> float:
    """Read a finite numeric metric from a relative file (CPU substrate)."""
    path = tree / metric_file
    if not path.is_file():
        raise ValueError(f"missing metric file: {metric_file}")
    text = path.read_text(encoding="utf-8").strip()
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"empty metric file: {metric_file}")
    value = float(lines[0])
    if not math.isfinite(value):  # NaN / +inf / -inf never persist JSON-safe
        raise ValueError("metric is not finite")
    return value


def _delta_pct(metric: float, baseline: float, better: str) -> float:
    """Percent change vs baseline; negative means better under the gate.

    Zero baseline cannot form a ratio; use a finite signed sentinel so JSON
    stays compliant and regressions are never misclassified as PASS.
    """
    if baseline == 0.0:
        if metric == 0.0:
            return 0.0
        if better == "lower":
            improved = metric < 0.0
        else:
            improved = metric > 0.0
        return -_ZERO_BASE_DELTA if improved else _ZERO_BASE_DELTA
    if better == "lower":
        delta = (metric - baseline) / abs(baseline) * 100.0
    else:
        delta = (baseline - metric) / abs(baseline) * 100.0
    if not math.isfinite(delta):
        raise ValueError("metric delta is not finite")
    return delta


def _beats(metric: float, baseline: float, better: str, threshold: float) -> bool:
    return _delta_pct(metric, baseline, better) < -abs(threshold)


def _changed_relpaths(
    work: Path, base: Path, globs: list[str], *, literal: bool = False
) -> dict[str, Path]:
    """Map relative path -> work file for in-glob files that differ from base."""
    out: dict[str, Path] = {}
    for path in work.rglob("*"):
        if not path.is_file() or _tree_noise(path, work):
            continue
        rel = path.relative_to(work).as_posix()
        if not _path_in_scope(rel, globs, literal=literal):
            continue
        other = base / rel
        try:
            if other.is_file() and other.read_bytes() == path.read_bytes():
                continue
        except OSError:
            # Concurrent editors can replace or delete a file between is_file
            # and read_bytes. Treat the path as changed so ownership stays
            # conservative and the campaign lock holder does not crash.
            pass
        out[rel] = path
    return out


def _managed_deletes(
    work: Path, base: Path, globs: list[str], *, literal: bool = False
) -> list[str]:
    """In-glob files present on base but missing on work (M0 refuses these)."""
    deleted: list[str] = []
    for path in base.rglob("*"):
        if not path.is_file() or _tree_noise(path, base):
            continue
        rel = path.relative_to(base).as_posix()
        if not _path_in_scope(rel, globs, literal=literal):
            continue
        if not (work / rel).is_file():
            deleted.append(rel)
    return sorted(deleted)


def _overlay_parent_clash(stacked: Path, rel: str) -> str | None:
    """Return conflict id when a parent of ``rel`` exists as a file on stacked."""
    cur = stacked
    parts = Path(rel).parts
    for part in parts[:-1]:
        cur = cur / part
        if cur.is_file():
            return f"typeclash:{rel}"
        if not cur.exists():
            return None
    return None


def _glob_atoms(pattern: str) -> list[str]:
    """Split a fnmatch pattern into literal/wildcard atoms for overlap checks."""
    atoms: list[str] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch in "*?":
            atoms.append(ch)
            i += 1
        elif ch == "[":
            j = i + 1
            if j < len(pattern) and pattern[j] in "!^":
                j += 1
            if j < len(pattern) and pattern[j] == "]":
                j += 1
            while j < len(pattern) and pattern[j] != "]":
                j += 1
            if j >= len(pattern):
                atoms.append("[")
                i += 1
            else:
                atoms.append(pattern[i : j + 1])
                i = j + 1
        else:
            atoms.append(ch)
            i += 1
    return atoms


def _single_char_overlap(a: str, b: str) -> bool:
    """True when both atoms can match at least one common single character."""
    if a in "*?" or b in "*?":
        return True
    if len(a) == 1:
        return fnmatch(a, b)
    if len(b) == 1:
        return fnmatch(b, a)
    # Two bracket classes: conservatively assume a shared character.
    return True


def _patterns_overlap(a: str, b: str) -> bool:
    """True when two fnmatch patterns can match the same relative path."""
    pa = _glob_atoms(a)
    pb = _glob_atoms(b)
    n, m = len(pa), len(pb)
    seen: set[tuple[int, int]] = set()

    def reach(i: int, j: int) -> bool:
        if i == n and j == m:
            return True
        if (i, j) in seen:
            return False
        seen.add((i, j))
        # A '*' can match the empty string and be skipped.
        if i < n and pa[i] == "*" and reach(i + 1, j):
            return True
        if j < m and pb[j] == "*" and reach(i, j + 1):
            return True
        # Otherwise both sides consume one common character.
        if i < n and j < m and _single_char_overlap(pa[i], pb[j]):
            ni = i if pa[i] == "*" else i + 1
            nj = j if pb[j] == "*" else j + 1
            if reach(ni, nj):
                return True
        return False

    return reach(0, 0)


def _globs_overlap(left: list[str], right: list[str]) -> bool:
    return any(_patterns_overlap(a, b) for a in left for b in right)


_LIVE_TICKET_STATUSES = frozenset({"claimed", "measuring", "queued_merge", "merging"})


def _ticket_scope_globs(ticket: dict) -> list[str]:
    """Recommended globs stay the edit hint; narrowed globs are serve ownership."""
    recommended = ticket.get("recommended_globs")
    if isinstance(recommended, list) and recommended and all(type(g) is str for g in recommended):
        return list(recommended)
    return list(ticket.get("globs") or [])


def _ticket_caller_narrowed(ticket: dict) -> bool:
    """Keep the literal scope of older narrowed tickets with no provenance flag."""
    return bool(ticket.get("caller_narrowed", _ticket_globs_are_literal(ticket)))


def _ticket_pattern_allowlist(ticket: dict) -> list[str] | None:
    """Only an explicit caller allowlist is matched as fnmatch patterns."""
    allowed = ticket.get("allowed_globs")
    if (
        isinstance(allowed, list)
        and allowed
        and all(type(pattern) is str and pattern for pattern in allowed)
    ):
        return list(allowed)
    return None


def _ticket_legacy_literal_paths(ticket: dict) -> list[str] | None:
    """Older narrowed tickets stored literal owned paths, not patterns."""
    if _ticket_pattern_allowlist(ticket) is not None:
        return None
    if not ticket.get("globs_narrowed") or ticket.get("caller_narrowed") is False:
        return None
    globs = ticket.get("globs")
    if (
        isinstance(globs, list)
        and globs
        and all(type(path) is str and path for path in globs)
    ):
        return list(globs)
    return None


def _uncharged_owned_relpaths(ticket: dict) -> list[str]:
    """Live ownership before a durable charge.

    An aborted pre-budget freeze must not hide later recommended-scope edits.
    An explicit caller narrow stays inside that allowlist. A legacy narrowed
    snapshot stays a literal path set.
    """
    work = Path(ticket["work_tree"])
    base = Path(ticket["base_tree"])
    allowed = _ticket_pattern_allowlist(ticket)
    if allowed is not None:
        return _owned_relpaths(work, base, allowed, literal=False)
    legacy = _ticket_legacy_literal_paths(ticket)
    if legacy is not None:
        return _owned_relpaths(work, base, legacy, literal=True)
    return _owned_relpaths(work, base, _ticket_scope_globs(ticket), literal=False)


def _owned_relpaths(
    work: Path, base: Path, globs: list[str], *, literal: bool = False
) -> list[str]:
    """Changed and deleted paths under ``globs`` — the live ownership set."""
    if not work.is_dir() or not base.is_dir() or not globs:
        return []
    owned = set(_changed_relpaths(work, base, globs, literal=literal))
    owned.update(_managed_deletes(work, base, globs, literal=literal))
    return sorted(owned)


def _has_frozen_ticket_ownership(ticket: dict) -> bool:
    globs = ticket.get("globs")
    return bool(
        ticket.get("globs_frozen")
        and _ticket_globs_are_literal(ticket)
        and isinstance(globs, list)
        and globs
        and all(type(path) is str and path for path in globs)
    )


def _ticket_durably_charged(campaign_dir: Path, ticket: dict) -> bool:
    ticket_id = ticket.get("ticket_id")
    return bool(
        ticket.get("measure_budget_started")
        or ticket.get("status") == "measuring"
        or (ticket_id and ticket_id in _load_budget(campaign_dir).get("attempts", {}))
    )


def _ticket_reserved_relpaths(ticket: dict, *, charged: bool = False) -> list[str]:
    """Charged tickets keep frozen literal globs even if the work tree later reverts."""
    if charged:
        if _has_frozen_ticket_ownership(ticket):
            return list(ticket.get("globs") or [])
        return []
    return _uncharged_owned_relpaths(ticket)


def _apply_literal_globs(ticket: dict, owned: list[str]) -> bool:
    """Store exact owned paths. Empty owned leaves the ticket unchanged."""
    if not owned:
        return False
    ticket.setdefault("caller_narrowed", _ticket_caller_narrowed(ticket))
    if "recommended_globs" not in ticket:
        ticket["recommended_globs"] = list(ticket.get("globs") or [])
    if list(ticket.get("globs") or []) == list(owned) and ticket.get("globs_narrowed"):
        return False
    ticket["globs"] = list(owned)
    ticket["globs_narrowed"] = True
    return True


def _live_tickets(campaign_dir: Path) -> list[dict]:
    tickets_dir = campaign_dir / "tickets"
    if not tickets_dir.is_dir():
        return []
    live: list[dict] = []
    for path in tickets_dir.glob("*.json"):
        ticket = _read_json(path)
        if ticket.get("status") in _LIVE_TICKET_STATUSES:
            live.append(ticket)
    return live


def _claim_baseline_unbound(ticket: dict) -> bool:
    """An in-flight claim has not bound a readable baseline yet."""
    return not ticket.get("base_digest")


def _unbound_claim_refusal(ticket: dict, *, attempt_charged: bool) -> dict | None:
    """Refuse ownership changes until this ticket's own baseline is bound."""
    if not _claim_baseline_unbound(ticket):
        return None
    return _refusal(
        reason="claim baseline not bound",
        ticket=ticket,
        attempt_charged=attempt_charged,
    )


def _ownership_clash(campaign_dir: Path, ticket: dict, owned: list[str]) -> list[str]:
    """Paths this ticket shares with another live ticket's current ownership."""
    if not owned:
        return []
    mine = set(owned)
    clash: set[str] = set()
    for other in _live_tickets(campaign_dir):
        if other.get("ticket_id") == ticket.get("ticket_id"):
            continue
        other_charged = _ticket_durably_charged(campaign_dir, other)
        if not other_charged and _claim_baseline_unbound(other):
            # Claim publishes the ticket before the baseline copy finishes.
            # A half-copied base is not an edit and must not reserve paths.
            continue
        if other_charged and not _has_frozen_ticket_ownership(other):
            clash.add(f"unknown ownership: {other.get('ticket_id') or 'unknown'}")
            continue
        other_owned = set(
            _ticket_reserved_relpaths(other, charged=other_charged)
        )
        clash.update(mine & other_owned)
    return sorted(clash)


def _charged_ownership_error(campaign_dir: Path, ticket: dict) -> str | None:
    if not _has_frozen_ticket_ownership(ticket):
        return "charged ticket has no frozen literal ownership; refusing unsafe resume"
    return None


def _charged_overlap_refusal(
    campaign_dir: Path, ticket: dict, *, attempt_charged: bool
) -> dict | None:
    """Keep a charged ticket retryable when another live ticket shares a path."""
    overlaps = _ownership_clash(
        campaign_dir, ticket, list(ticket.get("globs") or [])
    )
    if not overlaps:
        return None
    return _refusal(
        reason="charged ticket overlaps live ticket paths: " + ", ".join(overlaps),
        ticket=ticket,
        paths=overlaps,
        attempt_charged=attempt_charged,
    )


def _fail_charged_ticket(
    path: Path,
    ticket: dict,
    reason: str,
    *,
    attempt_charged: bool,
) -> dict:
    ticket["status"] = "failed"
    ticket["result"] = "failed"
    ticket["error"] = reason
    if attempt_charged:
        ticket["measure_budget_started"] = True
    write_json(path, ticket)
    return _refusal(
        reason=reason,
        ticket=ticket,
        attempt_charged=attempt_charged,
    )


def _list_merge_receipts(campaign_dir: Path) -> list[dict]:
    merges = campaign_dir / "merges"
    if not merges.is_dir():
        return []
    out: list[dict] = []
    for path in sorted(merges.glob("m*.json")):
        receipt = _read_json(path)
        receipt["_path"] = str(path)
        out.append(receipt)
    out.sort(key=lambda item: int(item.get("merge_seq", 0)))
    return out


def _allocate_merge_seq(campaign_dir: Path) -> int:
    budget = _load_budget(campaign_dir)
    seq = int(budget.get("next_merge_seq", 1))
    budget["next_merge_seq"] = seq + 1
    _save_budget(campaign_dir, budget)
    return seq


def _receipt_member_ids(receipt: dict) -> list[str]:
    member_ids: list[str] = []
    for member in receipt.get("members") or []:
        if isinstance(member, dict):
            member_ids.append(str(member.get("ticket_id") or member.get("attempt_id")))
        else:
            member_ids.append(str(member))
    return [tid for tid in member_ids if tid]


def _ticket_ids_in_receipts(campaign_dir: Path) -> set[str]:
    settled: set[str] = set()
    for receipt in _list_merge_receipts(campaign_dir):
        settled.update(_receipt_member_ids(receipt))
    return settled


def _terminal_for_verdict(verdict: object) -> tuple[str, str] | None:
    """Map a durable merge receipt verdict to ticket status/result."""
    if verdict == "promote":
        return "merged", "merged"
    if verdict == "retain":
        return "discarded", "discarded"
    if verdict == "discard_members":
        return "apply_failed", "apply_failed"
    return None


def _settle_receipt_members(campaign_dir: Path, receipt: dict) -> None:
    """Project a durable receipt onto member tickets (idempotent).

    Covers promote / retain / discard_members so a crash after writing the
    receipt but before flipping ticket status cannot leave ``merging`` forever.
    """
    terminal = _terminal_for_verdict(receipt.get("verdict"))
    if terminal is None:
        return
    status, result = terminal
    member_ids = _receipt_member_ids(receipt)
    for ticket_id in member_ids:
        path = _ticket_path(campaign_dir, ticket_id)
        if not path.is_file():
            continue
        ticket = _read_json(path)
        if ticket.get("status") == status and ticket.get("result") == result:
            continue
        ticket["status"] = status
        ticket["result"] = result
        ticket["batch_id"] = receipt.get("merge_seq")
        write_json(path, ticket)


def _settle_promoted_members(campaign_dir: Path, receipt: dict) -> None:
    """Backward-compatible alias: settle promote receipts onto tickets + queue."""
    _settle_receipt_members(campaign_dir, receipt)
    member_ids = set(_receipt_member_ids(receipt))
    queue = [tid for tid in _load_queue(campaign_dir) if tid not in member_ids]
    _save_queue(campaign_dir, queue)


def _reconcile_merge_budget(campaign_dir: Path, promotes: list[dict]) -> bool:
    """Raise merge_count to the durable promote receipt count (idempotent)."""
    budget = _load_budget(campaign_dir)
    desired = len(promotes)
    if int(budget.get("merge_count", 0)) >= desired:
        return False
    budget["merge_count"] = desired
    _save_budget(campaign_dir, budget)
    return True


def _rebuild_merge_queue(campaign_dir: Path) -> list[str]:
    """Rebuild merge-queue.json from durable ticket status (receipt-deduped).

    Any ticket named in a durable receipt is projected to that receipt's
    terminal status first (promote / retain / discard_members). The queue is
    always rewritten from ``queued_merge`` tickets so a crash between ticket
    and queue writes cannot strand a ticket.

    ``merging`` tickets with no receipt whose drain lease is no longer held
    (process crash after claim, before receipt) return to ``queued_merge``.
    Live leases are left alone so concurrent drains cannot steal an in-flight
    batch.
    """
    for receipt in _list_merge_receipts(campaign_dir):
        _settle_receipt_members(campaign_dir, receipt)
    settled = _ticket_ids_in_receipts(campaign_dir)
    queue: list[str] = []
    tickets_dir = campaign_dir / "tickets"
    if tickets_dir.is_dir():
        for path in sorted(tickets_dir.glob("*.json")):
            ticket = _read_json(path)
            tid = str(ticket.get("ticket_id") or "")
            if not tid or tid in settled:
                continue
            status = ticket.get("status")
            if status == "merging":
                seq = ticket.get("batch_id")
                if seq is not None and _drain_lease_live(campaign_dir, int(seq)):
                    continue
                ticket["status"] = "queued_merge"
                ticket["batch_id"] = None
                write_json(path, ticket)
                status = "queued_merge"
            if status == "queued_merge" and tid not in queue:
                queue.append(tid)
    _save_queue(campaign_dir, queue)
    return queue


def recover_continuous_lane_head(campaign_dir: Path) -> dict:
    """Project head.json from genesis + latest durable promote receipt.

    Post-receipt crash before head.json refresh restores HEAD with zero
    re-measure. Idempotent across repeated calls. Orphan ``merging`` tickets
    without a live drain lease are requeued automatically; tickets already
    named in any durable receipt (including retain / discard_members) are
    settled to the matching terminal status. Orphan claim placeholders
    (``claimed`` with no ``base_digest`` and no live claim lease) are dropped.
    Bound ``claimed`` tickets stay until cancel or serve.
    """
    campaign_dir = campaign_dir.resolve()
    plan = _load_plan(campaign_dir)
    with _campaign_lock(campaign_dir):
        _reclaim_orphan_claim_placeholders(campaign_dir)
        _rebuild_merge_queue(campaign_dir)
        receipts = _list_merge_receipts(campaign_dir)
        promotes = [r for r in receipts if r.get("verdict") == "promote"]
        if not promotes:
            head = _load_head(campaign_dir)
            return {"ok": True, "recovered": False, "head": head, "reason": "no_promote"}

        latest = promotes[-1]
        snapshot = latest.get("snapshot")
        new_digest = latest.get("new_head_digest")
        if not snapshot or not new_digest:
            return _refusal(reason="promote receipt missing snapshot", receipt=latest)
        snap_path = Path(snapshot)
        if not snap_path.is_dir():
            return _refusal(reason="snapshot missing", receipt=latest)

        current = _load_head(campaign_dir)
        if current.get("digest") == new_digest and current.get("merge_seq") == latest.get(
            "merge_seq"
        ):
            # Still settle tickets/queue and reconcile merge_count from receipts
            # (crash after HEAD, before budget write must not strand the ledger).
            _settle_promoted_members(campaign_dir, latest)
            budget_fixed = _reconcile_merge_budget(campaign_dir, promotes)
            return {
                "ok": True,
                "recovered": budget_fixed,
                "head": current,
                "reason": "already",
            }

        head = {
            "digest": new_digest,
            "tree": str(snap_path.resolve()),
            "gen": int(latest.get("head_gen", current.get("gen", 0))),
            "metric": latest.get("close_metric"),
            "note": f"merge:{latest['merge_seq']}",
            "merge_seq": latest["merge_seq"],
            "gate_digest": latest.get("gate_digest") or plan.get("campaign_digest"),
        }
        write_json(_head_path(campaign_dir), head)
        _reconcile_merge_budget(campaign_dir, promotes)
        _settle_promoted_members(campaign_dir, latest)
        return {"ok": True, "recovered": True, "head": head, "receipt": latest}


def replay_continuous_lane_merge_evidence(campaign_dir: Path) -> dict:
    """Rebuild HEAD projection evidence from durable promote receipts."""
    campaign_dir = campaign_dir.resolve()
    plan = _load_plan(campaign_dir)
    recovered = recover_continuous_lane_head(campaign_dir)
    if not recovered.get("ok"):
        return recovered
    receipts = _list_merge_receipts(campaign_dir)
    return {
        "ok": True,
        "seed_digest": plan.get("seed_digest"),
        "receipts": [{k: v for k, v in r.items() if k != "_path"} for r in receipts],
        "head": recovered.get("head"),
        "recovered": recovered.get("recovered"),
    }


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
    try:
        threshold = float(metric.get("min_improvement_pct", 0))
    except (OverflowError, TypeError, ValueError) as exc:
        raise CampaignPlanError("metric min_improvement_pct must be finite") from exc
    if not math.isfinite(threshold):
        raise CampaignPlanError("metric min_improvement_pct must be finite")
    budget_total = spec.get("budget_total", 12)
    if type(budget_total) is not int or budget_total < 1:
        raise CampaignPlanError("budget_total must be a positive int")
    max_batch_size = int(spec.get("max_batch_size", 1))
    if max_batch_size != 1:
        raise CampaignPlanError(
            "M0 requires max_batch_size=1; multi-ticket batch is deferred to M1"
        )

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
        # Plan globs are recommended edit hints and may overlap across lanes.
        # Live ownership is the narrowed changed-path set at serve.
        normalized.append({"id": lane_id, "globs": list(globs)})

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
    shutil.copytree(seed, head0, ignore=_tree_copy_ignore)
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
            "gate_digest": plan["campaign_digest"],
        },
    )
    _save_queue(campaign_dir, [])
    _save_budget(
        campaign_dir,
        {"attempts": {}, "attempt_count": 0, "merge_count": 0, "next_merge_seq": 1},
    )
    return {"ok": True, "plan": plan, "head": _load_head(campaign_dir)}


def claim_continuous_lane_ticket(campaign_dir: Path, lane_id: str) -> dict:
    """Fork current HEAD for an idle lane; bind base_digest at claim time."""
    campaign_dir = campaign_dir.resolve()
    recovered = recover_continuous_lane_head(campaign_dir)
    if not recovered.get("ok"):
        return recovered
    plan = _load_plan(campaign_dir)
    lane = _lane(plan, lane_id)
    ticket_id = f"{lane_id}-{uuid.uuid4().hex[:8]}"
    work = campaign_dir / "work" / ticket_id
    base = campaign_dir / "work" / f"{ticket_id}.base"
    ticket_path = _ticket_path(campaign_dir, ticket_id)
    lease_handle = None

    def _cleanup_fork_trees() -> None:
        for path in (work, base):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)

    def _release_claim_lease() -> None:
        nonlocal lease_handle
        if lease_handle is None:
            return
        try:
            _fd_unlock(lease_handle.fileno())
        except OSError:
            pass
        try:
            lease_handle.close()
        except OSError:
            pass
        lease_handle = None

    try:
        # Idle check + durable occupancy + claim lease under one lock. Read HEAD
        # under the same lock so a concurrent drain that advances HEAD between
        # recovery and claim cannot bind the ticket to a stale baseline.
        with _campaign_lock(campaign_dir):
            head = _load_head(campaign_dir)
            if _lane_busy(campaign_dir, lane_id):
                return _refusal(reason="lane busy", lane_id=lane_id)
            budget = _load_budget(campaign_dir)
            if budget["attempt_count"] >= plan["budget_total"]:
                return _refusal(reason="budget exhausted", lane_id=lane_id)
            ticket = {
                "ticket_id": ticket_id,
                "lane_id": lane_id,
                "globs": list(lane["globs"]),
                "recommended_globs": list(lane["globs"]),
                "base_digest": None,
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
            write_json(ticket_path, ticket)
            lease_path = _claim_lease_path(campaign_dir, ticket_id)
            lease_path.parent.mkdir(parents=True, exist_ok=True)
            lease_handle = lease_path.open("a+", encoding="utf-8")
            _fd_lock_exclusive(lease_handle.fileno())
            lease_handle.seek(0)
            lease_handle.truncate()
            lease_handle.write(str(os.getpid()))
            lease_handle.flush()

        try:
            head_tree = Path(head["tree"])
            shutil.copytree(head_tree, work, ignore=_tree_copy_ignore)
            shutil.copytree(head_tree, base, ignore=_tree_copy_ignore)
            base_digest = _tree_digest(base)
        except Exception:
            with _campaign_lock(campaign_dir):
                if ticket_path.is_file() and _read_json(ticket_path).get("status") == "claimed":
                    ticket_path.unlink()
            _cleanup_fork_trees()
            raise

        # Re-check under lock: a concurrent cancel must not be overwritten.
        with _campaign_lock(campaign_dir):
            if not ticket_path.is_file():
                _cleanup_fork_trees()
                return _refusal(reason="ticket missing after fork", lane_id=lane_id)
            current = _read_json(ticket_path)
            if current.get("status") != "claimed":
                _cleanup_fork_trees()
                return _refusal(
                    reason=f"ticket not claimable: {current.get('status')}",
                    ticket=current,
                    lane_id=lane_id,
                )
            current["base_digest"] = base_digest
            write_json(ticket_path, current)
            return {"ok": True, "ticket": current, "head": head}
    finally:
        _release_claim_lease()


def mark_measure_budget_started(campaign_dir: Path, ticket_id: str) -> dict:
    """Durable attempt charge point (lease held / about to measure).

    Under the campaign lock, only ``claimed`` / ``measuring`` tickets may
    charge or resume — a concurrent cancel that already wrote a terminal
    status must not be resurrected into ``measuring``. An unchanged work
    tree is ``no_edit`` and does not charge.
    """
    campaign_dir = campaign_dir.resolve()
    path = _ticket_path(campaign_dir, ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    with _campaign_lock(campaign_dir):
        ticket = _read_json(path)
        budget = _load_budget(campaign_dir)
        attempt_charged = ticket_id in budget.get("attempts", {})
        status = ticket.get("status")
        if status not in {"claimed", "measuring"}:
            return _refusal(
                reason=f"ticket not chargeable: {status}",
                ticket=ticket,
                attempt_charged=attempt_charged,
            )
        unbound = _unbound_claim_refusal(
            ticket,
            attempt_charged=_ticket_attempt_charged(campaign_dir, ticket_id, ticket),
        )
        if unbound is not None:
            return unbound
        charged = bool(ticket.get("measure_budget_started") or attempt_charged)
        if status == "measuring" and not charged:
            return _fail_charged_ticket(
                path,
                ticket,
                "measuring ticket has no durable budget attempt",
                attempt_charged=False,
            )
        if charged:
            ownership_error = _charged_ownership_error(campaign_dir, ticket)
            if ownership_error:
                return _fail_charged_ticket(
                    path,
                    ticket,
                    ownership_error,
                    attempt_charged=True,
                )
            overlap = _charged_overlap_refusal(
                campaign_dir, ticket, attempt_charged=True
            )
            if overlap is not None:
                return overlap
            if not ticket.get("measure_budget_started"):
                ticket["measure_budget_started"] = True
                ticket["status"] = "measuring"
                write_json(path, ticket)
            return {"ok": True, "ticket": ticket, "charged": False, "budget": budget}
        plan = _load_plan(campaign_dir)
        owned = _uncharged_owned_relpaths(ticket)
        clash = _ownership_clash(campaign_dir, ticket, owned)
        if clash:
            return _refusal(
                reason="overlapping live ticket paths",
                ticket=ticket,
                paths=clash,
                attempt_charged=False,
            )
        if not owned:
            return _refusal(
                reason="no_edit",
                ticket=ticket,
                attempt_charged=False,
            )
        if budget["attempt_count"] >= plan["budget_total"]:
            return _refusal(reason="budget exhausted", ticket_id=ticket_id)
        # First charge snapshots paths owned now, even if an earlier narrow
        # listed a path that was later reverted.
        _apply_literal_globs(ticket, owned)
        ticket["globs_frozen"] = True
        # Persist frozen ownership before the durable budget charge so a crash
        # between budget.json and the ticket flag cannot re-derive wildcards.
        write_json(path, ticket)
        # Charge budget first (durable), then stamp the ticket flag.
        budget["attempts"][ticket_id] = True
        budget["attempt_count"] = len(budget["attempts"])
        _save_budget(campaign_dir, budget)
        ticket["measure_budget_started"] = True
        ticket["status"] = "measuring"
        write_json(path, ticket)
        return {"ok": True, "ticket": ticket, "charged": True, "budget": budget}


def narrow_continuous_lane_ticket_globs(
    campaign_dir: Path,
    ticket_id: str,
    globs: list[str] | None = None,
) -> dict:
    """Rewrite ticket globs to the paths this ticket actually owns.

    Call before serve. ``globs`` defaults to the claim-time recommended set;
    a caller may pass a wider allowlist so drain applies those edits too.
    Empty ownership is ``no_edit`` — cancel at 0 attempt. Does not charge.
    """
    campaign_dir = campaign_dir.resolve()
    path = _ticket_path(campaign_dir, ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    if globs is not None and (
        not isinstance(globs, list) or not globs or any(type(g) is not str or not g for g in globs)
    ):
        return _refusal(reason="narrow globs must be a non-empty string list", ticket_id=ticket_id)
    with _campaign_lock(campaign_dir):
        ticket = _read_json(path)
        charged = bool(ticket.get("measure_budget_started")) or ticket_id in _load_budget(
            campaign_dir
        ).get("attempts", {})
        if ticket.get("status") != "claimed" or charged:
            return _refusal(
                reason=f"ticket not narrowable: {ticket.get('status')}",
                ticket=ticket,
                attempt_charged=charged,
            )
        unbound = _unbound_claim_refusal(ticket, attempt_charged=charged)
        if unbound is not None:
            return unbound
        work = Path(ticket["work_tree"])
        base = Path(ticket["base_tree"])
        if globs is not None:
            owned = _owned_relpaths(work, base, list(globs), literal=False)
        else:
            owned = _uncharged_owned_relpaths(ticket)
        if not owned:
            return _refusal(reason="no_edit", ticket=ticket, attempt_charged=False)
        clash = _ownership_clash(campaign_dir, ticket, owned)
        if clash:
            return _refusal(
                reason="overlapping live ticket paths",
                ticket=ticket,
                paths=clash,
                attempt_charged=False,
            )
        if "recommended_globs" not in ticket:
            ticket["recommended_globs"] = list(ticket.get("globs") or [])
        if globs is not None:
            ticket["allowed_globs"] = list(globs)
            ticket["caller_narrowed"] = True
        else:
            ticket["caller_narrowed"] = _ticket_caller_narrowed(ticket)
        _apply_literal_globs(ticket, owned)
        write_json(path, ticket)
        return {"ok": True, "ticket": ticket, "globs": list(owned)}


def _prepare_serve_ownership(campaign_dir: Path, ticket_id: str) -> dict:
    """Narrow uncharged tickets and refuse live path clashes before charge."""
    path = _ticket_path(campaign_dir, ticket_id)
    with _campaign_lock(campaign_dir):
        ticket = _read_json(path)
        if ticket.get("status") not in {"claimed", "measuring"}:
            return _refusal(
                reason=f"ticket not servable: {ticket.get('status')}",
                ticket=ticket,
                attempt_charged=_ticket_attempt_charged(campaign_dir, ticket_id, ticket),
            )
        unbound = _unbound_claim_refusal(
            ticket,
            attempt_charged=_ticket_attempt_charged(campaign_dir, ticket_id, ticket),
        )
        if unbound is not None:
            return unbound
        budget = _load_budget(campaign_dir)
        attempt_charged = bool(ticket.get("measure_budget_started")) or ticket_id in budget.get(
            "attempts", {}
        )
        charged = (
            attempt_charged
            or ticket.get("status") == "measuring"
        )
        if charged:
            if ticket.get("status") == "measuring" and not attempt_charged:
                return _fail_charged_ticket(
                    path,
                    ticket,
                    "measuring ticket has no durable budget attempt",
                    attempt_charged=False,
                )
            ownership_error = _charged_ownership_error(campaign_dir, ticket)
            if ownership_error:
                return _fail_charged_ticket(
                    path,
                    ticket,
                    ownership_error,
                    attempt_charged=attempt_charged,
                )
            overlap = _charged_overlap_refusal(
                campaign_dir, ticket, attempt_charged=attempt_charged
            )
            if overlap is not None:
                return overlap
            if not ticket.get("measure_budget_started"):
                ticket["measure_budget_started"] = True
                ticket["status"] = "measuring"
                write_json(path, ticket)
            return {"ok": True, "ticket": ticket}
        owned = _uncharged_owned_relpaths(ticket)
        if not owned:
            return _refusal(
                reason="no_edit",
                ticket=ticket,
                attempt_charged=False,
            )
        clash = _ownership_clash(campaign_dir, ticket, owned)
        if clash:
            return _refusal(
                reason="overlapping live ticket paths",
                ticket=ticket,
                paths=clash,
                attempt_charged=False,
            )
        # Pre-charge narrowing tracks the live owned set; first charge freezes it.
        if _apply_literal_globs(ticket, owned):
            write_json(path, ticket)
        return {"ok": True, "ticket": ticket}


def serve_continuous_lane_ticket(campaign_dir: Path, ticket_id: str) -> dict:
    """Measure work tree vs claim-bound baseline; PASS enqueues for merge."""
    campaign_dir = campaign_dir.resolve()
    plan = _load_plan(campaign_dir)
    path = _ticket_path(campaign_dir, ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    ticket = _read_json(path)
    if ticket.get("status") not in {"claimed", "measuring"}:
        return _refusal(
            reason=f"ticket not servable: {ticket.get('status')}",
            ticket=ticket,
            attempt_charged=_ticket_attempt_charged(campaign_dir, ticket_id, ticket),
        )

    prepared = _prepare_serve_ownership(campaign_dir, ticket_id)
    if not prepared.get("ok"):
        return prepared
    ticket = prepared["ticket"]

    if not ticket.get("measure_budget_started"):
        started = mark_measure_budget_started(campaign_dir, ticket_id)
        if not started.get("ok"):
            return started
        ticket = started["ticket"]

    metric_file = plan["metric"]["file"]
    better = plan["metric"]["better"]
    threshold = float(plan["metric"]["min_improvement_pct"])
    work = Path(ticket["work_tree"])
    deletes = _managed_deletes(
        work,
        Path(ticket["base_tree"]),
        list(ticket["globs"]),
        literal=_ticket_globs_are_literal(ticket),
    )
    measure_error = None
    metric = None
    if deletes:
        measure_error = "managed path deletes are refused in M0: " + ", ".join(deletes)
    else:
        try:
            metric = read_tree_metric(work, metric_file)
        except (OSError, ValueError) as exc:
            measure_error = str(exc)

    try:
        baseline = float(ticket["baseline_metric"])
        if not math.isfinite(baseline):
            raise ValueError("baseline metric is not finite")
    except (KeyError, OverflowError, TypeError, ValueError) as exc:
        measure_error = measure_error or f"invalid baseline metric: {exc}"
        baseline = 0.0
    delta_pct = None
    if metric is not None and measure_error is None:
        try:
            delta_pct = _delta_pct(metric, baseline, better)
        except (OverflowError, TypeError, ValueError) as exc:
            measure_error = str(exc)
    passed = delta_pct is not None and delta_pct < -abs(threshold)

    # Settle under one lock and re-read the ticket first: a concurrent
    # cancel / drain / recover that already wrote a terminal status must not
    # be resurrected into queued_merge or retain by this stale in-memory copy.
    with _campaign_lock(campaign_dir):
        current = _read_json(path)
        if current.get("status") not in {"claimed", "measuring"}:
            return _refusal(
                reason=f"ticket no longer servable: {current.get('status')}",
                ticket=current,
                attempt_charged=_ticket_attempt_charged(campaign_dir, ticket_id, current),
            )
        if measure_error is not None:
            current["status"] = "failed"
            current["result"] = "failed"
            current["error"] = measure_error
            write_json(path, current)
            if deletes:
                return {
                    "ok": True,
                    "ticket": current,
                    "enqueued": False,
                    "managed_deletes": deletes,
                }
            return {"ok": True, "ticket": current, "enqueued": False}
        current["metric"] = metric
        current["delta_pct"] = delta_pct
        if passed:
            current["status"] = "queued_merge"
            current["result"] = "pass"
            queue = _load_queue(campaign_dir)
            if ticket_id not in queue:
                queue.append(ticket_id)
                _save_queue(campaign_dir, queue)
            enqueued = True
        else:
            current["status"] = "retain"
            current["result"] = "retain"
            enqueued = False
        write_json(path, current)
        return {"ok": True, "ticket": current, "enqueued": enqueued}


def continuous_lane_ticket_status(campaign_dir: Path, ticket_id: str) -> dict:
    path = _ticket_path(campaign_dir.resolve(), ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    return {"ok": True, "ticket": _read_json(path)}


def cancel_continuous_lane_ticket(campaign_dir: Path, ticket_id: str) -> dict:
    """Cancel before durable attempt charge → 0 attempt charge.

    Uses the same campaign lock and durable ``budget.attempts`` record as
    ``mark_measure_budget_started``, so a crash after charging budget but
    before stamping the ticket flag cannot report ``attempt_charged: false``.
    """
    campaign_dir = campaign_dir.resolve()
    path = _ticket_path(campaign_dir, ticket_id)
    if not path.is_file():
        return _refusal(reason="unknown ticket", ticket_id=ticket_id)
    with _campaign_lock(campaign_dir):
        ticket = _read_json(path)
        budget = _load_budget(campaign_dir)
        charged = bool(ticket.get("measure_budget_started")) or ticket_id in budget.get(
            "attempts", {}
        )
        status = ticket.get("status")
        # A refused cancellation must not rewrite a queued, in-flight drain,
        # or settled ticket. Only live pre-queue tickets can fail here.
        if status not in {"claimed", "measuring"}:
            return _refusal(
                reason="already charged" if charged else f"cannot cancel: {status}",
                ticket=ticket,
                attempt_charged=charged,
            )
        if status == "measuring" and not charged:
            return _fail_charged_ticket(
                path,
                ticket,
                "measuring ticket has no durable budget attempt",
                attempt_charged=False,
            )
        if charged:
            if _claim_baseline_unbound(ticket) and not _claim_lease_live(
                campaign_dir, ticket_id
            ):
                failed = _fail_charged_ticket(
                    path,
                    ticket,
                    "charged claim baseline was never bound",
                    attempt_charged=True,
                )
                _cleanup_abandoned_claim_trees(campaign_dir, ticket, ticket_id)
                return failed
            ownership_error = _charged_ownership_error(campaign_dir, ticket)
            if ownership_error:
                return _fail_charged_ticket(
                    path,
                    ticket,
                    ownership_error,
                    attempt_charged=True,
                )
            overlap = _charged_overlap_refusal(
                campaign_dir, ticket, attempt_charged=True
            )
            if overlap is not None:
                return overlap
            if ticket_id in budget.get("attempts", {}) and not ticket.get(
                "measure_budget_started"
            ):
                ticket["measure_budget_started"] = True
                write_json(path, ticket)
            return _refusal(reason="already charged", ticket=ticket, attempt_charged=True)
        ticket["status"] = "discarded"
        ticket["result"] = "cancelled"
        write_json(path, ticket)
        return {"ok": True, "ticket": ticket, "attempt_charged": False}


def _next_free_head_gen(campaign_dir: Path, start_gen: int) -> tuple[int, Path]:
    """Return (gen, dest) for a new immutable HEAD snapshot; never reuse a path."""
    gen = start_gen
    while True:
        dest = campaign_dir / "heads" / f"head_{gen:04d}"
        if not dest.exists():
            return gen, dest
        gen += 1


def drain_continuous_lane_merge(
    campaign_dir: Path,
    *,
    max_batch_size: int | None = None,
) -> dict:
    """Drain merge queue: apply → stack_measure → snapshot → receipt → HEAD."""
    campaign_dir = campaign_dir.resolve()
    recovered = recover_continuous_lane_head(campaign_dir)
    if not recovered.get("ok"):
        return recovered
    plan = _load_plan(campaign_dir)
    head = _load_head(campaign_dir)
    batch_limit = int(
        plan.get("max_batch_size", 1) if max_batch_size is None else max_batch_size
    )
    if batch_limit != 1:
        raise CampaignPlanError(
            "M0 requires max_batch_size=1; multi-ticket batch is deferred to M1"
        )

    lease_handle = None
    merge_seq: int | None = None
    try:
        with _campaign_lock(campaign_dir):
            queue = _load_queue(campaign_dir)
            for ticket_id in queue:
                path = _ticket_path(campaign_dir, ticket_id)
                if not path.is_file():
                    continue
                ticket = _read_json(path)
                if ticket.get("status") != "queued_merge":
                    continue
                if _has_frozen_ticket_ownership(ticket):
                    continue
                merge_seq = _allocate_merge_seq(campaign_dir)
                head = _load_head(campaign_dir)
                reason = "queued ticket has no frozen literal ownership"
                receipt = {
                    "merge_seq": merge_seq,
                    "target_head_digest": head["digest"],
                    "members": [
                        {
                            "ticket_id": ticket_id,
                            "attempt_id": ticket_id,
                            "base_digest": ticket.get("base_digest"),
                            "pre_metric": ticket.get("metric"),
                        }
                    ],
                    "pre_metrics": {ticket_id: ticket.get("metric")},
                    "gate_digest": plan.get("campaign_digest"),
                    "verdict": "discard_members",
                    "close_metric_source": None,
                    "new_head_digest": None,
                    "stack_digest": None,
                    "snapshot": None,
                    "conflicts": ["unsafe_legacy_ownership"],
                    "stale_remeasure": False,
                    "reason": reason,
                }
                write_json(
                    campaign_dir / "merges" / f"m{merge_seq:04d}.json",
                    receipt,
                )
                _settle_receipt_members(campaign_dir, receipt)
                _save_queue(
                    campaign_dir,
                    [queued_id for queued_id in queue if queued_id != ticket_id],
                )
                return {
                    "ok": True,
                    "drained": True,
                    "promoted": False,
                    "reason": reason,
                    "receipt": receipt,
                    "head": head,
                }
            if not queue:
                inflight = []
                tickets_dir = campaign_dir / "tickets"
                if tickets_dir.is_dir():
                    for path in tickets_dir.glob("*.json"):
                        ticket = _read_json(path)
                        if ticket.get("status") != "merging":
                            continue
                        seq = ticket.get("batch_id")
                        if seq is not None and _drain_lease_live(campaign_dir, int(seq)):
                            inflight.append(ticket["ticket_id"])
                if inflight:
                    return {
                        "ok": True,
                        "drained": False,
                        "reason": "merge_in_flight",
                        "tickets": inflight,
                        "head": head,
                    }
                return {"ok": True, "drained": False, "reason": "empty", "head": head}

            chosen: list[dict] = []
            deferred: list[str] = []
            chosen_ids: set[str] = set()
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
                chosen_ids.add(ticket_id)
                if len(chosen) >= batch_limit:
                    break
            for ticket_id in queue:
                if ticket_id not in chosen_ids and ticket_id not in deferred:
                    deferred.append(ticket_id)

            if not chosen:
                return {"ok": True, "drained": False, "reason": "no_compatible", "head": head}

            # Claim tickets under lock so a concurrent drain cannot select them.
            merge_seq = _allocate_merge_seq(campaign_dir)
            for ticket in chosen:
                ticket["status"] = "merging"
                ticket["batch_id"] = merge_seq
                write_json(_ticket_path(campaign_dir, ticket["ticket_id"]), ticket)
            _save_queue(campaign_dir, deferred)
            head_digest_at_claim = head["digest"]
            head_tree = Path(head["tree"])
            # Hold an exclusive drain lease for the whole measure/settle window so
            # a sibling recover cannot reclaim this batch mid-flight; a crash
            # drops the flock and the next recover requeues automatically.
            lease_path = _drain_lease_path(campaign_dir, merge_seq)
            lease_path.parent.mkdir(parents=True, exist_ok=True)
            lease_handle = lease_path.open("a+", encoding="utf-8")
            _fd_lock_exclusive(lease_handle.fileno())
            lease_handle.seek(0)
            lease_handle.truncate()
            lease_handle.write(str(os.getpid()))
            lease_handle.flush()

        assert merge_seq is not None
        members = [
            {
                "ticket_id": t["ticket_id"],
                "attempt_id": t["ticket_id"],
                "base_digest": t["base_digest"],
                "pre_metric": t.get("metric"),
            }
            for t in chosen
        ]
        gate_digest = plan.get("campaign_digest")
        pre_metrics = {t["ticket_id"]: t.get("metric") for t in chosen}
        metric_file = plan["metric"]["file"]
        better = plan["metric"]["better"]
        threshold = float(plan["metric"]["min_improvement_pct"])
        stale_remeasure = False

        def _still_own_batch() -> list[dict]:
            live: list[dict] = []
            for ticket in chosen:
                path = _ticket_path(campaign_dir, ticket["ticket_id"])
                if not path.is_file():
                    continue
                current = _read_json(path)
                if current.get("status") == "merging" and current.get("batch_id") == merge_seq:
                    live.append(current)
            return live

        def _apply_and_measure(current_head_tree: Path) -> tuple[Path, list[str], float, str]:
            work_root = campaign_dir / "work"
            stacked_path = work_root / f"stack_m{merge_seq:04d}"
            if stacked_path.exists():
                shutil.rmtree(stacked_path)
            shutil.copytree(current_head_tree, stacked_path, ignore=_tree_copy_ignore)
            conflict_paths: list[str] = []
            for ticket in chosen:
                work_tree = Path(ticket["work_tree"])
                base_tree = Path(ticket["base_tree"])
                globs = list(ticket["globs"])
                literal = _ticket_globs_are_literal(ticket)
                deletes = _managed_deletes(work_tree, base_tree, globs, literal=literal)
                if deletes:
                    # Refuse before measure/receipt — do not silently keep HEAD
                    # copies of paths the candidate deleted under its globs.
                    conflict_paths.extend(f"delete:{rel}" for rel in deletes)
                    continue
                changes = _changed_relpaths(work_tree, base_tree, globs, literal=literal)
                for rel, src in changes.items():
                    head_file = current_head_tree / rel
                    base_file = base_tree / rel
                    if head_file.is_file() and base_file.is_file():
                        if (
                            head_file.read_bytes() != base_file.read_bytes()
                            and head_file.read_bytes() != src.read_bytes()
                        ):
                            conflict_paths.append(rel)
                            continue
                    clash = _overlay_parent_clash(stacked_path, rel)
                    if clash:
                        conflict_paths.append(clash)
                        continue
                    target = stacked_path / rel
                    if target.exists() and target.is_dir() and src.is_file():
                        conflict_paths.append(f"typeclash:{rel}")
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, target)
            conflict_paths = sorted(set(conflict_paths))
            if conflict_paths:
                return stacked_path, conflict_paths, float("nan"), ""
            metric_value = read_tree_metric(stacked_path, metric_file)
            return stacked_path, conflict_paths, metric_value, _tree_digest(stacked_path)

        # Apply/measure may repeat if HEAD advanced after the batch was claimed.
        while True:
            try:
                stacked, conflicts, close_metric, stack_digest = _apply_and_measure(
                    head_tree
                )
            except (OSError, ValueError) as exc:
                # Never leave merging without a durable non-promote receipt.
                stacked = campaign_dir / "work" / f"stack_m{merge_seq:04d}"
                conflicts = [f"apply_error:{type(exc).__name__}"]
                close_metric = float("nan")
                stack_digest = ""

            if conflicts:
                receipt = {
                    "merge_seq": merge_seq,
                    "target_head_digest": head_digest_at_claim,
                    "members": members,
                    "pre_metrics": pre_metrics,
                    "gate_digest": gate_digest,
                    "verdict": "discard_members",
                    "close_metric_source": None,
                    "new_head_digest": None,
                    "stack_digest": None,
                    "snapshot": None,
                    "conflicts": conflicts,
                    "stale_remeasure": stale_remeasure,
                    "reason": f"apply_failed:{','.join(conflicts)}",
                }
                with _campaign_lock(campaign_dir):
                    live = _still_own_batch()
                    if not live:
                        return {
                            "ok": True,
                            "drained": False,
                            "reason": "lost_race",
                            "head": _load_head(campaign_dir),
                        }
                    head = _load_head(campaign_dir)
                    if head["digest"] != head_digest_at_claim:
                        head_digest_at_claim = head["digest"]
                        head_tree = Path(head["tree"])
                        stale_remeasure = True
                        continue
                    write_json(campaign_dir / "merges" / f"m{merge_seq:04d}.json", receipt)
                    for ticket in live:
                        ticket["status"] = "apply_failed"
                        ticket["result"] = "apply_failed"
                        ticket["batch_id"] = merge_seq
                        write_json(_ticket_path(campaign_dir, ticket["ticket_id"]), ticket)
                return {
                    "ok": True,
                    "drained": True,
                    "promoted": False,
                    "receipt": receipt,
                    "head": _load_head(campaign_dir),
                }

            with _campaign_lock(campaign_dir):
                live = _still_own_batch()
                if not live:
                    return {
                        "ok": True,
                        "drained": False,
                        "reason": "lost_race",
                        "head": _load_head(campaign_dir),
                    }
                head = _load_head(campaign_dir)
                if head["digest"] != head_digest_at_claim:
                    head_digest_at_claim = head["digest"]
                    head_tree = Path(head["tree"])
                    stale_remeasure = True
                    continue

                try:
                    promoted = _beats(close_metric, float(head["metric"]), better, threshold)
                except (OverflowError, TypeError, ValueError) as exc:
                    receipt = {
                        "merge_seq": merge_seq,
                        "target_head_digest": head["digest"],
                        "members": members,
                        "pre_metrics": pre_metrics,
                        "gate_digest": gate_digest,
                        "close_metric": close_metric,
                        "close_metric_source": "stack_measure",
                        "stack_digest": stack_digest,
                        "snapshot": None,
                        "verdict": "discard_members",
                        "new_head_digest": None,
                        "conflicts": [f"comparison_error:{type(exc).__name__}"],
                        "stale_remeasure": stale_remeasure,
                        "reason": f"stack_comparison_failed:{type(exc).__name__}",
                    }
                    write_json(
                        campaign_dir / "merges" / f"m{merge_seq:04d}.json",
                        receipt,
                    )
                    for ticket in live:
                        ticket["status"] = "apply_failed"
                        ticket["result"] = "apply_failed"
                        ticket["batch_id"] = merge_seq
                        write_json(
                            _ticket_path(campaign_dir, ticket["ticket_id"]),
                            ticket,
                        )
                    return {
                        "ok": True,
                        "drained": True,
                        "promoted": False,
                        "receipt": receipt,
                        "head": head,
                        "deferred": deferred,
                    }
                if not promoted:
                    receipt = {
                        "merge_seq": merge_seq,
                        "target_head_digest": head["digest"],
                        "members": members,
                        "pre_metrics": pre_metrics,
                        "gate_digest": gate_digest,
                        "close_metric": close_metric,
                        "close_metric_source": "stack_measure",
                        "stack_digest": stack_digest,
                        "snapshot": None,
                        "verdict": "retain",
                        "new_head_digest": None,
                        "conflicts": [],
                        "stale_remeasure": stale_remeasure,
                        "reason": "stack_not_better",
                    }
                    write_json(campaign_dir / "merges" / f"m{merge_seq:04d}.json", receipt)
                    for ticket in live:
                        ticket["status"] = "discarded"
                        ticket["result"] = "discarded"
                        ticket["batch_id"] = merge_seq
                        write_json(_ticket_path(campaign_dir, ticket["ticket_id"]), ticket)
                    return {
                        "ok": True,
                        "drained": True,
                        "promoted": False,
                        "receipt": receipt,
                        "head": head,
                        "deferred": deferred,
                    }

                # Contract order: (1) immutable snapshot (2) receipt (3) project HEAD.
                gen, dest = _next_free_head_gen(campaign_dir, int(head["gen"]) + 1)
                shutil.copytree(stacked, dest, ignore=_tree_copy_ignore)
                new_digest = _tree_digest(dest)
                receipt = {
                    "merge_seq": merge_seq,
                    "target_head_digest": head["digest"],
                    "members": members,
                    "pre_metrics": pre_metrics,
                    "gate_digest": gate_digest,
                    "close_metric": close_metric,
                    "close_metric_source": "stack_measure",
                    "stack_digest": stack_digest,
                    "snapshot": str(dest.resolve()),
                    "head_gen": gen,
                    "verdict": "promote",
                    "new_head_digest": new_digest,
                    "conflicts": [],
                    "stale_remeasure": stale_remeasure,
                    "reason": "promoted",
                }
                write_json(campaign_dir / "merges" / f"m{merge_seq:04d}.json", receipt)
                head = {
                    "digest": new_digest,
                    "tree": str(dest.resolve()),
                    "gen": gen,
                    "metric": close_metric,
                    "note": f"merge:{merge_seq}",
                    "merge_seq": merge_seq,
                    "gate_digest": gate_digest,
                }
                write_json(_head_path(campaign_dir), head)
                budget = _load_budget(campaign_dir)
                budget["merge_count"] = int(budget.get("merge_count", 0)) + 1
                _save_budget(campaign_dir, budget)
                for ticket in live:
                    ticket["status"] = "merged"
                    ticket["result"] = "merged"
                    ticket["batch_id"] = merge_seq
                    write_json(_ticket_path(campaign_dir, ticket["ticket_id"]), ticket)
                return {
                    "ok": True,
                    "drained": True,
                    "promoted": True,
                    "receipt": receipt,
                    "head": head,
                    "deferred": deferred,
                }
    finally:
        if lease_handle is not None:
            try:
                _fd_unlock(lease_handle.fileno())
            finally:
                lease_handle.close()
