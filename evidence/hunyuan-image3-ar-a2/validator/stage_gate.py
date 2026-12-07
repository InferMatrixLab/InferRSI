"""Full-stage Hunyuan AR receipts: explicit run path, three indexed pairs, token parity.

The InferRSI CLI may still print PASS at a zero gain threshold. This module is the
campaign gate: exact tokens across both arms, every paired delta positive, and
median gain above max(1%, baseline peak-to-peak spread).
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

TRIALS = ("trial-001", "trial-002", "trial-003")
ARMS = ("baseline", "candidate")


class StageGateError(ValueError):
    """Receipt layout or campaign-gate failure."""


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _token_map(value) -> dict:
    if not isinstance(value, dict) or not value:
        raise StageGateError("expected a nonempty token map")
    return value


def sequence_fingerprint(row: dict) -> str:
    """Stable digest of timed batches + held-out tokens. Never returns the tokens."""
    if isinstance(row.get("sequence_hash"), str) and len(row["sequence_hash"]) == 64:
        return row["sequence_hash"]
    payload = {
        "token_ids": _token_map(row["token_ids"]),
        "round_tokens": row["round_tokens"],
        "held_out_token_ids": _token_map(row["held_out_token_ids"]),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _assert_token_shapes(row: dict) -> None:
    token_ids = _token_map(row["token_ids"])
    held = _token_map(row["held_out_token_ids"])
    rounds = row["round_tokens"]
    if len(token_ids) != 8:
        raise StageGateError(f"timed token_ids must cover 8 prompts, got {len(token_ids)}")
    if len(held) != 1:
        raise StageGateError(f"held_out_token_ids must cover 1 prompt, got {len(held)}")
    if not isinstance(rounds, list) or len(rounds) != 5:
        raise StageGateError("round_tokens must list 5 batches")
    lengths = [len(ids) for ids in [*token_ids.values(), *held.values()]]
    if any(n != 32 for n in lengths):
        raise StageGateError("every sequence must be 32 greedy tokens")
    if any(batch != token_ids for batch in rounds):
        raise StageGateError("across-round greedy token mismatch")
    samples = row.get("samples")
    if not isinstance(samples, list) or len(samples) != 3 or min(samples) <= 0:
        raise StageGateError("samples must be three positive durations")
    if not isinstance(row.get("output_tps"), (int, float)) or not math.isfinite(row["output_tps"]):
        raise StageGateError("output_tps missing")


def _revision(trial_dir: Path) -> str | None:
    source = trial_dir / "source.json"
    if not source.exists():
        return None
    data = _read_json(source)
    return data.get("before", {}).get("head") or data.get("after", {}).get("head")


def load_run(
    run_dir: Path,
    *,
    require_candidate: bool = True,
    baseline_rev: str | None = None,
    candidate_rev: str | None = None,
) -> dict:
    """Load three indexed receipts per required arm. ``run_dir`` is the run, not its parent."""
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise StageGateError(f"run directory not found: {run_dir}")
    if run_dir.name in ARMS:
        raise StageGateError("pass the InferRSI run directory, not an arm subdirectory")
    arms = ARMS if require_candidate else ("baseline",)
    receipts: dict[tuple[str, int], dict] = {}
    for arm in arms:
        for index, trial in enumerate(TRIALS, start=1):
            trial_dir = run_dir / arm / trial
            result_path = trial_dir / "result.json"
            if not result_path.is_file():
                raise StageGateError(f"missing {arm}/{trial}/result.json under {run_dir.name}")
            row = _read_json(result_path)
            _assert_token_shapes(row)
            revision = _revision(trial_dir)
            expected_rev = baseline_rev if arm == "baseline" else candidate_rev
            if expected_rev and revision and revision != expected_rev:
                raise StageGateError(
                    f"{arm}/{trial} revision {revision} != pinned {expected_rev}"
                )
            if expected_rev and revision is None:
                raise StageGateError(f"{arm}/{trial} has no source.json revision to pin")
            pair_id = f"{run_dir.name}/pair-{index}"
            receipts[(arm, index)] = {
                "path": str(result_path),
                "arm": arm,
                "trial": trial,
                "index": index,
                "pair_id": pair_id,
                "output_tps": float(row["output_tps"]),
                "revision": revision,
                "sequence_hash": sequence_fingerprint(row),
            }
    if require_candidate:
        extra = sorted(run_dir.glob("*/trial-*/result.json"))
        expected = {Path(item["path"]) for item in receipts.values()}
        unexpected = [str(path) for path in extra if path.resolve() not in expected]
        if unexpected:
            raise StageGateError(f"unexpected trial receipts: {unexpected}")
    return receipts


def check_token_parity(receipts: dict[tuple[str, int], dict]) -> str:
    hashes = {item["sequence_hash"] for item in receipts.values()}
    if len(hashes) != 1:
        raise StageGateError("token sequences differ across matched trials")
    return next(iter(hashes))


def full_stage_verdict(receipts: dict[tuple[str, int], dict], *, min_improvement_pct: float = 1.0) -> dict:
    if any((arm, index) not in receipts for arm in ARMS for index in (1, 2, 3)):
        raise StageGateError("full-stage verdict needs three baseline and three candidate trials")
    sequence_hash = check_token_parity(receipts)
    baseline = [receipts[("baseline", i)]["output_tps"] for i in (1, 2, 3)]
    candidate = [receipts[("candidate", i)]["output_tps"] for i in (1, 2, 3)]
    pair_ids = [receipts[("baseline", i)]["pair_id"] for i in (1, 2, 3)]
    paired_pct = [100.0 * (c - b) / b for b, c in zip(baseline, candidate)]
    base_median = statistics.median(baseline)
    cand_median = statistics.median(candidate)
    spread_pct = 100.0 * (max(baseline) - min(baseline)) / base_median
    threshold = max(float(min_improvement_pct), spread_pct)
    median_gain = 100.0 * (cand_median - base_median) / base_median
    losing = [pair_ids[i] for i, delta in enumerate(paired_pct) if delta <= 0]
    reasons = []
    if losing:
        reasons.append(f"non-positive pair(s): {', '.join(losing)}")
    if median_gain <= threshold:
        reasons.append(
            f"median gain {median_gain:.4f}% does not exceed max(1%, baseline spread {spread_pct:.4f}%)"
        )
    verdict = "PASS" if not reasons else "FAIL"
    return {
        "verdict": verdict,
        "diagnostic_only": False,
        "pair_ids": pair_ids,
        "baseline_tps": baseline,
        "candidate_tps": candidate,
        "paired_pct": paired_pct,
        "baseline_median": base_median,
        "candidate_median": cand_median,
        "median_gain_pct": median_gain,
        "baseline_spread_pct": spread_pct,
        "threshold_pct": threshold,
        "sequence_hash": sequence_hash,
        "reasons": reasons,
    }
