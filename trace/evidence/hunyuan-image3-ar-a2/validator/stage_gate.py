"""R19 offline checks. Only observed batches, held-outs and logged durations are inputs."""

import hashlib
import json
import math
import re
from statistics import median


class StageGateError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise StageGateError(message)


def token_map(rows, count):
    require(isinstance(rows, dict) and len(rows) == count, "wrong prompt count")
    for key, tokens in rows.items():
        require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "invalid prompt ID")
        require(isinstance(tokens, list) and len(tokens) == 32, "expected 32 tokens")
        require(all(type(t) is int and t >= 0 for t in tokens), "invalid token ID")
    return rows


def sequence_fingerprint(row):
    require(isinstance(row, dict), "expected a result object")
    tokens = token_map(row.get("token_ids"), 8)
    held = token_map(row.get("held_out_token_ids"), 1)
    require(tokens.keys().isdisjoint(held), "held-out prompt reused")
    batches = row.get("round_tokens")
    require(isinstance(batches, list) and len(batches) == 5, "expected five batches")
    for batch in batches:
        require(token_map(batch, 8) == tokens, "batch differs from reference tokens")
    payload = {"token_ids": tokens, "round_tokens": batches, "held_out_token_ids": held}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    actual = digest.hexdigest()
    if "sequence_hash" in row:
        require(row["sequence_hash"] == actual, "declared digest differs from observed tokens")
    return actual


def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def trial(row, source, log, arm, revision):
    require(isinstance(source, dict) and source.get("side") == arm, "wrong source arm")
    for which in ("before", "after"):
        snap = source.get(which)
        require(isinstance(snap, dict) and snap.get("head") == revision, f"{which} pin mismatch")
        require(snap.get("available") is True and snap.get("dirty") is False, "unclean source")
    digest = sequence_fingerprint(row)
    samples = row.get("samples")
    require(isinstance(samples, list) and len(samples) == 3, "expected three timed samples")
    require(all(positive(rate) for rate in samples), "invalid rate")
    require(
        positive(row.get("output_tps")) and median(samples) == row["output_tps"],
        "trial median disagrees with samples",
    )
    lines = log.splitlines()
    require(len(lines) == 5, "missing or extra logged batch")
    rates = []
    for index, line in enumerate(lines):
        match = re.fullmatch(rf"round={index} requests=8 duration=(\d+\.\d{{4}})", line)
        require(match, "invalid batch log or order")
        seconds = float(match[1])
        require(positive(seconds), "invalid duration")
        if index >= 2:
            count = sum(map(len, row["round_tokens"][index].values()))
            # The worker prints elapsed wall time to four decimal places.
            require(f"{count / samples[index - 2]:.4f}" == match[1], "rate and log disagree")
            rates.append(count / seconds)
    return digest, median(rates)


def full_stage_verdict(baseline, candidate):
    """Apply both the Issue floor and the stricter recorded R19 protocol."""
    for rates in (baseline, candidate):
        require(len(rates) == 3 and all(map(positive, rates)), "invalid arm")
    base, cand = median(baseline), median(candidate)
    gains = [100 * (c - b) / b for b, c in zip(baseline, candidate)]
    spread = 100 * (max(baseline) - min(baseline)) / base
    gain = 100 * (cand - base) / base
    require(all(map(math.isfinite, [*gains, gain, spread])), "non-finite comparison")
    passed = min(gains) > 0 and gain > max(1.0, spread) and gain >= 2.0
    return {
        "baseline_tps": base,
        "candidate_tps": cand,
        "gain_pct": gain,
        "paired_pct": gains,
        "baseline_spread_pct": spread,
        "meets_rate_gate": passed,
    }


def evaluate(run, pins, read_json, read_text):
    """Read a single indexed run. Callers supply the versioned plan and archive readers."""
    require(run in pins, "run has no frozen pins")
    plan = pins[run]
    rates = {}
    observed = {}
    reference = sequence_fingerprint(read_json(f"{run}/anchor-1.json"))
    require(
        reference == sequence_fingerprint(read_json(f"{run}/anchor-2.json")),
        "A/A controls disagree",
    )
    for arm in ("baseline", "candidate"):
        pin = plan.get(arm)
        require(isinstance(pin, str) and re.fullmatch("[0-9a-f]{40}", pin), "missing revision")
        rates[arm] = []
        for i in range(1, 4):
            name = f"{run}/{arm}/trial-{i:03d}"
            row = read_json(name + "/result.json")
            digest, rate = trial(
                row, read_json(name + "/source.json"), read_text(name + "/rounds.log"), arm, pin
            )
            require(digest == reference, f"token mismatch in {name}")
            rates[arm].append(rate)
            observed[name] = {"logged_tokens_per_second": rate, "reported_tps": row["output_tps"]}
    require(plan["baseline"] != plan["candidate"], "identical revision pins")
    summary = full_stage_verdict(rates["baseline"], rates["candidate"])
    summary.update(
        run=run,
        sequence_hash=reference,
        token_exact=True,
        qualification="INCONCLUSIVE",
        qualified=False,
    )
    return summary, observed
