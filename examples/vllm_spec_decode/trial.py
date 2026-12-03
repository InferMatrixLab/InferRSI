"""Measure a prepared vLLM Completions endpoint, or compare two greedy runs."""

import argparse
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def summarize_acceptance(records):
    """Missing telemetry makes the aggregate unavailable, not zero."""
    if not records or any(record is None for record in records):
        return None
    accepted = proposed = steps = 0
    for record in records:
        counts = [
            record[key]
            for key in ("num_accepted_draft_tokens", "num_draft_tokens", "num_spec_steps")
        ]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("invalid speculative decoding counters")
        n_accepted, n_proposed, n_steps = counts
        if n_accepted > n_proposed:
            raise ValueError("accepted more tokens than proposed")
        accepted += n_accepted
        proposed += n_proposed
        steps += n_steps
    return {
        "num_accepted_draft_tokens": accepted,
        "num_draft_tokens": proposed,
        "num_spec_steps": steps,
        "draft_acceptance_rate": accepted / proposed if proposed else None,
        "mean_acceptance_length": 1 + accepted / steps if steps else None,
    }


def measure(args):
    prompt_bytes = args.prompts.read_bytes()
    prompts = json.loads(prompt_bytes)
    if (
        not isinstance(prompts, list)
        or not prompts
        or not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts)
    ):
        raise ValueError("prompts must be a nonempty JSON array of nonempty strings")
    if args.max_tokens < 2 or args.concurrency < 1:
        raise ValueError("TPOT requires max-tokens >= 2 and concurrency >= 1")

    sampling = dict(
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=0,
        ignore_eos=True,
        return_token_ids=True,
        n=1,
    )

    def complete(prompt):
        request = Request(
            args.base_url.rstrip("/") + "/completions",
            data=json.dumps({**sampling, "prompt": prompt}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
        tokens = result["choices"][0]["token_ids"]
        if (
            not isinstance(tokens, list)
            or len(tokens) != args.max_tokens
            or any(type(token) is not int for token in tokens)
        ):
            raise ValueError("expected a full-length sequence of generated token IDs")
        metrics = result.get("metrics") or {}
        generation_ms = metrics.get("generation_time_ms")
        if (
            type(generation_ms) not in (int, float)
            or not math.isfinite(generation_ms)
            or generation_ms < 0
        ):
            raise ValueError("missing or invalid generation_time_ms; enable per-request metrics")
        return {
            "token_ids": tokens,
            "tpot_ms": generation_ms / (len(tokens) - 1),
            "speculative_decoding": metrics.get("speculative_decoding"),
        }

    complete(prompts[0])  # Untimed warmup, including first-request initialization.
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        start = time.perf_counter()
        rows = list(pool.map(complete, prompts))
        elapsed = time.perf_counter() - start
    return {
        "protocol": {
            **sampling,
            "prompts_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
            "concurrency": args.concurrency,
        },
        "metrics": {
            "mean_tpot_ms": statistics.mean(row["tpot_ms"] for row in rows),
            "output_tokens_per_second": sum(len(row["token_ids"]) for row in rows) / elapsed,
        },
        "speculative_decoding": summarize_acceptance([row["speculative_decoding"] for row in rows]),
        "requests": rows,
    }


def check_parity(reference, candidate):
    if reference["protocol"] != candidate["protocol"]:
        raise ValueError("different workload or sampling settings")
    if not reference["requests"] or len(reference["requests"]) != len(candidate["requests"]):
        raise ValueError("missing requests or different request counts")
    for index, (left, right) in enumerate(zip(reference["requests"], candidate["requests"])):
        expected, actual = left["token_ids"], right["token_ids"]
        for position, (a, b) in enumerate(zip(expected, actual)):
            if a != b:
                raise ValueError(f"request {index}, token {position}: expected {a}, got {b}")
        if len(expected) != len(actual):
            raise ValueError(
                f"request {index}, token {min(len(expected), len(actual))}: length mismatch"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--model", required=True, help="served model name")
    run.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.json"))
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--max-tokens", type=int, default=64)
    run.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("check")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "measure":
        args.output.write_text(json.dumps(measure(args), indent=2, allow_nan=False) + "\n")
    else:
        check_parity(
            json.loads(args.reference.read_bytes()), json.loads(args.candidate.read_bytes())
        )


if __name__ == "__main__":
    main()
