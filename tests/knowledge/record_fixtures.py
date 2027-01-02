"""Small synthetic fixtures for Record applicability tests.

The candidate Record is delivered by a separate PR.  These tests exercise the
contract and reader with an isolated copy of the existing Record so the
implementation PR does not duplicate candidate knowledge data.
"""

import json
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "src/inferrsi/knowledge/data/skill_library"
READY = "ready.cuda.llm.recurrent_state_drafting"
ENGINE = "run-only-on-the-verified-engine"
FIXTURE_WHEN = {"model": "Qwen3.8-27B", "engine": "SGLang", "dtype": "BF16"}


def ready_record():
    """Return the candidate-shaped ReaDy Record without writing to the tree."""

    path = LIBRARY / "records" / f"{READY}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    when = deepcopy(FIXTURE_WHEN)
    for claim in record["claims"]:
        claim_id = claim["id"]
        if claim_id in {
            "committed-state-read-per-proposal",
            "state-freshness-is-engine-owned",
        }:
            claim["when"] = deepcopy(when)
            claim["analogue_on"] = ["model"]
        elif claim_id in {
            "reader-rank-eight-residual",
            "reader-buffer-and-block-limits",
            "run-fails-closed-on-mismatch",
            "verification-patches",
            "triton-reader-is-partial-fusion",
            "deployment-scope-limits",
        }:
            claim["when"] = deepcopy(when)
        elif claim_id in {
            "validation-is-functional-equivalence",
            "reported-speedup-is-paper-attributed",
        }:
            claim["unrestricted"] = {
                "engine": (
                    "Historical attribution only. The cited result makes no "
                    "transfer claim about the caller's engine."
                )
            }
        elif claim_id == "no-state-control-absent-in-repo":
            claim["unrestricted"] = {
                "model": "Matching training recipes isolates adaptation across drafter models.",
                "engine": (
                    "The control compares training conditions independently of the "
                    "serving engine."
                ),
            }

    for recommendation in record["recommendations"]:
        recommendation_id = recommendation["id"]
        if recommendation_id == "attribute-speedup-to-the-paper":
            recommendation.update(
                when={"model": when["model"]},
                anchor="README results and VALIDATION.json",
                acceptance=(
                    "Attribute throughput to the paper under its stated conditions. "
                    "Require a separate local run for local claims."
                ),
                unrestricted={
                    "engine": (
                        "Historical attribution only. The cited result makes no "
                        "transfer claim about the caller's engine."
                    )
                },
            )
        elif recommendation_id == "separate-adaptation-from-state-access":
            recommendation.update(
                anchor="Drafter training recipe and decoding control",
                acceptance=(
                    "Compare matched training, data, block size and decoding settings "
                    "with and without state access."
                ),
                unrestricted={
                    "model": "Matching training recipes isolates adaptation across drafter models.",
                    "engine": (
                        "The control compares training conditions independently of the "
                        "serving engine."
                    ),
                },
            )
        elif recommendation_id == "trust-only-committed-state":
            recommendation.update(
                when=deepcopy(when),
                anchor="DraftBlockProposer.propose and request-to-token mapping",
                acceptance=(
                    "Force a mid-block mismatch. The next state must equal the accepted "
                    "prefix and exclude all rejected tokens."
                ),
                analogue_on=["model"],
            )
        elif recommendation_id == ENGINE:
            recommendation.update(
                when=deepcopy(when),
                anchor="prepare_engine.py, environment.json and launcher preflight",
                acceptance=(
                    "Before launch, verify the exact clean SGLang revision, Python tree "
                    "digest, checkpoint hashes and environment against the cited manifest. "
                    "Stop on any mismatch or missing check."
                ),
            )
        elif recommendation_id == "respect-reader-batch-and-block-limits":
            recommendation.update(
                when=deepcopy(when),
                anchor="Reader injection hook and proposer batch guard",
                acceptance=(
                    "Require draft block 7, at most 4 requests per proposal and concurrency "
                    "1 for validation comparisons."
                ),
            )

    record["searchspace"] = [["Accelerator", "Verify"]]
    record["scope_review"] = {
        "decision": "confirmed",
        "rechecked_at": "2026-12-31T09:49:40Z",
        "reason": (
            "Rechecked the cited source bytes and the launcher and preparation requirements. "
            "The SGLang revision and digest agree with the environment manifest. Recheck them "
            "locally before use. No engine run or new measurement."
        ),
    }
    for source in record["sources"]:
        source["rechecked_at"] = "2026-12-31"
    return record


def ready_route():
    """Return the candidate-shaped route card without writing to the tree."""

    path = LIBRARY / "tasks/inference-task-router/references/routes/performance.json"
    route = json.loads(path.read_text(encoding="utf-8"))
    route["record_cells"] = [["Accelerator", "Verify"]]
    return route


def ready_record_bytes():
    return json.dumps(ready_record(), indent=2).encode("utf-8")
