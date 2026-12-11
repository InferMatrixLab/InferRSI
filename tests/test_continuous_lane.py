"""Continuous Lane offline primitives — #268-shaped open/claim/serve/drain."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from inferrsi.harness.continuous_lane import (
    cancel_continuous_lane_ticket,
    claim_continuous_lane_ticket,
    continuous_lane_ticket_status,
    drain_continuous_lane_merge,
    mark_measure_budget_started,
    open_continuous_lane,
    serve_continuous_lane_ticket,
)


def _seed(root: Path, score: float = 100.0) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "score.txt").write_text(f"{score}\n")
    (root / "lane_a").mkdir()
    (root / "lane_b").mkdir()
    (root / "lane_a" / "x.txt").write_text("a\n")
    (root / "lane_b" / "y.txt").write_text("b\n")
    return root


def _spec(**kwargs) -> dict:
    body = {
        "campaign_id": "test-cl",
        "budget_total": 10,
        "max_batch_size": 1,
        "metric": {
            "name": "score",
            "better": "lower",
            "file": "score.txt",
            "min_improvement_pct": 1.0,
        },
        "lanes": [
            {"id": "L_a", "globs": ["lane_a/*", "score.txt"]},
            {"id": "L_b", "globs": ["lane_b/*"]},
        ],
    }
    body.update(kwargs)
    return body


class ContinuousLaneAPITests(unittest.TestCase):
    def test_open_claim_serve_drain_promote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            opened = open_continuous_lane(_spec(), seed, camp)
            self.assertTrue(opened["ok"])
            self.assertEqual(opened["head"]["metric"], 100.0)

            claimed = claim_continuous_lane_ticket(camp, "L_a")
            self.assertTrue(claimed["ok"], claimed)
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            work.joinpath("score.txt").write_text("80\n")
            work.joinpath("lane_a", "x.txt").write_text("a2\n")

            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            self.assertTrue(served["enqueued"])
            self.assertEqual(served["ticket"]["status"], "queued_merge")
            self.assertTrue(served["ticket"]["measure_budget_started"])

            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained["ok"], drained)
            self.assertTrue(drained["promoted"], drained)
            self.assertEqual(drained["receipt"]["close_metric_source"], "stack_measure")
            self.assertEqual(drained["head"]["metric"], 80.0)
            self.assertTrue((camp / "merges" / f"{drained['receipt']['merge_seq']}.json").is_file())

    def test_no_barrier_interleaved_claims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            # Disjoint globs; both may edit score.txt bytes for admission measure,
            # but only L_a owns score.txt for merge apply.
            open_continuous_lane(_spec(), seed, camp)
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            self.assertTrue(a["ok"] and b["ok"])

            done = {"B": False}

            def slow_a() -> None:
                time.sleep(0.2)
                (Path(a["ticket"]["work_tree"]) / "score.txt").write_text("85\n")
                serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])

            def fast_b() -> None:
                # Serve reads score.txt even if not in L_b globs (admission only).
                (Path(b["ticket"]["work_tree"]) / "score.txt").write_text("88\n")
                (Path(b["ticket"]["work_tree"]) / "lane_b" / "y.txt").write_text("b2\n")
                serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
                done["B"] = True

            t_a = threading.Thread(target=slow_a)
            t_b = threading.Thread(target=fast_b)
            t_a.start()
            time.sleep(0.02)
            t_b.start()
            t_b.join(timeout=2)
            self.assertTrue(done["B"], "B must finish while A still serving")
            t_a.join(timeout=2)
            st_b = continuous_lane_ticket_status(camp, b["ticket"]["ticket_id"])
            self.assertEqual(st_b["ticket"]["status"], "queued_merge")

    def test_stale_ticket_remeasure_on_drain(self) -> None:
        """B's PASS was vs old HEAD; drain after A promotes must stack_measure on new HEAD."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            # Disjoint globs: A owns score.txt; B only touches lane_b (admission via
            # a tiny score edit is avoided — B passes by also listing score for
            # claim-baseline compare, but drain apply only overlays lane_b).
            open_continuous_lane(_spec(max_batch_size=1), seed, camp)
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            (Path(a["ticket"]["work_tree"]) / "score.txt").write_text("60\n")
            # B cannot change score (not in globs); force PASS by threshold 0 and
            # identical score — delta 0 is not <= -0 with our pass rule.
            # Use negative threshold path: better lower, threshold 0 means any
            # metric < baseline passes. Keep score same → not pass.
            # So give L_b score.txt in globs only for measurement ownership in serve
            # by writing score in work (serve reads whole tree file, not globs).
            (Path(b["ticket"]["work_tree"]) / "score.txt").write_text("90\n")
            (Path(b["ticket"]["work_tree"]) / "lane_b" / "y.txt").write_text("b2\n")
            serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
            serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            self.assertEqual(
                continuous_lane_ticket_status(camp, b["ticket"]["ticket_id"])["ticket"]["status"],
                "queued_merge",
            )
            first = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(first["promoted"], first)
            self.assertEqual(first["receipt"]["members"], [a["ticket"]["ticket_id"]])
            # Second drain: B is stale vs new HEAD; must still stack_measure
            second = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(second["drained"], second)
            self.assertEqual(second["receipt"]["close_metric_source"], "stack_measure")
            self.assertEqual(second["receipt"]["target_head_digest"], first["head"]["digest"])
            # B only overlays lane_b; score stays 60 from A's HEAD → not better → retain
            self.assertFalse(second["promoted"])
            self.assertEqual(second["receipt"]["verdict"], "retain")

    def test_attempt_charge_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(budget_total=3), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            cancelled = cancel_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(cancelled["ok"])
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 0)

            claimed2 = claim_continuous_lane_ticket(camp, "L_a")
            tid2 = claimed2["ticket"]["ticket_id"]
            started = mark_measure_budget_started(camp, tid2)
            self.assertTrue(started["charged"])
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)
            # Boot-style failure after charge: serve with missing metric file
            Path(claimed2["ticket"]["work_tree"], "score.txt").unlink()
            served = serve_continuous_lane_ticket(camp, tid2)
            self.assertEqual(served["ticket"]["status"], "failed")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)


if __name__ == "__main__":
    unittest.main()
