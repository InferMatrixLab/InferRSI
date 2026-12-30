"""Continuous Lane offline primitives — #268-shaped open/claim/serve/drain."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from inferrsi.harness.continuous_lane import (
    cancel_continuous_lane_ticket,
    claim_continuous_lane_ticket,
    continuous_lane_ticket_status,
    drain_continuous_lane_merge,
    mark_measure_budget_started,
    narrow_continuous_lane_ticket_globs,
    open_continuous_lane,
    recover_continuous_lane_head,
    replay_continuous_lane_merge_evidence,
    serve_continuous_lane_ticket,
)
from inferrsi.harness.continuous_lane.primitives import (
    CampaignPlanError,
    _rebuild_merge_queue,
    _tree_digest,
    write_json,
)


def _tree_digest_safe(path: Path) -> str:
    return _tree_digest(path)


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


def _member_ids(receipt: dict) -> list[str]:
    out = []
    for member in receipt.get("members") or []:
        if isinstance(member, dict):
            out.append(str(member.get("ticket_id") or member.get("attempt_id")))
        else:
            out.append(str(member))
    return out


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
            receipt = drained["receipt"]
            self.assertEqual(receipt["close_metric_source"], "stack_measure")
            self.assertEqual(receipt["merge_seq"], 1)
            self.assertIsNotNone(receipt.get("stack_digest"))
            self.assertIsNotNone(receipt.get("snapshot"))
            self.assertEqual(receipt.get("gate_digest"), opened["plan"]["campaign_digest"])
            self.assertEqual(_member_ids(receipt), [ticket_id])
            self.assertEqual(
                receipt["members"][0]["base_digest"], claimed["ticket"]["base_digest"]
            )
            self.assertEqual(drained["head"]["metric"], 80.0)
            self.assertTrue((camp / "merges" / "m0001.json").is_file())

    def test_no_barrier_interleaved_claims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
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

    def test_drain_typeclash_writes_apply_failed_receipt(self) -> None:
        """File parent vs dir overlay → discard receipt; queue not wedged."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = base / "seed"
            seed.mkdir()
            (seed / "score.txt").write_text("100\n")
            (seed / "utils").write_text("was-file\n")
            (seed / "lane_b").mkdir()
            (seed / "lane_b" / "y.txt").write_text("b\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["utils/*", "score.txt"]},
                        {"id": "L_b", "globs": ["lane_b/*"]},
                    ]
                ),
                seed,
                camp,
            )
            a = claim_continuous_lane_ticket(camp, "L_a")
            work = Path(a["ticket"]["work_tree"])
            (work / "utils").unlink()
            (work / "utils").mkdir()
            (work / "utils" / "h.txt").write_text("helper\n")
            (work / "score.txt").write_text("40\n")
            serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
            self.assertEqual(
                continuous_lane_ticket_status(camp, a["ticket"]["ticket_id"])["ticket"][
                    "status"
                ],
                "queued_merge",
            )
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("drained"), drained)
            self.assertFalse(drained.get("promoted"), drained)
            self.assertEqual(drained["receipt"]["verdict"], "discard_members")
            self.assertTrue(
                any(str(c).startswith("typeclash:") for c in drained["receipt"]["conflicts"]),
                drained["receipt"],
            )
            self.assertEqual(
                continuous_lane_ticket_status(camp, a["ticket"]["ticket_id"])["ticket"][
                    "status"
                ],
                "apply_failed",
            )
            # Lane is free after apply_failed; a clean score-only edit can promote.
            a2 = claim_continuous_lane_ticket(camp, "L_a")
            (Path(a2["ticket"]["work_tree"]) / "score.txt").write_text("40\n")
            serve_continuous_lane_ticket(camp, a2["ticket"]["ticket_id"])
            second = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(second.get("promoted"), second)
            self.assertEqual(second["head"]["metric"], 40.0)

    def test_claim_base_digest_matches_forked_tree(self) -> None:
        """.git noise ignored consistently; claim digest equals forked base."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "lane_a" / ".git").write_text("gitdir: /tmp/x\n")
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket = claimed["ticket"]
            base_tree = Path(ticket["base_tree"])
            self.assertFalse((base_tree / "lane_a" / ".git").exists())
            self.assertEqual(ticket["base_digest"], _tree_digest_safe(base_tree))
            work = Path(ticket["work_tree"])
            (work / "score.txt").write_text("60\n")
            (work / "lane_a" / ".git").write_text("should-not-enter-diff\n")
            serve_continuous_lane_ticket(camp, ticket["ticket_id"])
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head_tree = Path(drained["head"]["tree"])
            self.assertFalse((head_tree / "lane_a" / ".git").exists())
            # Second claim still binds digest to the forked snapshot.
            claimed2 = claim_continuous_lane_ticket(camp, "L_a")
            base2 = Path(claimed2["ticket"]["base_tree"])
            self.assertEqual(
                claimed2["ticket"]["base_digest"], _tree_digest_safe(base2)
            )
            self.assertEqual(claimed2["ticket"]["base_digest"], drained["head"]["digest"])

    def test_m0_refuses_managed_path_delete(self) -> None:
        """Edit+delete under globs must not silently settle a different tree."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "lane_a" / "edit.py").write_text("old\n")
            (seed / "lane_a" / "delete.py").write_text("gone\n")
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("60\n")
            (work / "lane_a" / "edit.py").write_text("new\n")
            (work / "lane_a" / "delete.py").unlink()
            served = serve_continuous_lane_ticket(camp, claimed["ticket"]["ticket_id"])
            self.assertFalse(served.get("enqueued"), served)
            ticket = served["ticket"]
            self.assertEqual(ticket["status"], "failed")
            self.assertIn("managed path deletes", ticket.get("error", ""))
            self.assertIn("lane_a/delete.py", ticket.get("error", ""))
            self.assertEqual(
                continuous_lane_ticket_status(camp, claimed["ticket"]["ticket_id"])[
                    "ticket"
                ]["status"],
                "failed",
            )
            queue = json.loads((camp / "merge-queue.json").read_text())
            self.assertEqual(queue.get("tickets"), [])

    def test_m0_rejects_max_batch_size_gt_one(self) -> None:
        """M0 refuses plan/caller max_batch_size > 1 (multi-ticket is M1)."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            with self.assertRaisesRegex(CampaignPlanError, "max_batch_size=1"):
                open_continuous_lane(_spec(max_batch_size=2), seed, camp)
            open_continuous_lane(_spec(max_batch_size=1), seed, camp)
            with self.assertRaisesRegex(CampaignPlanError, "max_batch_size=1"):
                drain_continuous_lane_merge(camp, max_batch_size=2)

    def test_open_allows_overlapping_recommended_globs(self) -> None:
        """Recommended plan globs may overlap; live ownership is checked at serve."""
        overlapping = [
            (["*"], ["lane_b/*"]),
            (["*.py"], ["lane_b/*"]),
            (["*"], ["*"]),
        ]
        for left, right in overlapping:
            with self.subTest(left=left, right=right), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                seed = _seed(base / "seed", 100.0)
                camp = base / "camp"
                opened = open_continuous_lane(
                    _spec(
                        lanes=[
                            {"id": "L_a", "globs": left},
                            {"id": "L_b", "globs": right},
                        ]
                    ),
                    seed,
                    camp,
                )
                self.assertTrue(opened["ok"], opened)

    def test_overlapping_recommended_globs_serve_disjoint_edits(self) -> None:
        """Two lanes may share recommended globs if they change different paths."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["*"]},
                        {"id": "L_b", "globs": ["*"]},
                    ]
                ),
                seed,
                camp,
            )
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            Path(a["ticket"]["work_tree"], "lane_a", "x.txt").write_text("a2\n")
            Path(b["ticket"]["work_tree"], "lane_b", "y.txt").write_text("b2\n")
            served_a = serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
            served_b = serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            self.assertTrue(served_a["ok"], served_a)
            self.assertTrue(served_b["ok"], served_b)
            self.assertEqual(served_a["ticket"]["globs"], ["lane_a/x.txt"])
            self.assertEqual(served_b["ticket"]["globs"], ["lane_b/y.txt"])

    def test_serve_refuses_overlapping_live_paths_before_charge(self) -> None:
        """Same-path live edits refuse serve and leave attempt_count at 0."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["*"]},
                        {"id": "L_b", "globs": ["*"]},
                    ]
                ),
                seed,
                camp,
            )
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            Path(a["ticket"]["work_tree"], "lane_a", "x.txt").write_text("a2\n")
            Path(b["ticket"]["work_tree"], "lane_a", "x.txt").write_text("b2\n")
            served_a = serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
            served_b = serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            self.assertFalse(served_a["ok"], served_a)
            self.assertFalse(served_b["ok"], served_b)
            self.assertEqual(served_a.get("reason"), "overlapping live ticket paths")
            self.assertEqual(served_b.get("reason"), "overlapping live ticket paths")
            self.assertFalse(served_a.get("attempt_charged"))
            self.assertFalse(served_b.get("attempt_charged"))
            cancelled_b = cancel_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            self.assertTrue(cancelled_b["ok"], cancelled_b)
            served_a = serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
            self.assertTrue(served_a["ok"], served_a)
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)

    def test_serve_refuses_no_edit_before_charge(self) -> None:
        """Unchanged work tree must not burn an attempt at serve."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            narrowed = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertFalse(narrowed["ok"], narrowed)
            self.assertEqual(narrowed.get("reason"), "no_edit")
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertFalse(served["ok"], served)
            self.assertEqual(served.get("reason"), "no_edit")
            self.assertFalse(served.get("attempt_charged"))
            status = continuous_lane_ticket_status(camp, ticket_id)["ticket"]
            self.assertEqual(status["status"], "claimed")
            self.assertFalse(status.get("measure_budget_started"))
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 0)
            charged = mark_measure_budget_started(camp, ticket_id)
            self.assertFalse(charged["ok"], charged)
            self.assertEqual(charged.get("reason"), "no_edit")
            self.assertFalse(charged.get("attempt_charged"))
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 0)

    def test_serve_keeps_bracket_filename_ownership(self) -> None:
        """Narrowed ownership paths are literals, including fnmatch metacharacters."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "score[1].txt").write_text("keep\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score[1].txt").write_text("edited\n")
            (work / "score.txt").write_text("80\n")
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["status"], "queued_merge")
            self.assertIn("score[1].txt", served["ticket"]["globs"])
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "score[1].txt").read_text(), "edited\n")

    def test_mark_charge_freezes_ownership_before_later_edits(self) -> None:
        """Public charge must freeze literal ownership so later in-glob writes stay out of drain."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "extra.txt").write_text("orig\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            charged = mark_measure_budget_started(camp, ticket_id)
            self.assertTrue(charged["ok"], charged)
            self.assertTrue(charged["ticket"].get("globs_narrowed"), charged)
            self.assertEqual(charged["ticket"]["globs"], ["score.txt"])
            (work / "extra.txt").write_text("post-charge\n")
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["globs"], ["score.txt"])
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "score.txt").read_text(), "80\n")
            self.assertEqual((head / "extra.txt").read_text(), "orig\n")

    def test_charge_persists_freeze_before_budget_write(self) -> None:
        """Crash after budget write must resume the pre-charge frozen path set."""
        import inferrsi.harness.continuous_lane.primitives as prim

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "extra.txt").write_text("orig\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            real_save = prim._save_budget

            def crash_after_budget(campaign_dir: Path, budget: dict) -> None:
                real_save(campaign_dir, budget)
                raise RuntimeError("crash after budget")

            with patch.object(prim, "_save_budget", crash_after_budget):
                with self.assertRaises(RuntimeError):
                    mark_measure_budget_started(camp, ticket_id)
            ticket = json.loads((camp / "tickets" / f"{ticket_id}.json").read_text())
            self.assertEqual(ticket["globs"], ["score.txt"])
            self.assertTrue(ticket.get("globs_narrowed"), ticket)
            self.assertTrue(ticket.get("globs_frozen"), ticket)
            self.assertFalse(ticket.get("measure_budget_started"))
            budget = json.loads((camp / "budget.json").read_text())
            self.assertIn(ticket_id, budget.get("attempts", {}))
            (work / "extra.txt").write_text("post-charge\n")
            resumed = mark_measure_budget_started(camp, ticket_id)
            self.assertTrue(resumed["ok"], resumed)
            self.assertEqual(resumed["ticket"]["globs"], ["score.txt"])
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["globs"], ["score.txt"])
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "score.txt").read_text(), "80\n")
            self.assertEqual((head / "extra.txt").read_text(), "orig\n")

    def test_serve_survives_racy_live_tree_read(self) -> None:
        """Ownership scan must not crash if another live work tree changes mid-read."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["*"]},
                        {"id": "L_b", "globs": ["*"]},
                    ]
                ),
                seed,
                camp,
            )
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            Path(a["ticket"]["work_tree"], "score.txt").write_text("80\n")
            Path(b["ticket"]["work_tree"], "lane_b/y.txt").write_text("b2\n")
            b_score = Path(b["ticket"]["work_tree"], "score.txt")
            original = Path.read_bytes

            def flaky(self: Path) -> bytes:
                if self == b_score:
                    raise FileNotFoundError(self)
                return original(self)

            with patch.object(Path, "read_bytes", flaky):
                served = serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
            self.assertIn("ok", served, served)

    def test_charged_literal_globs_stay_reserved_after_revert(self) -> None:
        """A charged ticket keeps frozen path ownership even if the file reverts."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["*"]},
                        {"id": "L_b", "globs": ["*"]},
                    ]
                ),
                seed,
                camp,
            )
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            work_a = Path(a["ticket"]["work_tree"])
            work_b = Path(b["ticket"]["work_tree"])
            (work_a / "score.txt").write_text("80\n")
            charged = mark_measure_budget_started(camp, a["ticket"]["ticket_id"])
            self.assertTrue(charged["ok"], charged)
            self.assertEqual(charged["ticket"]["globs"], ["score.txt"])
            (work_a / "score.txt").write_text("100\n")
            (work_b / "score.txt").write_text("70\n")
            served_b = serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            self.assertFalse(served_b["ok"], served_b)
            self.assertEqual(served_b.get("reason"), "overlapping live ticket paths")
            self.assertFalse(served_b.get("attempt_charged"))
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)

    def test_charge_snapshots_owned_paths_after_precharge_revert(self) -> None:
        """First charge drops a narrowed path that was reverted before the attempt."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "extra.txt").write_text("orig\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            (work / "extra.txt").write_text("changed\n")
            narrowed = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertTrue(narrowed["ok"], narrowed)
            self.assertEqual(narrowed["ticket"]["globs"], ["extra.txt", "score.txt"])
            (work / "extra.txt").write_text("orig\n")
            charged = mark_measure_budget_started(camp, ticket_id)
            self.assertTrue(charged["ok"], charged)
            self.assertEqual(charged["ticket"]["globs"], ["score.txt"])
            self.assertTrue(charged.get("charged"), charged)
            (work / "extra.txt").write_text("post-charge\n")
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["globs"], ["score.txt"])
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "score.txt").read_text(), "80\n")
            self.assertEqual((head / "extra.txt").read_text(), "orig\n")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)
            self.assertEqual(list(budget.get("attempts", {})), [ticket_id])

    def test_uncharged_narrow_releases_reverted_path(self) -> None:
        """An uncharged ticket does not keep a reverted narrowed path reserved."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "extra.txt").write_text("orig\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["*"]},
                        {"id": "L_b", "globs": ["*"]},
                    ]
                ),
                seed,
                camp,
            )
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            work_a = Path(a["ticket"]["work_tree"])
            work_b = Path(b["ticket"]["work_tree"])
            (work_a / "score.txt").write_text("80\n")
            (work_a / "extra.txt").write_text("changed\n")
            narrowed = narrow_continuous_lane_ticket_globs(camp, a["ticket"]["ticket_id"])
            self.assertTrue(narrowed["ok"], narrowed)
            (work_a / "extra.txt").write_text("orig\n")
            (work_b / "extra.txt").write_text("from-b\n")
            served_b = serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            self.assertTrue(served_b["ok"], served_b)
            self.assertEqual(served_b["ticket"]["globs"], ["extra.txt"])

    def test_serve_snapshots_owned_paths_after_precharge_revert(self) -> None:
        """Serve charge also drops a narrowed path that was reverted before measure."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            (work / "lane_a" / "x.txt").write_text("changed\n")
            narrowed = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertTrue(narrowed["ok"], narrowed)
            self.assertEqual(narrowed["ticket"]["globs"], ["lane_a/x.txt", "score.txt"])
            (work / "lane_a" / "x.txt").write_text("a\n")
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["globs"], ["score.txt"])
            (work / "lane_a" / "x.txt").write_text("late\n")
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "score.txt").read_text(), "80\n")
            self.assertEqual((head / "lane_a" / "x.txt").read_text(), "a\n")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)

    def test_narrow_refuses_durable_charge_without_ticket_flag(self) -> None:
        """Crash after budget write must not let narrow expand frozen ownership."""
        import inferrsi.harness.continuous_lane.primitives as prim

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "extra.txt").write_text("orig\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            narrowed = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertTrue(narrowed["ok"], narrowed)
            self.assertEqual(narrowed["globs"], ["score.txt"])
            real_save = prim._save_budget

            def crash_after_budget(campaign_dir: Path, budget: dict) -> None:
                real_save(campaign_dir, budget)
                raise RuntimeError("crash after durable budget write")

            with patch.object(prim, "_save_budget", crash_after_budget):
                with self.assertRaises(RuntimeError):
                    mark_measure_budget_started(camp, ticket_id)
            ticket = json.loads((camp / "tickets" / f"{ticket_id}.json").read_text())
            self.assertFalse(ticket.get("measure_budget_started"))
            self.assertTrue(ticket.get("globs_frozen"))
            (work / "extra.txt").write_text("post-charge\n")
            widened = narrow_continuous_lane_ticket_globs(
                camp, ticket_id, globs=["score.txt", "extra.txt"]
            )
            self.assertFalse(widened["ok"], widened)
            self.assertTrue(widened.get("attempt_charged"), widened)
            status = continuous_lane_ticket_status(camp, ticket_id)["ticket"]
            self.assertEqual(status["globs"], ["score.txt"])
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["globs"], ["score.txt"])
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "score.txt").read_text(), "80\n")
            self.assertEqual((head / "extra.txt").read_text(), "orig\n")

    def test_narrow_ticket_globs_before_serve(self) -> None:
        """Narrow records changed paths, including allowlist files outside claim globs."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "lane_a" / "x.txt").write_text("a2\n")
            (work / "lane_b" / "y.txt").write_text("from-a\n")
            (work / "score.txt").write_text("80\n")
            narrowed = narrow_continuous_lane_ticket_globs(
                camp, ticket_id, globs=["lane_a/*", "lane_b/*", "score.txt"]
            )
            self.assertTrue(narrowed["ok"], narrowed)
            self.assertEqual(
                narrowed["ticket"]["globs"],
                ["lane_a/x.txt", "lane_b/y.txt", "score.txt"],
            )
            self.assertEqual(
                narrowed["ticket"]["recommended_globs"], ["lane_a/*", "score.txt"]
            )
            # A no-argument retry must not lose the explicitly widened scope.
            retried = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertTrue(retried["ok"], retried)
            self.assertEqual(retried["globs"], narrowed["globs"])
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "lane_b" / "y.txt").read_text(), "from-a\n")

    def test_narrow_without_globs_is_idempotent_after_narrow(self) -> None:
        """A second narrow with no globs keeps the already narrowed literal paths."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "lane_a" / "x.txt").write_text("a2\n")
            (work / "score.txt").write_text("80\n")
            first = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertTrue(first["ok"], first)
            self.assertEqual(first["ticket"]["globs"], ["lane_a/x.txt", "score.txt"])
            second = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertTrue(second["ok"], second)
            self.assertEqual(second["ticket"]["globs"], ["lane_a/x.txt", "score.txt"])
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "lane_a" / "x.txt").read_text(), "a2\n")

    def test_second_narrow_picks_up_later_recommended_edit(self) -> None:
        """A later no-arg narrow includes a new recommended-scope edit."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "extra.txt").write_text("orig\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            first = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertTrue(first["ok"], first)
            self.assertEqual(first["ticket"]["globs"], ["score.txt"])
            (work / "extra.txt").write_text("later\n")
            second = narrow_continuous_lane_ticket_globs(camp, ticket_id)
            self.assertTrue(second["ok"], second)
            self.assertEqual(second["ticket"]["globs"], ["extra.txt", "score.txt"])
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "extra.txt").read_text(), "later\n")

    def test_serve_picks_up_edit_after_single_no_arg_narrow(self) -> None:
        """A default narrow remains live until charge and serve sees later edits."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "extra.txt").write_text("orig\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            first = narrow_continuous_lane_ticket_globs(camp, tid)
            self.assertTrue(first["ok"], first)
            self.assertEqual(first["ticket"]["globs"], ["score.txt"])
            self.assertFalse(first["ticket"].get("caller_narrowed"))

            (work / "extra.txt").write_text("later\n")
            served = serve_continuous_lane_ticket(camp, tid)
            self.assertTrue(served["ok"], served)
            self.assertEqual(
                served["ticket"]["globs"],
                ["extra.txt", "score.txt"],
            )
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "score.txt").read_text(), "80\n")
            self.assertEqual((head / "extra.txt").read_text(), "later\n")

    def test_charge_retry_after_budget_save_failure_includes_later_edit(self) -> None:
        """A failed budget write must not freeze ownership against later edits."""
        import inferrsi.harness.continuous_lane.primitives as prim

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "extra.txt").write_text("orig\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")

            def fail_budget(campaign_dir: Path, budget: dict) -> None:
                raise RuntimeError("budget save failed")

            with patch.object(prim, "_save_budget", fail_budget):
                with self.assertRaises(RuntimeError):
                    mark_measure_budget_started(camp, ticket_id)
            budget = json.loads((camp / "budget.json").read_text())
            self.assertNotIn(ticket_id, budget.get("attempts", {}))
            (work / "extra.txt").write_text("after-fail\n")
            charged = mark_measure_budget_started(camp, ticket_id)
            self.assertTrue(charged["ok"], charged)
            self.assertEqual(charged["ticket"]["globs"], ["extra.txt", "score.txt"])
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "extra.txt").read_text(), "after-fail\n")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)

    def test_explicit_allowlist_survives_failed_budget_write(self) -> None:
        """A failed charge must not shrink an explicit allowlist for the retry."""
        import inferrsi.harness.continuous_lane.primitives as prim

        for charge_via_serve in (False, True):
            with (
                self.subTest(charge_via_serve=charge_via_serve),
                tempfile.TemporaryDirectory() as tmp,
            ):
                base = Path(tmp)
                seed = _seed(base / "seed", 100.0)
                camp = base / "camp"
                open_continuous_lane(
                    _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                    seed,
                    camp,
                )
                claimed = claim_continuous_lane_ticket(camp, "L_a")
                ticket_id = claimed["ticket"]["ticket_id"]
                work = Path(claimed["ticket"]["work_tree"])
                (work / "score.txt").write_text("80\n")
                (work / "lane_a" / "x.txt").write_text("changed\n")
                narrowed = narrow_continuous_lane_ticket_globs(
                    camp, ticket_id, globs=["score.txt", "lane_a/x.txt"]
                )
                self.assertTrue(narrowed["ok"], narrowed)
                self.assertEqual(
                    narrowed["ticket"]["allowed_globs"],
                    ["score.txt", "lane_a/x.txt"],
                )
                (work / "lane_a" / "x.txt").write_text("a\n")

                def fail_budget(campaign_dir: Path, budget: dict) -> None:
                    raise RuntimeError("budget save failed")

                with patch.object(prim, "_save_budget", fail_budget):
                    with self.assertRaises(RuntimeError):
                        if charge_via_serve:
                            serve_continuous_lane_ticket(camp, ticket_id)
                        else:
                            mark_measure_budget_started(camp, ticket_id)
                budget = json.loads((camp / "budget.json").read_text())
                self.assertNotIn(ticket_id, budget.get("attempts", {}))
                ticket = json.loads((camp / "tickets" / f"{ticket_id}.json").read_text())
                self.assertEqual(
                    ticket.get("allowed_globs"),
                    ["score.txt", "lane_a/x.txt"],
                )
                (work / "lane_a" / "x.txt").write_text("retried\n")
                if charge_via_serve:
                    charged = serve_continuous_lane_ticket(camp, ticket_id)
                else:
                    charged = mark_measure_budget_started(camp, ticket_id)
                    self.assertTrue(charged["ok"], charged)
                    charged = serve_continuous_lane_ticket(camp, ticket_id)
                self.assertTrue(charged["ok"], charged)
                self.assertEqual(
                    charged["ticket"]["globs"],
                    ["lane_a/x.txt", "score.txt"],
                )
                drained = drain_continuous_lane_merge(camp, max_batch_size=1)
                self.assertTrue(drained.get("promoted"), drained)
                head = Path(drained["head"]["tree"])
                self.assertEqual((head / "score.txt").read_text(), "80\n")
                self.assertEqual((head / "lane_a" / "x.txt").read_text(), "retried\n")
                budget = json.loads((camp / "budget.json").read_text())
                self.assertEqual(budget["attempt_count"], 1)

    def test_inflight_claim_does_not_fail_charged_ticket(self) -> None:
        """A half-copied claim baseline is not an edit against a charged ticket."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["*"]},
                        {"id": "L_b", "globs": ["*"]},
                    ]
                ),
                seed,
                camp,
            )
            claimed_a = claim_continuous_lane_ticket(camp, "L_a")
            ticket_a = claimed_a["ticket"]["ticket_id"]
            work_a = Path(claimed_a["ticket"]["work_tree"])
            (work_a / "score.txt").write_text("80\n")
            charged = mark_measure_budget_started(camp, ticket_a)
            self.assertTrue(charged["ok"], charged)

            saw_partial_base = threading.Event()
            release_claim = threading.Event()
            original_copytree = shutil.copytree
            claim_result: dict = {}

            def _partial_base_copytree(src, dst, *args, **kwargs):
                dst_path = Path(dst)
                if dst_path.name.endswith(".base"):
                    dst_path.mkdir(parents=True, exist_ok=True)
                    for item in Path(src).iterdir():
                        if item.name == "score.txt":
                            continue
                        target = dst_path / item.name
                        if item.is_dir():
                            original_copytree(item, target, ignore=kwargs.get("ignore"))
                        else:
                            shutil.copy2(item, target)
                    saw_partial_base.set()
                    release_claim.wait(timeout=5)
                    shutil.copy2(Path(src) / "score.txt", dst_path / "score.txt")
                    return str(dst_path)
                return original_copytree(src, dst, *args, **kwargs)

            def run_claim() -> None:
                claim_result.update(claim_continuous_lane_ticket(camp, "L_b"))

            shutil.copytree = _partial_base_copytree  # type: ignore[assignment]
            try:
                thread = threading.Thread(target=run_claim)
                thread.start()
                self.assertTrue(saw_partial_base.wait(timeout=5))
                tickets = [
                    json.loads(path.read_text())
                    for path in (camp / "tickets").glob("*.json")
                ]
                pending = [
                    ticket
                    for ticket in tickets
                    if ticket.get("lane_id") == "L_b"
                ]
                self.assertEqual(len(pending), 1, pending)
                self.assertIsNone(pending[0].get("base_digest"))
                resumed = mark_measure_budget_started(camp, ticket_a)
                self.assertTrue(resumed["ok"], resumed)
                served = serve_continuous_lane_ticket(camp, ticket_a)
                self.assertTrue(served["ok"], served)
                status = continuous_lane_ticket_status(camp, ticket_a)["ticket"]
                self.assertEqual(status["status"], "queued_merge")
                self.assertNotEqual(status["status"], "failed")
                release_claim.set()
                thread.join(timeout=10)
            finally:
                release_claim.set()
                shutil.copytree = original_copytree

            self.assertTrue(claim_result.get("ok"), claim_result)
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)
            self.assertEqual(list(budget.get("attempts", {})), [ticket_a])

    def test_unbound_claim_refuses_its_own_narrow_serve_and_charge(self) -> None:
        """The ticket being copied cannot narrow, serve, or charge yet."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            saw_partial_base = threading.Event()
            release_claim = threading.Event()
            original_copytree = shutil.copytree
            claim_result: dict = {}

            def _partial_base_copytree(src, dst, *args, **kwargs):
                dst_path = Path(dst)
                if dst_path.name.endswith(".base"):
                    dst_path.mkdir(parents=True, exist_ok=True)
                    for item in Path(src).iterdir():
                        if item.name == "score.txt":
                            continue
                        target = dst_path / item.name
                        if item.is_dir():
                            original_copytree(item, target, ignore=kwargs.get("ignore"))
                        else:
                            shutil.copy2(item, target)
                    saw_partial_base.set()
                    release_claim.wait(timeout=5)
                    shutil.copy2(Path(src) / "score.txt", dst_path / "score.txt")
                    return str(dst_path)
                return original_copytree(src, dst, *args, **kwargs)

            def run_claim() -> None:
                claim_result.update(claim_continuous_lane_ticket(camp, "L_a"))

            shutil.copytree = _partial_base_copytree  # type: ignore[assignment]
            try:
                thread = threading.Thread(target=run_claim)
                thread.start()
                self.assertTrue(saw_partial_base.wait(timeout=5))
                tickets = [
                    json.loads(path.read_text())
                    for path in (camp / "tickets").glob("*.json")
                ]
                self.assertEqual(len(tickets), 1, tickets)
                pending = tickets[0]
                ticket_id = pending["ticket_id"]
                self.assertIsNone(pending.get("base_digest"))
                original_globs = list(pending.get("globs") or [])
                for action in (
                    lambda: narrow_continuous_lane_ticket_globs(camp, ticket_id),
                    lambda: mark_measure_budget_started(camp, ticket_id),
                    lambda: serve_continuous_lane_ticket(camp, ticket_id),
                ):
                    refused = action()
                    self.assertFalse(refused["ok"], refused)
                    self.assertEqual(refused.get("reason"), "claim baseline not bound")
                    self.assertFalse(refused.get("attempt_charged"), refused)
                status = continuous_lane_ticket_status(camp, ticket_id)["ticket"]
                self.assertEqual(status["status"], "claimed")
                self.assertEqual(status.get("globs"), original_globs)
                self.assertFalse(status.get("globs_frozen"))
                budget = json.loads((camp / "budget.json").read_text())
                self.assertEqual(budget["attempt_count"], 0)
                release_claim.set()
                thread.join(timeout=10)
            finally:
                release_claim.set()
                shutil.copytree = original_copytree

            self.assertTrue(claim_result.get("ok"), claim_result)
            finished = claim_result["ticket"]
            self.assertTrue(finished.get("base_digest"))
            charged = mark_measure_budget_started(camp, finished["ticket_id"])
            self.assertFalse(charged["ok"], charged)
            self.assertEqual(charged.get("reason"), "no_edit")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 0)

    def test_recovered_charged_unbound_claim_reports_spent_attempt(self) -> None:
        """A durable attempt stays charged when an unbound claim is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            ticket_path = camp / "tickets" / f"{ticket_id}.json"
            ticket = json.loads(ticket_path.read_text())
            ticket["base_digest"] = None
            ticket["status"] = "measuring"
            ticket["measure_budget_started"] = True
            write_json(ticket_path, ticket)
            budget_path = camp / "budget.json"
            budget = json.loads(budget_path.read_text())
            budget["attempts"][ticket_id] = {"charged_at": time.time()}
            budget["attempt_count"] = 1
            write_json(budget_path, budget)

            for action in (
                lambda: mark_measure_budget_started(camp, ticket_id),
                lambda: serve_continuous_lane_ticket(camp, ticket_id),
            ):
                refused = action()
                self.assertFalse(refused["ok"], refused)
                self.assertEqual(refused.get("reason"), "claim baseline not bound")
                self.assertTrue(refused.get("attempt_charged"), refused)
            budget = json.loads(budget_path.read_text())
            self.assertEqual(budget["attempt_count"], 1)
            self.assertEqual(list(budget.get("attempts", {})), [ticket_id])
            status = continuous_lane_ticket_status(camp, ticket_id)["ticket"]
            self.assertEqual(status["status"], "measuring")
            self.assertIsNone(status.get("base_digest"))

    def test_abandoned_charged_unbound_claim_is_settled_by_recovery(self) -> None:
        """A charged claim with no lease and no baseline must not keep the lane busy."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["score.txt"]},
                        {"id": "L_b", "globs": ["lane_a/x.txt"]},
                    ]
                ),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            ticket_path = camp / "tickets" / f"{ticket_id}.json"
            ticket = json.loads(ticket_path.read_text())
            ticket["base_digest"] = None
            ticket["status"] = "measuring"
            ticket["measure_budget_started"] = True
            ticket["globs"] = ["score.txt"]
            ticket["globs_narrowed"] = True
            ticket["globs_frozen"] = True
            write_json(ticket_path, ticket)
            budget_path = camp / "budget.json"
            budget = json.loads(budget_path.read_text())
            budget["attempts"][ticket_id] = {"charged_at": time.time()}
            budget["attempt_count"] = 1
            write_json(budget_path, budget)

            first = recover_continuous_lane_head(camp)
            self.assertTrue(first["ok"], first)
            second = recover_continuous_lane_head(camp)
            self.assertTrue(second["ok"], second)
            settled = continuous_lane_ticket_status(camp, ticket_id)["ticket"]
            self.assertEqual(settled["status"], "failed")
            self.assertEqual(settled.get("error"), "charged claim baseline was never bound")
            budget = json.loads(budget_path.read_text())
            self.assertEqual(budget["attempt_count"], 1)
            self.assertEqual(list(budget.get("attempts", {})), [ticket_id])

            next_a = claim_continuous_lane_ticket(camp, "L_a")
            self.assertTrue(next_a["ok"], next_a)
            claimed_b = claim_continuous_lane_ticket(camp, "L_b")
            self.assertTrue(claimed_b["ok"], claimed_b)
            work_b = Path(claimed_b["ticket"]["work_tree"])
            (work_b / "lane_a" / "x.txt").write_text("changed\n")
            charged_b = mark_measure_budget_started(camp, claimed_b["ticket"]["ticket_id"])
            self.assertTrue(charged_b["ok"], charged_b)
            budget = json.loads(budget_path.read_text())
            self.assertEqual(budget["attempt_count"], 2)

    def test_stray_ticket_copy_does_not_delete_live_bound_trees(self) -> None:
        """A mismatched ticket file must not remove another ticket's trees."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            saw_partial_base = threading.Event()
            release_claim = threading.Event()
            original_copytree = shutil.copytree
            claim_result: dict = {}
            unbound_copy = b""

            def _partial_base_copytree(src, dst, *args, **kwargs):
                nonlocal unbound_copy
                dst_path = Path(dst)
                if dst_path.name.endswith(".base"):
                    tickets = list((camp / "tickets").glob("*.json"))
                    self.assertEqual(len(tickets), 1, tickets)
                    unbound_copy = tickets[0].read_bytes()
                    saw_partial_base.set()
                    release_claim.wait(timeout=5)
                return original_copytree(src, dst, *args, **kwargs)

            def run_claim() -> None:
                claim_result.update(claim_continuous_lane_ticket(camp, "L_a"))

            shutil.copytree = _partial_base_copytree  # type: ignore[assignment]
            try:
                thread = threading.Thread(target=run_claim)
                thread.start()
                self.assertTrue(saw_partial_base.wait(timeout=5))
                release_claim.set()
                thread.join(timeout=10)
            finally:
                release_claim.set()
                shutil.copytree = original_copytree

            self.assertTrue(claim_result.get("ok"), claim_result)
            ticket_id = claim_result["ticket"]["ticket_id"]
            ticket_path = camp / "tickets" / f"{ticket_id}.json"
            work = Path(claim_result["ticket"]["work_tree"])
            base_tree = Path(claim_result["ticket"]["base_tree"])
            (work / "score.txt").write_text("80\n")
            charged = mark_measure_budget_started(camp, ticket_id)
            self.assertTrue(charged["ok"], charged)
            stray = camp / "tickets" / "stale-copy.json"
            stray.write_bytes(unbound_copy)

            first = recover_continuous_lane_head(camp)
            self.assertTrue(first["ok"], first)
            second = recover_continuous_lane_head(camp)
            self.assertTrue(second["ok"], second)

            live = json.loads(ticket_path.read_text())
            self.assertEqual(live["status"], "measuring")
            self.assertTrue(live.get("base_digest"))
            self.assertEqual((work / "score.txt").read_text(), "80\n")
            self.assertTrue(work.is_dir())
            self.assertTrue(base_tree.is_dir())
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)
            self.assertEqual(list(budget.get("attempts", {})), [ticket_id])
            stray_ticket = json.loads(stray.read_text())
            self.assertEqual(stray_ticket.get("result"), "reclaim_ticket_file_mismatch")

    def test_legacy_narrowed_paths_stay_literal_before_charge(self) -> None:
        """A pre-allowlist narrowed snapshot must not be re-read as fnmatch."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "score[1].txt").write_text("keep\n")
            (seed / "score1.txt").write_text("keep\n")
            camp = base / "camp"
            open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            ticket_id = claimed["ticket"]["ticket_id"]
            ticket_path = camp / "tickets" / f"{ticket_id}.json"
            ticket = json.loads(ticket_path.read_text())
            ticket["globs"] = ["score.txt", "score[1].txt"]
            ticket["globs_narrowed"] = True
            ticket.pop("allowed_globs", None)
            ticket.pop("caller_narrowed", None)
            write_json(ticket_path, ticket)
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            (work / "score[1].txt").write_text("edited\n")
            (work / "score1.txt").write_text("out-of-scope\n")
            served = serve_continuous_lane_ticket(camp, ticket_id)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["status"], "queued_merge")
            self.assertEqual(served["ticket"]["globs"], ["score.txt", "score[1].txt"])
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("promoted"), drained)
            head = Path(drained["head"]["tree"])
            self.assertEqual((head / "score.txt").read_text(), "80\n")
            self.assertEqual((head / "score[1].txt").read_text(), "edited\n")
            self.assertEqual((head / "score1.txt").read_text(), "keep\n")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)

    def test_open_allows_disjoint_globs(self) -> None:
        """Directory-scoped globs sharing no path remain openable."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            opened = open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["lane_a/*"]},
                        {"id": "L_b", "globs": ["lane_b/*"]},
                    ]
                ),
                seed,
                camp,
            )
            self.assertTrue(opened["ok"], opened)

    def test_m0_drain_consumes_one_queued_ticket(self) -> None:
        """Two PASS tickets: one drain takes one; the other stays queued_merge."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            (Path(a["ticket"]["work_tree"]) / "score.txt").write_text("60\n")
            (Path(b["ticket"]["work_tree"]) / "score.txt").write_text("70\n")
            (Path(b["ticket"]["work_tree"]) / "lane_b" / "y.txt").write_text("b2\n")
            serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
            serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            self.assertEqual(
                continuous_lane_ticket_status(camp, a["ticket"]["ticket_id"])["ticket"][
                    "status"
                ],
                "queued_merge",
            )
            self.assertEqual(
                continuous_lane_ticket_status(camp, b["ticket"]["ticket_id"])["ticket"][
                    "status"
                ],
                "queued_merge",
            )
            first = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(first["drained"], first)
            self.assertEqual(len(_member_ids(first["receipt"])), 1, first["receipt"])
            self.assertEqual(_member_ids(first["receipt"]), [a["ticket"]["ticket_id"]])
            self.assertEqual(
                continuous_lane_ticket_status(camp, b["ticket"]["ticket_id"])["ticket"][
                    "status"
                ],
                "queued_merge",
            )
            queue = json.loads((camp / "merge-queue.json").read_text())
            self.assertEqual(queue.get("tickets"), [b["ticket"]["ticket_id"]])

    def test_stale_ticket_remeasure_on_drain(self) -> None:
        """B's PASS was vs old HEAD; drain after A promotes must stack_measure."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(max_batch_size=1), seed, camp)
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            (Path(a["ticket"]["work_tree"]) / "score.txt").write_text("60\n")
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
            self.assertEqual(_member_ids(first["receipt"]), [a["ticket"]["ticket_id"]])
            second = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(second["drained"], second)
            self.assertEqual(second["receipt"]["close_metric_source"], "stack_measure")
            self.assertEqual(second["receipt"]["target_head_digest"], first["head"]["digest"])
            self.assertFalse(second["promoted"])
            self.assertEqual(second["receipt"]["verdict"], "retain")
            self.assertEqual(second["receipt"]["merge_seq"], 2)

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
            Path(claimed2["ticket"]["work_tree"], "score.txt").write_text("90\n")
            started = mark_measure_budget_started(camp, tid2)
            self.assertTrue(started["charged"])
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)
            Path(claimed2["ticket"]["work_tree"], "score.txt").unlink()
            served = serve_continuous_lane_ticket(camp, tid2)
            self.assertEqual(served["ticket"]["status"], "failed")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)

    def test_zero_baseline_does_not_false_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 0.0)
            camp = base / "camp"
            open_continuous_lane(_spec(metric={
                "name": "score",
                "better": "lower",
                "file": "score.txt",
                "min_improvement_pct": 0.0,
            }), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            work = Path(claimed["ticket"]["work_tree"])
            work.joinpath("score.txt").write_text("10\n")
            served = serve_continuous_lane_ticket(camp, claimed["ticket"]["ticket_id"])
            self.assertTrue(served["ok"], served)
            self.assertFalse(served["enqueued"])
            self.assertEqual(served["ticket"]["status"], "retain")
            self.assertNotEqual(served["ticket"]["delta_pct"], float("-inf"))

    def test_apply_failed_on_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            work = Path(claimed["ticket"]["work_tree"])
            work.joinpath("score.txt").write_text("80\n")
            serve_continuous_lane_ticket(camp, claimed["ticket"]["ticket_id"])
            # Mutate live HEAD away from claim base so apply conflicts with work.
            head = json.loads((camp / "head.json").read_text())
            Path(head["tree"], "score.txt").write_text("70\n")
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained["drained"])
            self.assertFalse(drained["promoted"])
            self.assertEqual(drained["receipt"]["verdict"], "discard_members")
            self.assertEqual(
                continuous_lane_ticket_status(camp, claimed["ticket"]["ticket_id"])["ticket"][
                    "status"
                ],
                "apply_failed",
            )

    def test_post_receipt_recovery_projects_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("75\n")
            serve_continuous_lane_ticket(camp, claimed["ticket"]["ticket_id"])
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained["promoted"])
            promoted = drained["head"]
            receipt = drained["receipt"]
            # Simulate crash after receipt: rewind head.json to seed projection.
            seed_head = {
                "digest": json.loads((camp / "campaign-plan.json").read_text())["seed_digest"],
                "tree": str((camp / "heads" / "head_0000").resolve()),
                "gen": 0,
                "metric": 100.0,
                "note": "seed",
            }
            write_json(camp / "head.json", seed_head)
            ticket_path = camp / "tickets" / f"{claimed['ticket']['ticket_id']}.json"
            ticket = json.loads(ticket_path.read_text())
            ticket["status"] = "queued_merge"
            write_json(ticket_path, ticket)
            write_json(camp / "merge-queue.json", {"tickets": [claimed["ticket"]["ticket_id"]]})

            first = recover_continuous_lane_head(camp)
            second = recover_continuous_lane_head(camp)
            self.assertTrue(first["ok"] and second["ok"])
            self.assertEqual(first["head"]["digest"], promoted["digest"])
            self.assertEqual(second["head"]["digest"], promoted["digest"])
            self.assertEqual(first["head"]["merge_seq"], receipt["merge_seq"])
            st = continuous_lane_ticket_status(camp, claimed["ticket"]["ticket_id"])
            self.assertEqual(st["ticket"]["status"], "merged")
            # No second promote receipt / no re-measure side effect.
            merges = list((camp / "merges").glob("m*.json"))
            self.assertEqual(len(merges), 1)

    def test_recover_reconciles_merge_count_on_already_head(self) -> None:
        """HEAD advanced but merge_count stuck → recover charges once, twice ok."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("70\n")
            serve_continuous_lane_ticket(camp, tid)
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained["promoted"], drained)
            # Crash after receipt+HEAD, before budget.merge_count write.
            budget = json.loads((camp / "budget.json").read_text())
            budget["merge_count"] = 0
            write_json(camp / "budget.json", budget)
            first = recover_continuous_lane_head(camp)
            second = recover_continuous_lane_head(camp)
            self.assertTrue(first["ok"] and second["ok"])
            self.assertEqual(first["head"]["digest"], drained["head"]["digest"])
            budget_after = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget_after["merge_count"], 1)
            self.assertEqual(
                json.loads((camp / "budget.json").read_text())["merge_count"],
                1,
            )

    def test_missing_promote_snapshot_blocks_claim_replay_drain(self) -> None:
        """Durable promote receipt with unreadable snapshot → no new claim/success."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("70\n")
            serve_continuous_lane_ticket(camp, tid)
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained["promoted"], drained)
            receipt_path = camp / "merges" / f"m{drained['receipt']['merge_seq']:04d}.json"
            receipt = json.loads(receipt_path.read_text())
            snap = Path(receipt["snapshot"])
            self.assertTrue(snap.is_dir(), snap)
            shutil.rmtree(snap)
            tickets_before = sorted(p.name for p in (camp / "tickets").glob("*.json"))
            budget_before = json.loads((camp / "budget.json").read_text())

            recovered = recover_continuous_lane_head(camp)
            self.assertFalse(recovered.get("ok"), recovered)
            self.assertEqual(recovered.get("reason"), "snapshot missing")

            claimed_b = claim_continuous_lane_ticket(camp, "L_b")
            self.assertFalse(claimed_b.get("ok"), claimed_b)
            self.assertEqual(claimed_b.get("reason"), "snapshot missing")
            tickets_after = sorted(p.name for p in (camp / "tickets").glob("*.json"))
            self.assertEqual(tickets_after, tickets_before)
            budget_after = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget_after.get("attempt_count"), budget_before.get("attempt_count"))
            self.assertEqual(budget_after.get("attempts"), budget_before.get("attempts"))

            replayed = replay_continuous_lane_merge_evidence(camp)
            self.assertFalse(replayed.get("ok"), replayed)
            self.assertEqual(replayed.get("reason"), "snapshot missing")

            refused_drain = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertFalse(refused_drain.get("ok"), refused_drain)
            self.assertEqual(refused_drain.get("reason"), "snapshot missing")

    def test_cancel_sees_durable_attempt_without_ticket_flag(self) -> None:
        """Budget attempt written, ticket flag missing → cancel reports charged."""
        import inferrsi.harness.continuous_lane.primitives as prim

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("80\n")
            real_save = prim._save_budget

            def crash_after_budget(campaign_dir: Path, budget: dict) -> None:
                real_save(campaign_dir, budget)
                raise RuntimeError("crash after durable budget write")

            with patch.object(prim, "_save_budget", crash_after_budget):
                with self.assertRaises(RuntimeError):
                    mark_measure_budget_started(camp, tid)
            ticket = json.loads((camp / "tickets" / f"{tid}.json").read_text())
            self.assertFalse(ticket.get("measure_budget_started"))
            cancelled = cancel_continuous_lane_ticket(camp, tid)
            self.assertFalse(cancelled["ok"], cancelled)
            self.assertEqual(cancelled.get("reason"), "already charged")
            self.assertTrue(cancelled.get("attempt_charged"))
            self.assertNotEqual(cancelled.get("attempt_charged"), False)
            budget_after = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget_after["attempt_count"], 1)
            self.assertIn(tid, budget_after["attempts"])

    def test_charge_resume_rejects_live_overlap(self) -> None:
        """A frozen charged path cannot resume while another ticket edits it."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    lanes=[
                        {"id": "L_a", "globs": ["*"]},
                        {"id": "L_b", "globs": ["*"]},
                    ]
                ),
                seed,
                camp,
            )
            a = claim_continuous_lane_ticket(camp, "L_a")
            tid = a["ticket"]["ticket_id"]
            Path(a["ticket"]["work_tree"], "score.txt").write_text("80\n")
            charged = mark_measure_budget_started(camp, tid)
            self.assertTrue(charged.get("ok"), charged)
            self.assertTrue(charged.get("charged"), charged)
            # Simulate the crash after budget.json was durable but before the
            # ticket's measure_budget_started flag was written.
            ticket_path = camp / "tickets" / f"{tid}.json"
            ticket = json.loads(ticket_path.read_text())
            ticket["measure_budget_started"] = False
            ticket["status"] = "claimed"
            write_json(ticket_path, ticket)
            b = claim_continuous_lane_ticket(camp, "L_b")
            Path(b["ticket"]["work_tree"], "score.txt").write_text("70\n")
            resumed = mark_measure_budget_started(camp, tid)
            self.assertFalse(resumed["ok"], resumed)
            self.assertIn("overlaps live ticket paths", resumed.get("reason", ""))
            self.assertTrue(resumed.get("attempt_charged"), resumed)
            self.assertEqual(resumed["ticket"]["status"], "claimed")
            budget_after = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget_after["attempt_count"], 1)
            cancelled_b = cancel_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            self.assertTrue(cancelled_b["ok"], cancelled_b)
            retried = mark_measure_budget_started(camp, tid)
            self.assertTrue(retried["ok"], retried)
            self.assertEqual(retried["ticket"]["status"], "measuring")
            self.assertEqual(retried["ticket"]["globs"], ["score.txt"])

    def test_legacy_charged_literal_ticket_without_freeze_fails_closed(self) -> None:
        """A stale legacy literal glob is not proof of durable charge ownership."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("80\n")

            ticket_path = camp / "tickets" / f"{tid}.json"
            ticket = json.loads(ticket_path.read_text())
            ticket["globs"] = ["score.txt"]
            ticket["globs_narrowed"] = True
            ticket.pop("globs_frozen", None)
            write_json(ticket_path, ticket)
            budget = json.loads((camp / "budget.json").read_text())
            budget["attempts"][tid] = True
            budget["attempt_count"] = len(budget["attempts"])
            write_json(camp / "budget.json", budget)

            resumed = mark_measure_budget_started(camp, tid)
            self.assertFalse(resumed["ok"], resumed)
            self.assertIn("no frozen literal ownership", resumed.get("reason", ""))
            self.assertTrue(resumed.get("attempt_charged"), resumed)
            saved = json.loads(ticket_path.read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertTrue(saved["measure_budget_started"])

    def test_cancel_settles_measuring_ticket_without_durable_charge(self) -> None:
        """An inconsistent measuring ticket fails terminally instead of blocking its lane."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            ticket_path = camp / "tickets" / f"{tid}.json"
            ticket = json.loads(ticket_path.read_text())
            ticket["status"] = "measuring"
            ticket["measure_budget_started"] = False
            write_json(ticket_path, ticket)

            cancelled = cancel_continuous_lane_ticket(camp, tid)
            self.assertFalse(cancelled["ok"], cancelled)
            self.assertFalse(cancelled.get("attempt_charged"), cancelled)
            self.assertEqual(cancelled["ticket"]["status"], "failed")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 0)
            self.assertNotIn(tid, budget["attempts"])
            again = claim_continuous_lane_ticket(camp, "L_a")
            self.assertTrue(again["ok"], again)

    def test_cancel_wins_over_serve_before_charge(self) -> None:
        """Cancel after serve's unlocked read → no resurrect, attempt_count 0."""
        import inferrsi.harness.continuous_lane.primitives as prim

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            saw_claimed = threading.Event()
            release_serve = threading.Event()
            original_read = prim._read_json
            reads = {"n": 0}

            def _gated_read(path: Path) -> dict:
                data = original_read(path)
                if path.name == f"{tid}.json" and data.get("status") == "claimed":
                    reads["n"] += 1
                    if reads["n"] == 1:
                        saw_claimed.set()
                        release_serve.wait(timeout=5)
                return data

            results: dict[str, dict] = {}
            prim._read_json = _gated_read  # type: ignore[assignment]
            try:

                def run_serve() -> None:
                    results["serve"] = serve_continuous_lane_ticket(camp, tid)

                def run_cancel() -> None:
                    self.assertTrue(saw_claimed.wait(timeout=5))
                    results["cancel"] = cancel_continuous_lane_ticket(camp, tid)
                    release_serve.set()

                threads = [
                    threading.Thread(target=run_serve),
                    threading.Thread(target=run_cancel),
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=10)
            finally:
                prim._read_json = original_read

            self.assertTrue(results["cancel"]["ok"], results)
            self.assertFalse(results["cancel"].get("attempt_charged"))
            self.assertFalse(results["serve"]["ok"], results)
            serve_reason = results["serve"].get("reason", "")
            self.assertTrue(
                "not chargeable" in serve_reason or "not servable" in serve_reason,
                results,
            )
            st = continuous_lane_ticket_status(camp, tid)["ticket"]
            self.assertEqual(st["status"], "discarded")
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 0)
            self.assertNotIn(tid, budget.get("attempts", {}))

    def test_cancel_after_charge_refuses(self) -> None:
        """Charge then cancel → cancel refuses; reverse of cancel-first race."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("90\n")
            started = mark_measure_budget_started(camp, tid)
            self.assertTrue(started["ok"] and started["charged"], started)
            cancelled = cancel_continuous_lane_ticket(camp, tid)
            self.assertFalse(cancelled["ok"], cancelled)
            self.assertEqual(cancelled.get("reason"), "already charged")
            self.assertTrue(cancelled.get("attempt_charged"))
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["attempt_count"], 1)

    def test_concurrent_drain_promotes_once(self) -> None:
        """Two drains on one queued ticket → exactly one promote receipt."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("80\n")
            serve_continuous_lane_ticket(camp, claimed["ticket"]["ticket_id"])
            results: list[dict] = []

            def run_drain() -> None:
                results.append(drain_continuous_lane_merge(camp, max_batch_size=1))

            threads = [threading.Thread(target=run_drain) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)
            promoted = [r for r in results if r.get("promoted")]
            self.assertEqual(len(promoted), 1, results)
            receipts = list((camp / "merges").glob("m*.json"))
            promote_receipts = [
                json.loads(path.read_text())
                for path in receipts
                if json.loads(path.read_text()).get("verdict") == "promote"
            ]
            self.assertEqual(len(promote_receipts), 1)
            snap = Path(promote_receipts[0]["snapshot"])
            self.assertTrue(snap.is_dir())
            self.assertEqual(_tree_digest_safe(snap), promote_receipts[0]["new_head_digest"])
            budget = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget["merge_count"], 1)

    def test_serve_does_not_resurrect_settled_ticket(self) -> None:
        """Slow serve must not re-enqueue a ticket a faster serve already settled."""
        import inferrsi.harness.continuous_lane.primitives as prim

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("80\n")
            # Charge once up front so both serves resume a measuring ticket.
            mark_measure_budget_started(camp, tid)

            original = prim.read_tree_metric
            first_serve_blocked = threading.Event()
            release_first_serve = threading.Event()
            counter_lock = threading.Lock()
            state = {"work_measures": 0}

            def _gated_metric(tree: Path, metric_file: str) -> float:
                if Path(tree).name == tid:
                    with counter_lock:
                        state["work_measures"] += 1
                        first = state["work_measures"] == 1
                    if first:
                        first_serve_blocked.set()
                        release_first_serve.wait(timeout=5)
                return original(tree, metric_file)

            prim.read_tree_metric = _gated_metric  # type: ignore[assignment]
            results: list[dict] = []
            try:

                def run_serve() -> None:
                    results.append(serve_continuous_lane_ticket(camp, tid))

                threads = [threading.Thread(target=run_serve) for _ in range(2)]
                for thread in threads:
                    thread.start()
                self.assertTrue(first_serve_blocked.wait(timeout=5))
                # The unblocked serve enqueues; wait for that durable status.
                for _ in range(250):
                    if (
                        continuous_lane_ticket_status(camp, tid)["ticket"].get("status")
                        == "queued_merge"
                    ):
                        break
                    time.sleep(0.02)
                else:
                    raise AssertionError("fast serve did not enqueue the ticket")
                drained = drain_continuous_lane_merge(camp, max_batch_size=1)
                self.assertTrue(drained["promoted"], drained)
                release_first_serve.set()
                for thread in threads:
                    thread.join(timeout=10)
            finally:
                prim.read_tree_metric = original

            ok_results = [r for r in results if r.get("ok")]
            refused = [r for r in results if not r.get("ok")]
            self.assertEqual(len(ok_results), 1, results)
            self.assertTrue(ok_results[0].get("enqueued"), results)
            self.assertEqual(len(refused), 1, results)
            self.assertIn("no longer servable", refused[0].get("reason", ""))
            self.assertTrue(refused[0].get("attempt_charged"), refused[0])
            st = continuous_lane_ticket_status(camp, tid)["ticket"]
            self.assertEqual(st["status"], "merged")
            queue = json.loads((camp / "merge-queue.json").read_text())["tickets"]
            self.assertNotIn(tid, queue)
            receipts = list((camp / "merges").glob("m*.json"))
            self.assertEqual(len(receipts), 1)

    def test_pre_receipt_keeps_ticket_queued(self) -> None:
        """No durable promote receipt ⇒ HEAD unchanged; ticket stays retryable."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("70\n")
            serve_continuous_lane_ticket(camp, claimed["ticket"]["ticket_id"])
            head_before = json.loads((camp / "head.json").read_text())
            budget_before = json.loads((camp / "budget.json").read_text())
            # Orphan stack without receipt (crash before receipt).
            orphan = camp / "work" / "stack_orphan"
            shutil.copytree(camp / "heads" / "head_0000", orphan)
            (orphan / "score.txt").write_text("70\n")
            recovered = recover_continuous_lane_head(camp)
            self.assertFalse(recovered.get("recovered"))
            head_after = json.loads((camp / "head.json").read_text())
            self.assertEqual(head_after["digest"], head_before["digest"])
            self.assertEqual(
                continuous_lane_ticket_status(camp, claimed["ticket"]["ticket_id"])["ticket"][
                    "status"
                ],
                "queued_merge",
            )
            budget_after = json.loads((camp / "budget.json").read_text())
            self.assertEqual(budget_after["attempt_count"], budget_before["attempt_count"])
            # Explicit retry still drains once.
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained["promoted"])

    def test_crash_after_drain_claim_requeues(self) -> None:
        """Kill after merging claim (no live lease) → recover requeues → promote."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("70\n")
            serve_continuous_lane_ticket(camp, tid)
            # Durable state a drain leaves after claim, before measure/receipt.
            ticket = json.loads((camp / "tickets" / f"{tid}.json").read_text())
            ticket["status"] = "merging"
            ticket["batch_id"] = 1
            write_json(camp / "tickets" / f"{tid}.json", ticket)
            write_json(camp / "merge-queue.json", {"tickets": []})
            budget = json.loads((camp / "budget.json").read_text())
            budget["next_merge_seq"] = 2
            write_json(camp / "budget.json", budget)
            # No lease file ⇒ recover must reclaim.
            empty = drain_continuous_lane_merge(camp, max_batch_size=1)
            # First call recover+rebuild then drains the requeued ticket.
            self.assertTrue(empty.get("promoted") or empty.get("drained"), empty)
            if not empty.get("promoted"):
                again = drain_continuous_lane_merge(camp, max_batch_size=1)
                self.assertTrue(again["promoted"], again)
            st = continuous_lane_ticket_status(camp, tid)
            self.assertEqual(st["ticket"]["status"], "merged")

    def test_crash_after_non_promote_receipt_settles(self) -> None:
        """Retain/discard receipt on disk + merging ticket → settle; lane reclaimable."""
        cases = (
            ("retain", "discarded", {"reason": "stack_not_better", "close_metric": 99.0}),
            (
                "discard_members",
                "apply_failed",
                {"reason": "apply_failed:lane_a/x.txt", "conflicts": ["lane_a/x.txt"]},
            ),
        )
        for verdict, expect_status, extra in cases:
            with self.subTest(verdict=verdict), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                seed = _seed(base / "seed", 100.0)
                camp = base / "camp"
                open_continuous_lane(_spec(), seed, camp)
                claimed = claim_continuous_lane_ticket(camp, "L_a")
                tid = claimed["ticket"]["ticket_id"]
                Path(claimed["ticket"]["work_tree"], "score.txt").write_text("70\n")
                serve_continuous_lane_ticket(camp, tid)
                head = json.loads((camp / "head.json").read_text())
                # Crash after receipt write, before ticket terminal flip.
                ticket = json.loads((camp / "tickets" / f"{tid}.json").read_text())
                ticket["status"] = "merging"
                ticket["batch_id"] = 1
                write_json(camp / "tickets" / f"{tid}.json", ticket)
                write_json(camp / "merge-queue.json", {"tickets": []})
                budget = json.loads((camp / "budget.json").read_text())
                budget["next_merge_seq"] = 2
                write_json(camp / "budget.json", budget)
                receipt = {
                    "merge_seq": 1,
                    "target_head_digest": head["digest"],
                    "members": [{"ticket_id": tid, "lane_id": "L_a"}],
                    "pre_metrics": {},
                    "gate_digest": head.get("gate_digest"),
                    "verdict": verdict,
                    "close_metric_source": "stack_measure" if verdict == "retain" else None,
                    "new_head_digest": None,
                    "stack_digest": None,
                    "snapshot": None,
                    "conflicts": [],
                    "stale_remeasure": False,
                    **extra,
                }
                write_json(camp / "merges" / "m0001.json", receipt)

                first = recover_continuous_lane_head(camp)
                self.assertTrue(first["ok"], first)
                st1 = continuous_lane_ticket_status(camp, tid)["ticket"]["status"]
                self.assertEqual(st1, expect_status)
                # Lane must no longer be busy so a fresh claim can proceed.
                again = claim_continuous_lane_ticket(camp, "L_a")
                self.assertTrue(again["ok"], again)
                # Second recover is idempotent; original ticket stays terminal.
                second = recover_continuous_lane_head(camp)
                self.assertTrue(second["ok"], second)
                st2 = continuous_lane_ticket_status(camp, tid)["ticket"]["status"]
                self.assertEqual(st2, expect_status)
                queue = json.loads((camp / "merge-queue.json").read_text())["tickets"]
                self.assertNotIn(tid, queue)

    def test_queue_rebuild_after_partial_requeue(self) -> None:
        """Crash between ticket→queued_merge and queue write; recover enqueues once."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("70\n")
            serve_continuous_lane_ticket(camp, tid)
            # Simulate mid-recovery: ticket already queued_merge, queue empty.
            write_json(camp / "merge-queue.json", {"tickets": []})
            ticket = json.loads((camp / "tickets" / f"{tid}.json").read_text())
            self.assertEqual(ticket["status"], "queued_merge")
            first = _rebuild_merge_queue(camp)
            second = _rebuild_merge_queue(camp)
            self.assertEqual(first, [tid])
            self.assertEqual(second, [tid])
            recover_continuous_lane_head(camp)
            queue = json.loads((camp / "merge-queue.json").read_text())["tickets"]
            self.assertEqual(queue, [tid])

    def test_stale_head_reapplies_before_receipt(self) -> None:
        """Concurrent drains: loser re-applies on winner's HEAD; A's edits kept."""
        import inferrsi.harness.continuous_lane.primitives as prim

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(max_batch_size=1), seed, camp)
            a = claim_continuous_lane_ticket(camp, "L_a")
            b = claim_continuous_lane_ticket(camp, "L_b")
            Path(a["ticket"]["work_tree"], "score.txt").write_text("60\n")
            Path(a["ticket"]["work_tree"], "lane_a", "x.txt").write_text("a-promoted\n")
            Path(b["ticket"]["work_tree"], "score.txt").write_text("90\n")
            Path(b["ticket"]["work_tree"], "lane_b", "y.txt").write_text("b-edit\n")
            serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
            serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
            original = prim.read_tree_metric
            # Deterministic overlap: both claim/measure on the same HEAD, then
            # L_b's first measure blocks until L_a has promoted so L_b's settle
            # observes a moved HEAD and takes the stale_remeasure path.
            both_measuring = threading.Barrier(2, timeout=10)
            first_measure_threads: set[int] = set()
            first_lock = threading.Lock()

            def _gated_metric(tree: Path, metric_file: str) -> float:
                tid = threading.get_ident()
                with first_lock:
                    first = tid not in first_measure_threads
                    if first:
                        first_measure_threads.add(tid)
                if first:
                    both_measuring.wait()
                    y = tree / "lane_b" / "y.txt"
                    if y.is_file() and "b-edit" in y.read_text():
                        for _ in range(250):
                            if json.loads((camp / "head.json").read_text()).get("gen", 0) >= 1:
                                break
                            time.sleep(0.02)
                        else:
                            raise AssertionError("L_a did not promote before L_b returned")
                return original(tree, metric_file)

            prim.read_tree_metric = _gated_metric  # type: ignore[assignment]
            results: list[dict] = []
            try:

                def run_drain() -> None:
                    results.append(drain_continuous_lane_merge(camp, max_batch_size=1))

                threads = [threading.Thread(target=run_drain) for _ in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=15)
            finally:
                prim.read_tree_metric = original
            promoted = [r for r in results if r.get("promoted")]
            self.assertEqual(len(promoted), 1, results)
            self.assertTrue(
                any(r.get("receipt", {}).get("stale_remeasure") for r in results),
                results,
            )
            head_tree = Path(json.loads((camp / "head.json").read_text())["tree"])
            self.assertEqual(head_tree.joinpath("lane_a", "x.txt").read_text(), "a-promoted\n")
            self.assertEqual(head_tree.joinpath("score.txt").read_text().strip(), "60")

    def test_conflict_stale_head_reapplies_not_discards(self) -> None:
        """Apply-conflict vs a stale HEAD re-applies on refreshed HEAD, not discard."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            work.joinpath("score.txt").write_text("50\n")
            work.joinpath("lane_a", "x.txt").write_text("b\n")
            serve_continuous_lane_ticket(camp, tid)
            self.assertEqual(
                continuous_lane_ticket_status(camp, tid)["ticket"]["status"],
                "queued_merge",
            )

            heads = camp / "heads"
            # Stale HEAD conflicts with the ticket's x.txt and score edits.
            stale = heads / "head_0001"
            shutil.copytree(heads / "head_0000", stale)
            (stale / "lane_a" / "x.txt").write_text("X\n")
            (stale / "score.txt").write_text("60\n")
            stale_digest = _tree_digest_safe(stale)
            # Fresh HEAD matches the ticket's x.txt and reverts score to base.
            fresh = heads / "head_0002"
            shutil.copytree(heads / "head_0000", fresh)
            (fresh / "lane_a" / "x.txt").write_text("b\n")
            fresh_digest = _tree_digest_safe(fresh)
            gate_digest = json.loads((camp / "campaign-plan.json").read_text())[
                "campaign_digest"
            ]
            write_json(
                camp / "head.json",
                {
                    "digest": stale_digest,
                    "tree": str(stale.resolve()),
                    "gen": 1,
                    "metric": 60.0,
                    "note": "stale",
                    "gate_digest": gate_digest,
                },
            )

            original_copytree = shutil.copytree
            first_stack_copy = threading.Event()
            release_apply = threading.Event()
            result: dict = {}

            def _gated_copytree(src, dst, *args, **kwargs):
                if Path(dst).name.startswith("stack_m") and not first_stack_copy.is_set():
                    first_stack_copy.set()
                    release_apply.wait(timeout=5)
                return original_copytree(src, dst, *args, **kwargs)

            def run_drain() -> None:
                result.update(drain_continuous_lane_merge(camp, max_batch_size=1))

            shutil.copytree = _gated_copytree  # type: ignore[assignment]
            try:
                thread = threading.Thread(target=run_drain)
                thread.start()
                self.assertTrue(first_stack_copy.wait(timeout=5))
                # Advance HEAD while the first apply is blocked on the stale tree.
                write_json(
                    camp / "head.json",
                    {
                        "digest": fresh_digest,
                        "tree": str(fresh.resolve()),
                        "gen": 2,
                        "metric": 100.0,
                        "note": "fresh",
                        "gate_digest": gate_digest,
                    },
                )
                release_apply.set()
                thread.join(timeout=10)
            finally:
                shutil.copytree = original_copytree

            self.assertTrue(result.get("ok"), result)
            self.assertTrue(result.get("promoted"), result)
            self.assertTrue(result.get("receipt", {}).get("stale_remeasure"), result)
            self.assertEqual(
                result["receipt"]["target_head_digest"], fresh_digest, result
            )
            st = continuous_lane_ticket_status(camp, tid)["ticket"]
            self.assertEqual(st["status"], "merged")
            head_tree = Path(json.loads((camp / "head.json").read_text())["tree"])
            self.assertEqual(head_tree.joinpath("lane_a", "x.txt").read_text(), "b\n")

    def test_sequential_promotes_keep_both_edits(self) -> None:
        """Concurrent drains on disjoint edits; final HEAD keeps both overlays."""
        import inferrsi.harness.continuous_lane.primitives as prim

        def _sum_metric(tree: Path, metric_file: str) -> float:
            del metric_file
            return float((tree / "lane_a" / "x.txt").read_text().strip()) + float(
                (tree / "lane_b" / "y.txt").read_text().strip()
            )

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            (seed / "lane_a" / "x.txt").write_text("10\n")
            (seed / "lane_b" / "y.txt").write_text("10\n")
            camp = base / "camp"
            original = prim.read_tree_metric

            def _fast_sum(tree: Path, metric_file: str) -> float:
                return _sum_metric(tree, metric_file)

            both_measuring = threading.Barrier(2, timeout=10)
            first_measure_threads: set[int] = set()
            first_lock = threading.Lock()
            first_pass_order: list[int] = []

            def _gated_sum(tree: Path, metric_file: str) -> float:
                tid = threading.get_ident()
                with first_lock:
                    first = tid not in first_measure_threads
                    if first:
                        first_measure_threads.add(tid)
                if first:
                    both_measuring.wait()
                    with first_lock:
                        first_pass_order.append(tid)
                        ordinal = len(first_pass_order)
                    if ordinal > 1:
                        for _ in range(250):
                            if json.loads((camp / "head.json").read_text()).get("gen", 0) >= 1:
                                break
                            time.sleep(0.02)
                        else:
                            raise AssertionError("first drain did not promote in time")
                return _sum_metric(tree, metric_file)

            prim.read_tree_metric = _fast_sum  # type: ignore[assignment]
            try:
                open_continuous_lane(
                    _spec(
                        max_batch_size=1,
                        metric={
                            "name": "sum",
                            "better": "lower",
                            "file": "score.txt",
                            "min_improvement_pct": 0.0,
                        },
                        lanes=[
                            {"id": "L_a", "globs": ["lane_a/*"]},
                            {"id": "L_b", "globs": ["lane_b/*"]},
                        ],
                    ),
                    seed,
                    camp,
                )
                a = claim_continuous_lane_ticket(camp, "L_a")
                b = claim_continuous_lane_ticket(camp, "L_b")
                Path(a["ticket"]["work_tree"], "lane_a", "x.txt").write_text("3\n")
                Path(b["ticket"]["work_tree"], "lane_b", "y.txt").write_text("4\n")
                serve_continuous_lane_ticket(camp, a["ticket"]["ticket_id"])
                serve_continuous_lane_ticket(camp, b["ticket"]["ticket_id"])
                prim.read_tree_metric = _gated_sum  # type: ignore[assignment]
                results: list[dict] = []

                def run_drain() -> None:
                    results.append(drain_continuous_lane_merge(camp, max_batch_size=1))

                threads = [threading.Thread(target=run_drain) for _ in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=15)
                promoted = [r for r in results if r.get("promoted")]
                self.assertEqual(len(promoted), 2, results)
                self.assertTrue(
                    any(r.get("receipt", {}).get("stale_remeasure") for r in results),
                    results,
                )
                head_tree = Path(json.loads((camp / "head.json").read_text())["tree"])
                self.assertEqual(head_tree.joinpath("lane_a", "x.txt").read_text(), "3\n")
                self.assertEqual(head_tree.joinpath("lane_b", "y.txt").read_text(), "4\n")
                self.assertEqual(
                    json.loads((camp / "head.json").read_text())["metric"], 7.0
                )
            finally:
                prim.read_tree_metric = original

    def test_concurrent_claim_same_lane_one_wins(self) -> None:
        """Two claims on one lane → exactly one ok; the other is lane busy."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            barrier = threading.Barrier(2, timeout=10)
            results: list[dict] = []

            def run_claim() -> None:
                barrier.wait()
                results.append(claim_continuous_lane_ticket(camp, "L_a"))

            threads = [threading.Thread(target=run_claim) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)

            oks = [r for r in results if r.get("ok")]
            busy = [r for r in results if r.get("reason") == "lane busy"]
            self.assertEqual(len(results), 2, results)
            self.assertEqual(len(oks), 1, results)
            self.assertEqual(len(busy), 1, results)
            tickets = list((camp / "tickets").glob("*.json"))
            self.assertEqual(len(tickets), 1)
            self.assertEqual(
                json.loads(tickets[0].read_text())["status"], "claimed"
            )

    def test_cancel_during_claim_fork_not_resurrected(self) -> None:
        """Cancel while claim forks → discard sticks; claim does not overwrite."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            saw_ticket = threading.Event()
            release_fork = threading.Event()
            original_copytree = shutil.copytree
            claim_result: dict = {}

            def _gated_copytree(*args, **kwargs):
                tickets = list((camp / "tickets").glob("*.json"))
                if tickets:
                    saw_ticket.set()
                    release_fork.wait(timeout=5)
                return original_copytree(*args, **kwargs)

            def run_claim() -> None:
                claim_result.update(claim_continuous_lane_ticket(camp, "L_a"))

            shutil.copytree = _gated_copytree  # type: ignore[assignment]
            try:
                t = threading.Thread(target=run_claim)
                t.start()
                self.assertTrue(saw_ticket.wait(timeout=5))
                tickets = list((camp / "tickets").glob("*.json"))
                self.assertEqual(len(tickets), 1)
                tid = json.loads(tickets[0].read_text())["ticket_id"]
                cancelled = cancel_continuous_lane_ticket(camp, tid)
                self.assertTrue(cancelled["ok"], cancelled)
                self.assertEqual(cancelled["ticket"]["status"], "discarded")
                release_fork.set()
                t.join(timeout=10)
            finally:
                shutil.copytree = original_copytree

            self.assertFalse(claim_result.get("ok"), claim_result)
            self.assertIn("not claimable", claim_result.get("reason", ""))
            st = continuous_lane_ticket_status(camp, tid)["ticket"]
            self.assertEqual(st["status"], "discarded")
            self.assertEqual(st.get("result"), "cancelled")
            # Lane reclaimable after discard.
            again = claim_continuous_lane_ticket(camp, "L_a")
            self.assertTrue(again["ok"], again)

    def test_recover_reclaims_orphan_claim_placeholder(self) -> None:
        """Crash after claimed occupancy, before fork → recover frees the lane."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            tid = "L_a-orphan01"
            write_json(
                camp / "tickets" / f"{tid}.json",
                {
                    "ticket_id": tid,
                    "lane_id": "L_a",
                    "globs": ["lane_a/*", "score.txt"],
                    "base_digest": None,
                    "baseline_metric": 100.0,
                    "work_tree": str(camp / "work" / tid),
                    "base_tree": str(camp / "work" / f"{tid}.base"),
                    "status": "claimed",
                    "measure_budget_started": False,
                    "metric": None,
                    "result": None,
                    "batch_id": None,
                    "claimed_at": time.time(),
                },
            )
            recovered = recover_continuous_lane_head(camp)
            self.assertTrue(recovered["ok"], recovered)
            self.assertFalse((camp / "tickets" / f"{tid}.json").is_file())
            again = claim_continuous_lane_ticket(camp, "L_a")
            self.assertTrue(again["ok"], again)

    def test_recover_keeps_aged_bound_claim(self) -> None:
        """Bound claimed tickets stay; claim releases the lease when it returns."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            path = camp / "tickets" / f"{tid}.json"
            ticket = json.loads(path.read_text())
            ticket["claimed_at"] = time.time() - 7200.0
            write_json(path, ticket)
            recovered = recover_continuous_lane_head(camp)
            self.assertTrue(recovered["ok"], recovered)
            self.assertTrue(path.is_file())
            status = continuous_lane_ticket_status(camp, tid)["ticket"]
            self.assertEqual(status["status"], "claimed")
            busy = claim_continuous_lane_ticket(camp, "L_a")
            self.assertFalse(busy["ok"], busy)
            served = serve_continuous_lane_ticket(camp, tid)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["status"], "queued_merge")

    def test_recover_keeps_fresh_bound_claim(self) -> None:
        """A freshly bound claim (lease released, caller alive) is not dropped."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            self.assertTrue(claimed["ticket"].get("base_digest"))
            recovered = recover_continuous_lane_head(camp)
            self.assertTrue(recovered["ok"], recovered)
            self.assertTrue((camp / "tickets" / f"{tid}.json").is_file())
            st = continuous_lane_ticket_status(camp, tid)["ticket"]
            self.assertEqual(st["status"], "claimed")
            self.assertTrue(st.get("base_digest"))

    def test_non_finite_threshold_is_rejected_before_campaign_creation(self) -> None:
        """A non-finite gate threshold cannot leave a partial campaign directory."""
        for threshold in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(threshold=threshold), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                seed = _seed(base / "seed", 100.0)
                camp = base / "camp"
                with self.assertRaisesRegex(CampaignPlanError, "must be finite"):
                    open_continuous_lane(
                        _spec(
                            metric={
                                "name": "score",
                                "better": "lower",
                                "file": "score.txt",
                                "min_improvement_pct": threshold,
                            }
                        ),
                        seed,
                        camp,
                    )
                self.assertFalse(camp.exists())

    def test_non_finite_metric_is_measure_error_not_crash(self) -> None:
        """inf/-inf metric fails serve to a terminal state; the lane is not stuck."""
        for raw in ("inf", "-inf"):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                seed = _seed(base / "seed", 100.0)
                camp = base / "camp"
                open_continuous_lane(_spec(), seed, camp)
                claimed = claim_continuous_lane_ticket(camp, "L_a")
                tid = claimed["ticket"]["ticket_id"]
                Path(claimed["ticket"]["work_tree"], "score.txt").write_text(f"{raw}\n")
                served = serve_continuous_lane_ticket(camp, tid)
                self.assertTrue(served["ok"], served)
                self.assertFalse(served.get("enqueued"))
                self.assertEqual(served["ticket"]["status"], "failed")
                self.assertIn("not finite", served["ticket"].get("error", ""))
                saved = json.loads((camp / "tickets" / f"{tid}.json").read_text())
                self.assertIsNone(saved.get("metric"))
                self.assertNotIn("delta_pct", saved)
                budget = json.loads((camp / "budget.json").read_text())
                self.assertEqual(budget["attempt_count"], 1)
                again = claim_continuous_lane_ticket(camp, "L_a")
                self.assertTrue(again["ok"], again)

    def test_serve_measure_errors_settle_ticket(self) -> None:
        """Metric I/O and malformed baselines fail terminally after charge."""
        import inferrsi.harness.continuous_lane.primitives as prim

        for failure in ("read", "baseline"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                seed = _seed(base / "seed", 100.0)
                camp = base / "camp"
                open_continuous_lane(_spec(), seed, camp)
                claimed = claim_continuous_lane_ticket(camp, "L_a")
                tid = claimed["ticket"]["ticket_id"]
                work = Path(claimed["ticket"]["work_tree"])
                (work / "score.txt").write_text("80\n")
                if failure == "baseline":
                    ticket_path = camp / "tickets" / f"{tid}.json"
                    ticket = json.loads(ticket_path.read_text())
                    ticket["baseline_metric"] = "not-a-number"
                    write_json(ticket_path, ticket)
                    served = serve_continuous_lane_ticket(camp, tid)
                else:
                    with patch.object(
                        prim,
                        "read_tree_metric",
                        side_effect=OSError("metric read failed"),
                    ):
                        served = serve_continuous_lane_ticket(camp, tid)

                self.assertTrue(served["ok"], served)
                self.assertFalse(served.get("enqueued"), served)
                self.assertEqual(served["ticket"]["status"], "failed")
                expected_error = (
                    "metric read failed" if failure == "read" else "invalid baseline"
                )
                self.assertIn(expected_error, served["ticket"].get("error", ""))
                budget = json.loads((camp / "budget.json").read_text())
                self.assertEqual(budget["attempt_count"], 1)
                again = claim_continuous_lane_ticket(camp, "L_a")
                self.assertTrue(again["ok"], again)

    def test_drain_settles_non_finite_close_metric(self) -> None:
        """A post-serve non-finite metric write must not strand a merging batch."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("80\n")
            served = serve_continuous_lane_ticket(camp, tid)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["status"], "queued_merge")
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("inf\n")
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("ok"), drained)
            self.assertTrue(drained.get("drained"), drained)
            self.assertFalse(drained.get("promoted"), drained)
            self.assertEqual(drained["receipt"]["verdict"], "discard_members")
            saved = json.loads((camp / "tickets" / f"{tid}.json").read_text())
            self.assertEqual(saved["status"], "apply_failed")
            again = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(again.get("ok"), again)
            self.assertFalse(again.get("drained"), again)

    def test_drain_settles_blank_close_metric(self) -> None:
        """A blank metric file produces a durable failure receipt, not a stuck merge."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("80\n")
            served = serve_continuous_lane_ticket(camp, tid)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["status"], "queued_merge")

            (work / "score.txt").write_text(" \n\t\n")
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("ok"), drained)
            self.assertTrue(drained.get("drained"), drained)
            self.assertFalse(drained.get("promoted"), drained)
            self.assertEqual(drained["receipt"]["verdict"], "discard_members")
            self.assertIn("apply_error:ValueError", drained["receipt"]["conflicts"])
            saved = json.loads((camp / "tickets" / f"{tid}.json").read_text())
            self.assertEqual(saved["status"], "apply_failed")
            again = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(again.get("ok"), again)
            self.assertFalse(again.get("drained"), again)

    def test_drain_fails_legacy_queued_ticket_without_frozen_ownership(self) -> None:
        """An old queued ticket with wildcard ownership is settled without apply."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            opened = open_continuous_lane(
                _spec(lanes=[{"id": "L_a", "globs": ["*"]}]),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            work.joinpath("score.txt").write_text("80\n")

            ticket_path = camp / "tickets" / f"{tid}.json"
            ticket = json.loads(ticket_path.read_text())
            ticket.update(
                {
                    "globs": ["*"],
                    "globs_narrowed": False,
                    "status": "queued_merge",
                    "result": "pass",
                    "metric": 80.0,
                    "measure_budget_started": True,
                }
            )
            ticket.pop("globs_frozen", None)
            write_json(ticket_path, ticket)
            budget = json.loads((camp / "budget.json").read_text())
            budget["attempts"][tid] = True
            budget["attempt_count"] = len(budget["attempts"])
            write_json(camp / "budget.json", budget)
            write_json(camp / "merge-queue.json", {"tickets": [tid]})

            refused = cancel_continuous_lane_ticket(camp, tid)
            self.assertFalse(refused["ok"], refused)
            self.assertTrue(refused["attempt_charged"], refused)
            self.assertEqual(refused["ticket"]["status"], "queued_merge")

            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("ok"), drained)
            self.assertTrue(drained.get("drained"), drained)
            self.assertFalse(drained.get("promoted"), drained)
            self.assertEqual(drained.get("reason"), "queued ticket has no frozen literal ownership")
            self.assertEqual(drained["receipt"]["verdict"], "discard_members")
            self.assertEqual(drained["receipt"]["target_head_digest"], opened["head"]["digest"])
            self.assertEqual(
                drained["receipt"]["conflicts"],
                ["unsafe_legacy_ownership"],
            )
            saved = json.loads(ticket_path.read_text())
            self.assertEqual(saved["status"], "apply_failed")
            self.assertEqual(saved["result"], "apply_failed")
            queue = json.loads((camp / "merge-queue.json").read_text())
            self.assertEqual(queue["tickets"], [])
            head = json.loads((camp / "head.json").read_text())
            self.assertEqual(head["digest"], opened["head"]["digest"])
            again = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(again.get("ok"), again)
            self.assertFalse(again.get("drained"), again)

    def test_serve_refuses_non_finite_metric_delta(self) -> None:
        """Overflowing percent delta must fail closed instead of persisting inf."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 1e308)
            camp = base / "camp"
            open_continuous_lane(
                _spec(metric={
                    "name": "score",
                    "better": "lower",
                    "file": "score.txt",
                    "min_improvement_pct": 300.0,
                }),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            Path(claimed["ticket"]["work_tree"], "score.txt").write_text("-1e308\n")
            served = serve_continuous_lane_ticket(camp, tid)
            self.assertTrue(served["ok"], served)
            self.assertFalse(served.get("enqueued"))
            self.assertEqual(served["ticket"]["status"], "failed")
            self.assertIn("not finite", served["ticket"].get("error", ""))
            queue = json.loads((camp / "merge-queue.json").read_text())
            self.assertEqual(queue.get("tickets"), [])
            saved = json.loads((camp / "tickets" / f"{tid}.json").read_text())
            self.assertNotIn("delta_pct", saved)

    def test_drain_fails_non_finite_close_delta(self) -> None:
        """A non-finite close comparison is failed, never recorded as a RETAIN."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 1e308)
            camp = base / "camp"
            open_continuous_lane(
                _spec(
                    metric={
                        "name": "score",
                        "better": "lower",
                        "file": "score.txt",
                        "min_improvement_pct": 1.0,
                    }
                ),
                seed,
                camp,
            )
            claimed = claim_continuous_lane_ticket(camp, "L_a")
            tid = claimed["ticket"]["ticket_id"]
            work = Path(claimed["ticket"]["work_tree"])
            (work / "score.txt").write_text("0\n")
            served = serve_continuous_lane_ticket(camp, tid)
            self.assertTrue(served["ok"], served)
            self.assertEqual(served["ticket"]["status"], "queued_merge")

            (work / "score.txt").write_text("-1e308\n")
            drained = drain_continuous_lane_merge(camp, max_batch_size=1)
            self.assertTrue(drained.get("ok"), drained)
            self.assertTrue(drained.get("drained"), drained)
            self.assertFalse(drained.get("promoted"), drained)
            self.assertEqual(drained["receipt"]["verdict"], "discard_members")
            self.assertEqual(
                drained["receipt"]["conflicts"],
                ["comparison_error:ValueError"],
            )
            saved = json.loads((camp / "tickets" / f"{tid}.json").read_text())
            self.assertEqual(saved["status"], "apply_failed")
            receipt_files = list((camp / "merges").glob("m*.json"))
            self.assertEqual(len(receipt_files), 1)

    def test_live_claim_fork_not_reclaimed_by_recover(self) -> None:
        """In-flight claim lease survives recover; second claim stays lane busy."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            saw_ticket = threading.Event()
            release_fork = threading.Event()
            original_copytree = shutil.copytree
            claim_result: dict = {}

            def _gated_copytree(*args, **kwargs):
                tickets = list((camp / "tickets").glob("*.json"))
                if tickets:
                    saw_ticket.set()
                    release_fork.wait(timeout=5)
                return original_copytree(*args, **kwargs)

            def run_claim() -> None:
                claim_result.update(claim_continuous_lane_ticket(camp, "L_a"))

            shutil.copytree = _gated_copytree  # type: ignore[assignment]
            try:
                t = threading.Thread(target=run_claim)
                t.start()
                self.assertTrue(saw_ticket.wait(timeout=5))
                recover_continuous_lane_head(camp)
                tickets = list((camp / "tickets").glob("*.json"))
                self.assertEqual(len(tickets), 1, tickets)
                busy = claim_continuous_lane_ticket(camp, "L_a")
                self.assertFalse(busy.get("ok"), busy)
                self.assertEqual(busy.get("reason"), "lane busy")
                release_fork.set()
                t.join(timeout=10)
            finally:
                shutil.copytree = original_copytree

            self.assertTrue(claim_result.get("ok"), claim_result)

    def test_reclaim_refuses_foreign_tree_paths(self) -> None:
        """Orphan reclaim must not rmtree paths outside managed work/<tid>."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            foreign = base / "foreign_keep"
            foreign.mkdir()
            (foreign / "marker.txt").write_text("keep\n")
            tid = "L_a-orphan02"
            write_json(
                camp / "tickets" / f"{tid}.json",
                {
                    "ticket_id": tid,
                    "lane_id": "L_a",
                    "globs": ["lane_a/*", "score.txt"],
                    "base_digest": None,
                    "baseline_metric": 100.0,
                    "work_tree": str(foreign),
                    "base_tree": str(camp / "work" / f"{tid}.base"),
                    "status": "claimed",
                    "measure_budget_started": False,
                    "metric": None,
                    "result": None,
                    "batch_id": None,
                    "claimed_at": time.time(),
                },
            )
            recovered = recover_continuous_lane_head(camp)
            self.assertTrue(recovered["ok"], recovered)
            st = continuous_lane_ticket_status(camp, tid)["ticket"]
            self.assertEqual(st["status"], "discarded")
            self.assertEqual(st.get("result"), "reclaim_path_mismatch")
            self.assertTrue(foreign.is_dir())
            self.assertEqual((foreign / "marker.txt").read_text(), "keep\n")
            again = claim_continuous_lane_ticket(camp, "L_a")
            self.assertTrue(again["ok"], again)

    def test_reclaim_refuses_work_tree_symlink_alias(self) -> None:
        """Orphan reclaim must not follow work/<tid> symlink into another tree."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            seed = _seed(base / "seed", 100.0)
            camp = base / "camp"
            open_continuous_lane(_spec(), seed, camp)
            other = camp / "work" / "other_ticket"
            other.mkdir(parents=True)
            (other / "marker.txt").write_text("alive\n")
            tid = "L_a-orphan03"
            work = camp / "work" / tid
            work.symlink_to(other)
            write_json(
                camp / "tickets" / f"{tid}.json",
                {
                    "ticket_id": tid,
                    "lane_id": "L_a",
                    "globs": ["lane_a/*", "score.txt"],
                    "base_digest": None,
                    "baseline_metric": 100.0,
                    "work_tree": str((camp / "work").resolve() / tid),
                    "base_tree": str((camp / "work").resolve() / f"{tid}.base"),
                    "status": "claimed",
                    "measure_budget_started": False,
                    "metric": None,
                    "result": None,
                    "batch_id": None,
                    "claimed_at": time.time(),
                },
            )
            recovered = recover_continuous_lane_head(camp)
            self.assertTrue(recovered["ok"], recovered)
            st = continuous_lane_ticket_status(camp, tid)["ticket"]
            self.assertEqual(st["status"], "discarded")
            self.assertEqual(st.get("result"), "reclaim_path_alias")
            self.assertTrue(other.is_dir())
            self.assertEqual((other / "marker.txt").read_text(), "alive\n")
            self.assertTrue(work.is_symlink())
            again = claim_continuous_lane_ticket(camp, "L_a")
            self.assertTrue(again["ok"], again)


if __name__ == "__main__":
    unittest.main()

