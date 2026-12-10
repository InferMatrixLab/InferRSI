"""Unit tests for Continuous Lane substrate + merge rules."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from continuous_lane.merge import BatchMember, drain_batch, select_compatible
from continuous_lane.trees import fork_tree, globs_overlap, stack_onto_head, tree_digest


class TreeTests(unittest.TestCase):
    def test_digest_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "t"
            root.mkdir()
            (root / "a.txt").write_text("x\n")
            d1 = tree_digest(root)
            d2 = tree_digest(root)
            self.assertEqual(d1, d2)
            (root / "a.txt").write_text("y\n")
            self.assertNotEqual(d1, tree_digest(root))

    def test_stack_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            head = base / "head"
            head.mkdir()
            (head / "a.txt").write_text("1\n")
            (head / "b.txt").write_text("1\n")
            wa = base / "wa"
            wb = base / "wb"
            fork_tree(head, wa)
            fork_tree(head, wb)
            (wa / "a.txt").write_text("2\n")
            (wb / "b.txt").write_text("3\n")
            dest = base / "stack"
            stacked, conflicts = stack_onto_head(
                head, [(["a.txt"], wa), (["b.txt"], wb)], dest
            )
            self.assertEqual(conflicts, [])
            self.assertEqual((stacked / "a.txt").read_text(), "2\n")
            self.assertEqual((stacked / "b.txt").read_text(), "3\n")


class MergeTests(unittest.TestCase):
    def test_overlap_defers(self) -> None:
        self.assertTrue(globs_overlap(["foo/*"], ["foo/bar.txt"]))
        m1 = BatchMember("t1", "L1", ["a.txt"], Path("."), 1.0, "h")
        m2 = BatchMember("t2", "L2", ["a.txt"], Path("."), 1.0, "h")
        m3 = BatchMember("t3", "L3", ["b.txt"], Path("."), 1.0, "h")
        chosen, deferred = select_compatible([m1, m2, m3])
        self.assertEqual([c.ticket_id for c in chosen], ["t1", "t3"])
        self.assertEqual([d.ticket_id for d in deferred], ["t2"])

    def test_drain_promotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            head = base / "head"
            head.mkdir()
            (head / "a.txt").write_text("100\n")
            (head / "b.txt").write_text("100\n")
            wa = base / "wa"
            wb = base / "wb"
            fork_tree(head, wa)
            fork_tree(head, wb)
            (wa / "a.txt").write_text("80\n")
            (wb / "b.txt").write_text("70\n")
            digest = tree_digest(head)

            def measure(tree: Path) -> float:
                return float((tree / "a.txt").read_text()) + float((tree / "b.txt").read_text())

            members = [
                BatchMember("t1", "La", ["a.txt"], wa, 180.0, digest),
                BatchMember("t2", "Lb", ["b.txt"], wb, 170.0, digest),
            ]
            outcome, deferred = drain_batch(
                batch_id="b1",
                head_tree=head,
                head_digest=digest,
                head_metric=200.0,
                members=members,
                work_root=base / "work",
                measure=measure,
                improvement_threshold_pct=1.0,
            )
            self.assertEqual(deferred, [])
            self.assertTrue(outcome.promoted)
            self.assertEqual(outcome.stacked_metric, 150.0)


class M0StaleTests(unittest.TestCase):
    def test_stale_remeasure_promotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            head = base / "head"
            head.mkdir()
            (head / "a.txt").write_text("100\n")
            (head / "b.txt").write_text("100\n")
            # Newer HEAD already improved b
            head2 = base / "head2"
            fork_tree(head, head2)
            (head2 / "b.txt").write_text("50\n")
            old_digest = tree_digest(head)
            new_digest = tree_digest(head2)
            wa = base / "wa"
            fork_tree(head, wa)
            (wa / "a.txt").write_text("70\n")  # ticket forked from old HEAD

            def measure(tree: Path) -> float:
                return float((tree / "a.txt").read_text()) + float(
                    (tree / "b.txt").read_text()
                )

            members = [
                BatchMember("t_old", "La", ["a.txt"], wa, 170.0, old_digest),
            ]
            outcome, deferred = drain_batch(
                batch_id="b1",
                head_tree=head2,
                head_digest=new_digest,
                head_metric=150.0,
                members=members,
                work_root=base / "work",
                measure=measure,
                improvement_threshold_pct=1.0,
                max_batch_size=1,
                remasure_stale=True,
            )
            self.assertEqual(deferred, [])
            self.assertTrue(outcome.promoted, outcome)
            # Applied a=70 onto head2 (b=50) → 120
            self.assertEqual(outcome.stacked_metric, 120.0)
            self.assertIn("stale", outcome.reason)


class SmokeTests(unittest.TestCase):
    def test_smoke_no_barrier(self) -> None:
        from continuous_lane.smoke_demo import run_smoke

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_smoke(Path(tmp) / "camp", budget=6)
            proof = summary["smoke_proof"]
            self.assertTrue(proof["no_barrier_observed"], proof)
            self.assertGreaterEqual(proof["n_batch_drains"], 1)
            self.assertLess(summary["head_metric"], 300.0)
            self.assertEqual(summary["budget_spent"], 6)


if __name__ == "__main__":
    unittest.main()
