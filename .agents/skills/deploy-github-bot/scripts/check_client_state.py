"""Verify the journal with synthetic GitHub results, including process loss."""

from __future__ import annotations

import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(ASSETS))

from client_state import Conflict, Journal  # noqa: E402

BINDING = {"repository_id": 10, "account_id": 20, "login": "example-reviewer"}
SNAPSHOT = {"base": "base-1", "head": "head-1", "scope": "decision-1"}
PLAN = {"head": "head-1", "author": 20, "body": "test-review"}
FIRST = "10:1:first-review"
MENTION = "10:1:conversation:15"


def open_journal(database):
    connection = sqlite3.connect(database)
    return connection, Journal(connection, **BINDING)


def lost_writer(database, remote, job, reserved, release):
    connection, journal = open_journal(database)
    with connection:
        result = journal.begin(job, "review", PLAN)
    if result["action"] != "write-once":
        os._exit(2)
    reserved.set()
    if not release.wait(20):
        os._exit(3)
    remote.write_text(json.dumps({"id": 31, **PLAN, "marker": result["marker"]}), encoding="utf-8")
    os._exit(19)


class ClientJournalChecks(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.database = self.directory / "journal.sqlite3"
        self.connection, self.journal = open_journal(self.database)
        self.addCleanup(lambda: self.connection.close())
        self.journal.initialize("2026-01-01T00:00:00Z")

    def restart(self):
        self.connection.close()
        self.connection, self.journal = open_journal(self.database)

    def register(self, *keys, mode="review", target="issue:1"):
        return self.journal.register(target, mode, list(keys), SNAPSHOT)["id"]

    def test_cli_binding_is_stable_and_fails_closed(self):
        cli = [
            sys.executable,
            str(ASSETS / "client_state.py"),
            "--db",
            str(self.database),
            "--repository-id",
            "10",
            "--account-id",
            "21",
            "--login",
            "other-reviewer",
            "verify",
        ]
        result = subprocess.run(cli, capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.journal.verify(), {"activated_at": "2026-01-01T00:00:00Z"})

    def test_first_review_and_mention_share_one_job_and_one_publication(self):
        job = self.register(FIRST, MENTION)
        self.assertEqual(self.journal.pending(), [job])
        self.assertEqual(self.journal.begin(job, "review", PLAN)["action"], "write-once")
        self.journal.finish(job, "review", {"id": 31})
        self.restart()
        self.assertEqual(self.register(MENTION), job)
        self.assertEqual(self.register(FIRST), job)
        self.assertEqual(self.journal.begin(job, "review", PLAN)["action"], "done")
        self.assertEqual(self.journal.pending(), [])
        with self.assertRaises(Conflict):
            self.journal.begin(job, "review", {**PLAN, "head": "later-head"})

    def test_delayed_stop_is_terminal_for_both_modes(self):
        cases = [
            ("issue:1", "review", FIRST, "review"),
            ("issue:2", "develop", "10:2:conversation:15", "claim"),
        ]
        for target, mode, key, stage in cases:
            job = self.register(key, mode=mode, target=target)
            self.journal.stop(job)
            self.restart()
            self.assertEqual(self.register(key, mode=mode, target=target), job)
            self.assertEqual(self.journal.begin(job, stage, PLAN), {"action": "stopped"})
            self.assertEqual(self.journal.inspect(job)["effects"], {})
        self.assertEqual(self.journal.pending(), [])

    def test_develop_rejects_parallel_claim_and_stops_before_push(self):
        job = self.register(MENTION, mode="develop")
        with self.assertRaises(Conflict):
            self.register("10:1:conversation:16", mode="develop")
        self.journal.begin(job, "claim", {"author": 20})
        self.journal.finish(job, "claim", {"id": 12})
        self.journal.stop(job)
        self.restart()
        self.assertEqual(
            self.journal.begin(job, "branch", {"tip": "commit-1"})["action"], "stopped"
        )
        self.assertEqual(set(self.journal.inspect(job)["effects"]), {"claim"})

    def test_recover_unacknowledged_push_before_opening_draft(self):
        job = self.register(MENTION, mode="develop")
        with self.assertRaises(Conflict):
            self.journal.begin(job, "pr", {"draft": True})
        self.journal.begin(job, "claim", {"author": 20})
        self.journal.finish(job, "claim", {"id": 12})
        branch = {"ref": "refs/heads/example-task", "tip": "commit-1"}
        self.assertEqual(self.journal.begin(job, "branch", branch)["action"], "write-once")
        self.restart()
        self.assertEqual(
            self.journal.begin(job, "branch", branch), {"action": "reconcile", "plan": branch}
        )
        self.journal.finish(job, "branch", branch)
        self.assertEqual(self.journal.begin(job, "pr", {"draft": True})["action"], "write-once")

    def test_overlapping_wake_reconciles_after_writer_dies(self):
        job = self.register(FIRST, target="pr:1")
        remote = self.directory / "github-result.json"
        context = multiprocessing.get_context("spawn")
        reserved, release = context.Event(), context.Event()
        worker = context.Process(
            target=lost_writer, args=(self.database, remote, job, reserved, release)
        )
        worker.start()
        try:
            self.assertTrue(reserved.wait(20))
            self.assertEqual(self.journal.begin(job, "review", PLAN)["action"], "reconcile")
            self.assertFalse(remote.exists())
        finally:
            release.set()
            worker.join(20)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        self.assertEqual(worker.exitcode, 19)
        self.restart()
        self.assertEqual(self.journal.begin(job, "review", PLAN)["action"], "reconcile")
        receipt = json.loads(remote.read_text(encoding="utf-8"))
        self.assertEqual(
            receipt, {"id": 31, **PLAN, "marker": f"<!-- deploy-github-bot:{job}:review -->"}
        )
        self.journal.finish(job, "review", receipt)
        self.assertEqual(
            self.journal.begin(job, "review", PLAN), {"action": "done", "receipt": receipt}
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
