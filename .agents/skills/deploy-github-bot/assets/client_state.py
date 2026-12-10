"""Coordinate GitHub writes across restarts and overlapping client wakes."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

STAGES = {"review": ("review",), "develop": ("claim", "branch", "pr")}


class Conflict(RuntimeError):
    """The confirmed deployment, queued job, or intended write has changed."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Journal:
    def __init__(self, connection, *, repository_id, account_id, login):
        if repository_id < 1 or account_id < 1 or not re.fullmatch(r"[A-Za-z0-9-]+", login):
            raise Conflict("expected verified GitHub repository and account identifiers")
        self.connection = connection
        self.repository_id = repository_id
        self.binding = (repository_id, account_id, login.lower())

    @contextmanager
    def transaction(self):
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            yield

    def initialize(self, activated_at):
        if datetime.fromisoformat(activated_at).utcoffset() is None:
            raise Conflict("activation time needs a time zone")
        with self.transaction():
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS deployment (
                    slot INTEGER PRIMARY KEY CHECK (slot = 1), repository_id INTEGER NOT NULL,
                    account_id INTEGER NOT NULL, login TEXT NOT NULL, activated_at TEXT NOT NULL
                )"""
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO deployment VALUES (1, ?, ?, ?, ?)",
                (*self.binding, activated_at),
            )
            self.verify()
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, target TEXT NOT NULL, mode TEXT NOT NULL,
                    snapshot TEXT NOT NULL, state TEXT NOT NULL
                )"""
            )
            self.connection.execute(
                """CREATE UNIQUE INDEX IF NOT EXISTS active_development ON jobs (target)
                    WHERE mode = 'develop' AND state = 'active'"""
            )
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS routes (
                    key TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id)
                )"""
            )
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS effects (
                    job_id TEXT NOT NULL REFERENCES jobs(id), stage TEXT NOT NULL,
                    plan TEXT NOT NULL, receipt TEXT, PRIMARY KEY (job_id, stage)
                )"""
            )

    def verify(self):
        row = self.connection.execute(
            "SELECT repository_id, account_id, login, activated_at FROM deployment WHERE slot = 1"
        ).fetchone()
        if row is None or tuple(row[:3]) != self.binding:
            raise Conflict("the journal binding differs from the current repository or account")
        return {"activated_at": row[3]}

    def inspect(self, job_id):
        job = self.connection.execute(
            "SELECT target, mode, snapshot, state FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if job is None:
            raise Conflict("unknown job")
        keys = self.connection.execute(
            "SELECT key FROM routes WHERE job_id = ? ORDER BY key", (job_id,)
        )
        effects = self.connection.execute(
            "SELECT stage, plan, receipt FROM effects WHERE job_id = ?", (job_id,)
        )
        target, mode, snapshot, state = job
        return {
            "id": job_id,
            "target": target,
            "mode": mode,
            "snapshot": json.loads(snapshot),
            "state": state,
            "keys": [row[0] for row in keys],
            "effects": {
                stage: {
                    "plan": json.loads(plan),
                    "receipt": None if receipt is None else json.loads(receipt),
                }
                for stage, plan, receipt in effects
            },
        }

    def pending(self):
        rows = self.connection.execute("SELECT id FROM jobs WHERE state = 'active' ORDER BY rowid")
        return [row[0] for row in rows]

    def register(self, target, mode, keys, snapshot):
        """Attach routes from one poll to a single frozen job before doing work."""
        match = re.fullmatch(r"(issue|pr):([1-9][0-9]*)", target)
        if match is None or mode not in STAGES or (mode == "develop" and match[1] != "issue"):
            raise Conflict("invalid target or mode")
        key_pattern = (
            rf"{self.repository_id}:{match[2]}:"
            r"(first-review|(?:conversation|inline-review):[1-9][0-9]*)"
        )
        if (
            not isinstance(keys, list)
            or not keys
            or not all(re.fullmatch(key_pattern, key) for key in keys)
        ):
            raise Conflict("expected route keys for exactly one target")
        if not isinstance(snapshot, dict) or not snapshot:
            raise Conflict("expected the frozen live target and authority snapshot")
        keys = sorted(set(keys))
        with self.transaction():
            known_jobs = set()
            for key in keys:
                row = self.connection.execute(
                    "SELECT job_id FROM routes WHERE key = ?", (key,)
                ).fetchone()
                if row is not None:
                    known_jobs.add(row[0])
            if len(known_jobs) > 1:
                raise Conflict("routes already belong to separate jobs")
            if known_jobs:
                job_id = known_jobs.pop()
                job = self.inspect(job_id)
                if (target, mode) != (job["target"], job["mode"]):
                    raise Conflict("queued routes have a different target or mode")
                if set(keys) <= set(job["keys"]):
                    return job
                if job["snapshot"] != snapshot or job["state"] == "stopped":
                    raise Conflict("new aliases require the same live batch and an unstopped job")
            else:
                job_id = uuid4().hex
                try:
                    self.connection.execute(
                        "INSERT INTO jobs VALUES (?, ?, ?, ?, 'active')",
                        (job_id, target, mode, canonical(snapshot)),
                    )
                except sqlite3.IntegrityError as exc:
                    raise Conflict("an active development request already owns this Issue") from exc
            self.connection.executemany(
                "INSERT OR IGNORE INTO routes VALUES (?, ?)", [(key, job_id) for key in keys]
            )
            return self.inspect(job_id)

    def stop(self, job_id):
        with self.transaction():
            self.connection.execute(
                "UPDATE jobs SET state = 'stopped' WHERE id = ? AND state = 'active'", (job_id,)
            )
            return self.inspect(job_id)

    def begin(self, job_id, stage, plan):
        """Grant one caller the write, then require read-only reconciliation."""
        with self.transaction():
            job = self.inspect(job_id)
            stages = STAGES[job["mode"]]
            if stage not in stages:
                raise Conflict("this job cannot perform that stage")
            if job["state"] == "stopped":
                return {"action": "stopped"}
            previous = stages[: stages.index(stage)]
            if any(not job["effects"].get(key, {}).get("receipt") for key in previous):
                raise Conflict("the preceding write has no verified receipt")
            effect = job["effects"].get(stage)
            if effect is not None:
                if effect["plan"] != plan:
                    raise Conflict("the frozen write plan differs")
                if effect["receipt"] is not None:
                    return {"action": "done", "receipt": effect["receipt"]}
                return {"action": "reconcile", "plan": effect["plan"]}
            if not isinstance(plan, dict) or not plan or job["state"] != "active":
                raise Conflict("expected an active job and the exact intended effect")
            self.connection.execute(
                "INSERT INTO effects (job_id, stage, plan) VALUES (?, ?, ?)",
                (job_id, stage, canonical(plan)),
            )
            return {
                "action": "write-once",
                "marker": f"<!-- deploy-github-bot:{job_id}:{stage} -->",
            }

    def finish(self, job_id, stage, receipt):
        """Record independently verified GitHub evidence for the reserved write."""
        if not isinstance(receipt, dict) or not receipt:
            raise Conflict("expected the verified GitHub result")
        with self.transaction():
            job = self.inspect(job_id)
            effect = job["effects"].get(stage)
            if effect is None:
                raise Conflict("the write was never reserved")
            if effect["receipt"] is not None and effect["receipt"] != receipt:
                raise Conflict("the recorded GitHub result differs")
            self.connection.execute(
                "UPDATE effects SET receipt = ? WHERE job_id = ? AND stage = ? AND receipt IS NULL",
                (canonical(receipt), job_id, stage),
            )
            if stage == STAGES[job["mode"]][-1]:
                self.connection.execute(
                    "UPDATE jobs SET state = 'done' WHERE id = ? AND state = 'active'", (job_id,)
                )
            return self.inspect(job_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--repository-id", required=True, type=int)
    parser.add_argument("--account-id", required=True, type=int)
    parser.add_argument("--login", required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("initialize")
    actions.add_parser("verify")
    actions.add_parser("register")
    actions.add_parser("pending")
    for action in ("inspect", "stop", "begin", "finish"):
        subparser = actions.add_parser(action)
        subparser.add_argument("job_id")
        if action in {"begin", "finish"}:
            subparser.add_argument("stage", choices=("review", "claim", "branch", "pr"))
    args = parser.parse_args()
    try:
        path = args.db.resolve()
        uri = path.as_uri() + ("?mode=rwc" if args.action == "initialize" else "?mode=rw")
        with sqlite3.connect(uri, uri=True, isolation_level=None) as database:
            database.execute("PRAGMA foreign_keys = ON")
            journal = Journal(
                database,
                repository_id=args.repository_id,
                account_id=args.account_id,
                login=args.login,
            )
            if args.action == "initialize":
                journal.initialize(json.load(sys.stdin)["activated_at"])
            binding = journal.verify()
            if args.action == "register":
                result = journal.register(**json.load(sys.stdin))
            elif args.action == "begin":
                result = journal.begin(args.job_id, args.stage, json.load(sys.stdin))
            elif args.action == "finish":
                result = journal.finish(args.job_id, args.stage, json.load(sys.stdin))
            elif args.action == "pending":
                result = journal.pending()
            elif args.action == "inspect":
                result = journal.inspect(args.job_id)
            elif args.action == "stop":
                result = journal.stop(args.job_id)
            else:
                result = binding
    except (Conflict, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Stopped without a GitHub write ({type(exc).__name__}).\n")
    print(canonical(result))


if __name__ == "__main__":
    main()
