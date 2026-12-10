"""Exercise the client's first-review and mention-only routing rules."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))

from client_trigger import Comment, Route, Target, first_review, follow_up  # noqa: E402

START = datetime.fromisoformat("2026-01-01T00:00:00Z")
AT = START + timedelta(minutes=1)
ISSUE = Target(100, 1, "issue")
PR = Target(100, 2, "pr")
MENTION = '<a class="user-mention" href="/example-human">@example-human</a>'


class TriggerChecks(unittest.TestCase):
    def select_first(self, target, first_at=AT, authorized=True):
        return first_review(
            target, activated_at=START, first_eligible_at=first_at, authorized=authorized
        )

    def follow(self, target=ISSUE, *, login="example-human", allowed=True, develop=False, **fields):
        comment = Comment(
            "conversation", 987, AT, AT, "Please @example-human review", MENTION, True
        )
        return follow_up(
            target,
            replace(comment, **fields),
            login=login,
            activated_at=START,
            authorized=allowed,
            development_enabled=develop,
        )

    def test_one_first_key_per_object_and_no_backlog(self):
        self.assertEqual(self.select_first(ISSUE), Route("100:1:first-review", "review"))
        self.assertEqual(self.select_first(PR), self.select_first(PR, AT + timedelta(minutes=5)))
        self.assertIsNone(self.select_first(PR, START - timedelta(seconds=1)))
        self.assertIsNone(self.select_first(ISSUE, authorized=False))
        self.assertIsNone(self.select_first(replace(ISSUE, open=False)))

    def test_draft_waits_for_verified_first_ready(self):
        self.assertIsNone(self.select_first(replace(PR, draft=True)))
        self.assertIsNone(self.select_first(PR, None))
        self.assertEqual(self.select_first(PR), Route("100:2:first-review", "review"))

    def test_already_reviewed_objects_are_silent(self):
        for target in (ISSUE, PR):
            self.assertIsNone(
                first_review(
                    target,
                    activated_at=START,
                    first_eligible_at=AT,
                    authorized=True,
                    prior_first_review=True,
                )
            )

    def test_direct_mentions_are_scoped_and_sources_have_distinct_keys(self):
        self.assertEqual(self.follow(), Route("100:1:conversation:987", "review"))
        self.assertEqual(
            self.follow(PR, source="inline-review"), Route("100:2:inline-review:987", "review")
        )
        self.assertIsNone(self.follow(ISSUE, source="inline-review"))
        self.assertIsNone(self.follow(allowed=False))

    def test_each_deployment_routes_mentions_to_its_own_login(self):
        alternate = MENTION.replace("example-human", "other-deployer")
        self.assertIsNone(self.follow(login="other-deployer"))
        self.assertIsNone(self.follow(rendered=alternate))
        self.assertEqual(
            self.follow(login="Other-Deployer", rendered=alternate),
            Route("100:1:conversation:987", "review"),
        )

    def test_normal_comments_bare_commands_and_quoted_mentions_are_silent(self):
        self.assertIsNone(self.follow(body="Thanks", rendered="<p>Thanks</p>"))
        self.assertIsNone(self.follow(body="/codex review", rendered="<p>/codex review</p>"))
        for tag in ("blockquote", "code", "pre", "del"):
            with self.subTest(tag=tag):
                self.assertIsNone(self.follow(rendered=f"<{tag}>{MENTION}</{tag}>"))
        self.assertIsNone(self.follow(rendered='<a href="/example-human">@example-human</a>'))
        self.assertIsNone(self.follow(rendered=MENTION.replace("example-human", "other")))

    def test_edits_old_comments_and_bot_receipts_are_silent(self):
        self.assertIsNone(self.follow(updated_at=AT + timedelta(seconds=1)))
        self.assertIsNone(self.follow(created_at=START - timedelta(seconds=1), updated_at=START))
        self.assertIsNone(self.follow(human=False))
        self.assertIsNone(self.follow(agent_receipt=True))
        self.assertIsNone(self.follow(replace(PR, open=False)))

    def test_development_requires_an_explicit_mention_on_an_issue(self):
        command = "@example-human /codex develop"
        self.assertIsNone(self.follow(body=command))
        self.assertIsNone(self.follow(PR, body=command, develop=True))
        self.assertEqual(self.follow(body=command, develop=True).mode, "develop")
        self.assertEqual(
            self.follow(body="@example-human can you look at development?", develop=True).mode,
            "review",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
