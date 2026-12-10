"""Select client review requests from verified GitHub objects and rendered comments."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from html.parser import HTMLParser
from typing import Literal


@dataclass(frozen=True)
class Target:
    repository_id: int
    number: int
    kind: Literal["issue", "pr"]
    open: bool = True
    draft: bool = False


@dataclass(frozen=True)
class Route:
    key: str
    mode: Literal["review", "develop"]


@dataclass(frozen=True)
class Comment:
    source: Literal["conversation", "inline-review"]
    id: int
    created_at: datetime
    updated_at: datetime
    body: str
    rendered: str
    human: bool
    agent_receipt: bool = False


def first_review(
    target: Target,
    *,
    activated_at: datetime,
    first_eligible_at: datetime | None,
    authorized: bool,
    prior_first_review: bool = False,
) -> Route | None:
    """The same key covers an object's first review across revisions and reruns."""
    if (
        not authorized
        or prior_first_review
        or not target.open
        or target.draft
        or first_eligible_at is None
        or first_eligible_at < activated_at
    ):
        return None
    return Route(f"{target.repository_id}:{target.number}:first-review", "review")


class _Mentions(HTMLParser):
    """Read actual GitHub user-mention links outside quoted or literal content."""

    excluded = {"blockquote", "code", "pre", "del", "s", "strike"}

    def __init__(self, login: str):
        super().__init__()
        self.login = login.lower()
        self.ignored = []
        self.found = False

    def handle_starttag(self, tag, attrs):
        if tag in self.excluded:
            self.ignored.append(tag)
        if tag != "a" or self.ignored:
            return
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        href = (attributes.get("href") or "").lower()
        if "user-mention" in classes and href in {
            f"/{self.login}",
            f"https://github.com/{self.login}",
        }:
            self.found = True

    def handle_endtag(self, tag):
        if self.ignored and tag == self.ignored[-1]:
            self.ignored.pop()


def follow_up(
    target: Target,
    comment: Comment,
    *,
    login: str,
    activated_at: datetime,
    authorized: bool,
    development_enabled: bool = False,
) -> Route | None:
    """Select a reply to a new, authorized mention of the verified deployer login."""
    if (
        not authorized
        or not target.open
        or not comment.human
        or comment.agent_receipt
        or comment.created_at < activated_at
        or comment.created_at != comment.updated_at
        or (comment.source == "inline-review" and target.kind != "pr")
    ):
        return None
    mentions = _Mentions(login)
    mentions.feed(comment.rendered)
    if not mentions.found:
        return None
    develop_command = rf"@{re.escape(login)}[ \t]+/codex[ \t]+develop"
    develop = re.fullmatch(develop_command, comment.body.strip(), flags=re.IGNORECASE)
    if develop and (not development_enabled or target.kind != "issue"):
        return None
    return Route(
        f"{target.repository_id}:{target.number}:{comment.source}:{comment.id}",
        "develop" if develop else "review",
    )

def timestamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("expected an explicit time zone")
    return stamp


def main() -> None:
    """Read one verified routing input from JSON on stdin."""
    payload = json.load(sys.stdin)
    target = Target(**payload["target"])
    if target.kind not in {"issue", "pr"}:
        raise ValueError("invalid target kind")
    activated_at = timestamp(payload["activated_at"])
    if payload["route"] == "first":
        first_at = payload["first_eligible_at"]
        route = first_review(
            target,
            activated_at=activated_at,
            first_eligible_at=timestamp(first_at) if first_at else None,
            authorized=payload["authorized"] is True,
            prior_first_review=payload["prior_first_review"] is not False,
        )
    elif payload["route"] == "mention":
        comment = dict(payload["comment"])
        if comment["source"] not in {"conversation", "inline-review"}:
            raise ValueError("invalid comment source")
        for field in ("created_at", "updated_at"):
            comment[field] = timestamp(comment[field])
        route = follow_up(
            target,
            Comment(**comment),
            login=payload["login"],
            activated_at=activated_at,
            authorized=payload["authorized"] is True,
            development_enabled=payload.get("development_enabled") is True,
        )
    else:
        raise ValueError("unknown route")
    print(json.dumps(None if route is None else asdict(route)))


if __name__ == "__main__":
    main()
