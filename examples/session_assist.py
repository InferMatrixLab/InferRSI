"""Opt-in Python client for the experimental Manager assistants (see session_assist.md)."""

import json
import subprocess
import sys

from inferrsi.harness.manager._session_assist import consult_session


def _cli(args):
    completed = subprocess.run(
        [sys.executable, "-m", "inferrsi", *args], check=True, capture_output=True,
        text=True, encoding="utf-8", timeout=60,
    )
    return json.loads(completed.stdout)


def research(session, question, *, provider=None):
    """Search the installed corpus once, then read one selected hit in the same session."""
    def find(root, query):
        return _cli(["find", "--session", str(root), "--no-external", "--limit", "5", "--", query])

    def read(args):
        if args[0] != "read":
            raise ValueError("Expected a scoped Read from Find")
        return _cli(args)

    return consult_session(session, question, provider=provider, find=find, read=read)


def analyze(session, question, measurement, *, provider=None):
    """Ask for a cited interpretation of one caller-supplied measurement summary."""
    return consult_session(session, question, provider=provider, measurement=measurement)
