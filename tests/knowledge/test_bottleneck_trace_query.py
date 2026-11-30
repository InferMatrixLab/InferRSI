"""Exercise the SQL delivered to readers, including missing evidence."""

import re
import sqlite3
from pathlib import Path

import pytest


REFERENCE = (
    Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
    / "playbooks/measurement/diagnose-inference-bottleneck/references/trace-evidence.md"
)


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        ((0, 100, 1), (100, 60, 25)),  # overlapping spans on both tracks
        ((30, 60, 1), (30, 30, 5)),    # clip at both window boundaries
        ((70, 90, 1), (20, 0, 0)),     # complete, with no host work
        ((0, 100, 0), (None, None, None)),  # missing coverage stays unknown
    ],
)
def test_exposed_host_time(window, expected):
    query, fixture = re.findall(r"```sql\n(.*?)\n```", REFERENCE.read_text(encoding="utf-8"), re.S)
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(fixture)
        connection.execute("DROP VIEW scope")
        connection.execute("CREATE TEMP TABLE scope(lo INTEGER, hi INTEGER, complete INTEGER)")
        connection.execute("INSERT INTO scope VALUES (?, ?, ?)", window)
        assert connection.execute(query).fetchone() == expected
    finally:
        connection.close()
