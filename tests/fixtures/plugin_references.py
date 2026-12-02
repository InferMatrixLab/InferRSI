"""Check the canonical skill and its reference links in an extracted bundle."""

import re
from pathlib import Path

from tools.build_antigravity_plugin import MAX_SKILL_BODY_BYTES, _skill_body_bytes

MANAGED_ROUND_REFERENCE = "references/evidence-and-attribution.md"
MANAGED_ROUND_LINK = f"]({MANAGED_ROUND_REFERENCE}#for-managed-rounds)"
PROJECT_ROUTE = "Optimize an ordinary user project"
BENCHMARK_ROUTE = "Complete an optimization task benchmark"


def assert_packaged_skill_references(skill: Path) -> None:
    entry_file = skill / "SKILL.md"
    entry = entry_file.read_text(encoding="utf-8")
    assert _skill_body_bytes(entry_file) <= MAX_SKILL_BODY_BYTES
    for relative in sorted(set(re.findall(r"\]\((references/[^)#\s]+)(?:#[^)\s]+)?\)", entry))):
        assert (skill / relative).is_file(), f"Missing packaged reference: {relative}"

    sections = {
        title: " ".join(body.split())
        for title, body in re.findall(r"^## ([^\n]+)\n(.*?)(?=^## |\Z)", entry, re.M | re.S)
    }
    for route in (PROJECT_ROUTE, BENCHMARK_ROUTE):
        before_link, link, after_link = sections[route].partition(MANAGED_ROUND_LINK)
        assert link, f"{route} must link to the managed-round section"
        assert "separate tool call before the first `find`" in before_link
        assert "frozen knowledge condition allows retrieval" in before_link
        _, submission, after_round = after_link.partition("with `session round`")
        assert submission, f"{route} must submit a round after the evidence link"
        assert "close the search archive after each round" in after_round, route

    before_round = sections[BENCHMARK_ROUTE].split("with `session round`", 1)[0]
    assert (
        "run its frozen Find request and read the named card before submitting the first round"
        in before_round
    )

    reference = (skill / MANAGED_ROUND_REFERENCE).read_text(encoding="utf-8")
    _, heading, managed_round = reference.partition("\n#### For managed rounds\n")
    assert heading, "The packaged evidence reference must resolve #for-managed-rounds"
    managed_round = managed_round.split("\n#### ", 1)[0]
    for instruction in (
        "`next_read_args`",
        "`reference.path`",
        "`session round --knowledge-ref`",
        "`[use REF | EXACT SOURCE EXCERPT]`",
        "`session status --session <dir> --round-receipt <round>`",
        "`evidence import-search`",
        "](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/dashboard.md"
        "#import-one-rounds-searches)",
    ):
        assert instruction in managed_round, f"Missing managed-round instruction: {instruction}"
