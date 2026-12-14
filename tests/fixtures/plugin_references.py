"""Check the canonical skill and its reference links in an extracted bundle."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tools.plugins.build_antigravity_plugin import MAX_SKILL_BODY_BYTES, _skill_body_bytes

MANAGED_ROUND_REFERENCE = "references/evidence-and-attribution.md"
MANAGED_ROUND_LINK = f"]({MANAGED_ROUND_REFERENCE}#for-managed-rounds)"
PROJECT_ROUTE = "Optimize an ordinary user project"
BENCHMARK_ROUTE = "Complete an optimization task benchmark"
DSH_REFERENCE = "references/dsh-remote.md"

# Source file, source heading, relative destination, and migrated text.
DSH_SECTIONS = (
    (
        "SKILL.md",
        "InferRSI",
        f"{DSH_REFERENCE}#cli-and-startup",
        """
In DSH remote mode, call `inferrsi_remote` with the tested
`remote.connectionId`, operation `cli` and CLI arguments in `args`. Verify
remote setup with `--version` and `--help`. `--plugin-info` is local-only.
""",
    ),
    (
        "references/comparison.md",
        "Preview and execute",
        "dsh-remote.md#running-scripts",
        """
In DSH,
use `inferrsi_remote` and the tested `remote.connectionId`. Operation `cli`
runs the bundled CLI in the selected remote repository. Operation `run_script`
runs the user-designated benchmark or quality script. For long calls, set
`maxMinutes` using the remaining budget.
""",
    ),
    (
        "SKILL.md",
        "Open the optimization dashboard",
        f"{DSH_REFERENCE}#dashboard-and-cleanup",
        """
In DSH call `inferrsi_remote` with operation `dashboard`, the tested
`remote.connectionId` and `path`. Use the returned Host loopback `url` in a
separate page. Forward the port through the authorized connection if needed.

DSH `close` also releases other active operations on that
connection. Keep it open during an authorized measurement.
""",
    ),
)


def _markdown_sections(text: str) -> dict[str, str]:
    parts = re.split(r"^#{1,6}[ \t]+(.+?)[ \t]*$", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def _heading_anchor(heading: str) -> str:
    return re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")


def assert_relative_links_resolve(skill: Path) -> None:
    root = skill.resolve()
    destination = r"<([^>\n]+)>|([^\s<>()]+(?:\([^()\s<>]*\)[^\s<>()]*)*)"
    for source in [skill / "SKILL.md", *sorted((skill / "references").glob("*.md"))]:
        markdown = source.read_text(encoding="utf-8")
        inline = re.findall(rf"\]\(\s*(?:{destination})(?=\s|\))", markdown)
        definitions = re.findall(
            rf"^ {{0,3}}\[[^\]\n]+\]:\s*(?:{destination})(?=\s|$)", markdown, re.M
        )
        for enclosed, bare in sorted(set(inline + definitions)):
            link = enclosed or bare
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (source.parent / unquote(url.path)).resolve() if url.path else source.resolve()
            assert target.is_relative_to(root) and target.is_file(), (
                f"Missing packaged link target in {source.relative_to(skill)}: {link}"
            )
            if url.fragment:
                headings = _markdown_sections(target.read_text(encoding="utf-8"))
                assert unquote(url.fragment) in map(_heading_anchor, headings), (
                    f"Missing packaged link anchor in {source.relative_to(skill)}: {link}"
                )


def _assert_dsh_section_map(skill: Path) -> None:
    reference = _markdown_sections((skill / DSH_REFERENCE).read_text(encoding="utf-8"))
    sections_by_anchor = {_heading_anchor(title): body for title, body in reference.items()}
    for source_file, heading, destination, expected in DSH_SECTIONS:
        source = _markdown_sections((skill / source_file).read_text(encoding="utf-8"))
        assert f"]({destination})" in source[heading], (
            f"Missing DSH link in {source_file}: {heading}"
        )
        target = sections_by_anchor[destination.split("#", 1)[1]]
        assert target.strip() == expected.strip(), f"Changed DSH guidance in {destination}"


def assert_packaged_skill_references(skill: Path) -> None:
    entry_file = skill / "SKILL.md"
    entry = entry_file.read_text(encoding="utf-8")
    assert _skill_body_bytes(entry_file) <= MAX_SKILL_BODY_BYTES
    assert_relative_links_resolve(skill)
    _assert_dsh_section_map(skill)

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
        assert (
            "When a Codex rollout captured searches, close that search archive after the round"
            in after_round
        ), route

    before_round = sections[BENCHMARK_ROUTE].split("with `session round`", 1)[0]
    assert (
        "In that condition, run any required frozen Find request and read the named card "
        "before submitting the first round" in before_round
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
