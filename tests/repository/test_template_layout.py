import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from tests.repository.test_architecture_anchors import _heading_ids
from tools.governance.audit_issue_labels import CAMPAIGN_FIELDS, EVALUATION_FIELDS

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_evidence_template_segments() -> None:
    base = REPO_ROOT / "trace" / "evidence" / "_template"
    for seg in ("plan", "results", "patch", "validator"):
        assert (base / seg / "README.md").is_file()


def test_issue_templates_declare_the_two_protocol_routes() -> None:
    scoped = (REPO_ROOT / ".github/ISSUE_TEMPLATE/scoped-task.md").read_text(encoding="utf-8")
    assert all(
        scoped.count(f"## {section}") == 1
        for section in ("Scope", "Design", "Evaluation", "Acceptance")
    )
    assert all(f"**{field}:**" in scoped for field in EVALUATION_FIELDS)
    assert "**Architecture anchor:**" in scoped

    campaign = (REPO_ROOT / ".github/ISSUE_TEMPLATE/campaign-acceptance.yml").read_text(
        encoding="utf-8"
    )
    assert all(field in campaign for field in CAMPAIGN_FIELDS)
    assert all(
        f"id: {field}" in campaign
        for field in (
            "campaign_id", "baseline_sha", "candidate_sha", "runspec", "criteria_source",
            "gates", "evidence_paths", "verdict",
        )
    )


def test_sias_readmes() -> None:
    pkg = REPO_ROOT / "src" / "inferrsi"
    # #498 removed the model and infra planes; harness keeps its README.
    assert (pkg / "harness" / "README.md").is_file()
    assert not (pkg / "model").exists() and not (pkg / "infra").exists()


def test_published_plugin_release_guide_link_resolves() -> None:
    # The bundled README in the released v0.3.0 Codex ZIP links to blob/main/docs/releases.md.
    assert (REPO_ROOT / "docs/releases.md").is_file()


def test_maintained_documentation_links_resolve() -> None:
    documents = [REPO_ROOT / "README.md", REPO_ROOT / "AGENTS.md"]
    documents += list((REPO_ROOT / "docs").rglob("*.md"))
    documents += list((REPO_ROOT / "src/inferrsi/knowledge/data/skill_library").rglob("*.md"))
    evidence = REPO_ROOT / "trace/evidence"
    documents += [REPO_ROOT / "trace/README.md", REPO_ROOT / "tests/README.md",
                  evidence / "README.md", evidence / "records/README.md"]
    documents.extend(sorted((evidence / "_template/plan").glob("*.md")))
    for document in documents:
        for target in re.findall(
            r"\[[^\]]*\]\(([^\s)]+)\)", document.read_text(encoding="utf-8")
        ):
            parsed = urlsplit(target)
            if parsed.scheme or not parsed.path:
                continue
            path = (document.parent / unquote(parsed.path)).resolve()
            assert path.exists(), f"{document.relative_to(REPO_ROOT)}: broken link {target}"

def test_frozen_archive_links_have_current_destinations():
    """Relocated READMEs keep their bytes. Each broken cross-tree link needs a live route."""
    trace = REPO_ROOT / "trace"
    archive = trace / "evidence"
    index = (trace / "README.md").read_text(encoding="utf-8")
    links = re.compile(r"\[[^\]]*\]\(([^\s)]+)\)")
    routes = {}
    for line in index.splitlines():
        pair = links.findall(line)
        if len(pair) == 2 and pair[0].startswith("evidence/"):
            routes.setdefault(trace / pair[0], set()).add(pair[1])

    for source in archive.rglob("*.md"):
        for link in links.findall(source.read_text(encoding="utf-8")):
            url = urlsplit(link)
            if url.scheme or url.netloc or not url.path:
                continue
            destination = (source.parent / unquote(url.path)).resolve()
            if destination.is_relative_to(archive) or destination.exists():
                continue
            # A repository-level target moved one level farther from this document.
            target = destination.relative_to(trace)
            if target.name == "realtime_venus_lifecycle.py":
                target = Path("tools/experiments") / target.name
            live = "../" + target.as_posix()
            if url.fragment:
                live += "#" + url.fragment
            assert live in routes.get(source, ()), f"{source.name}: missing route to {live}"
            assert (REPO_ROOT / target).is_file()
            if url.fragment:
                assert url.fragment in _heading_ids(REPO_ROOT / target)
