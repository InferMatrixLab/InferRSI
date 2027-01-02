"""Inspect selected Issues and PRs without changing GitHub. See --help."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

if __package__:
    from .label_audit_evidence import (
        CAPACITY,
        ISSUE_COMMENT,
        REPO,
        Evidence,
        actor,
        own_text,
        record_time,
        text_version_time,
    )
    from .label_cutover import AREAS, LABELS, handoff_gaps, instant, merge_event, replay_pr_kind
else:  # Direct invocation: python tools/governance/audit_issue_labels.py
    from label_audit_evidence import (
        CAPACITY,
        ISSUE_COMMENT,
        REPO,
        Evidence,
        actor,
        own_text,
        record_time,
        text_version_time,
    )
    from label_cutover import AREAS, LABELS, handoff_gaps, instant, merge_event, replay_pr_kind

PROGRESS_KINDS = {"kind:task", "kind:rfc", "kind:acceptance", "kind:tracking"}
ISSUE_KINDS = {row["name"] for row in LABELS if row["group"] == "kind"}
# First rule introducing single Issue kind: PR #299's merged timeline event.
KIND_RULE_AT = "2026-11-01T13:13:59Z"
# Phase 1 PR #2124 merged this rule. Existing Issues remain on their accepted
# criteria unless their author records agreement to migrate.
METRIC_RULE_AT = "2027-01-02T03:48:56Z"
WORDS = {"proposed", "active", "blocked", "delivered", "done"}
ORDINARY_SECTIONS = ("Scope", "Design", "Evaluation", "Acceptance")
EVALUATION_FIELDS = (
    "Metric",
    "Baseline or comparator",
    "Target or pass rule",
    "Sampling and repetition",
    "Validation entry",
    "Evidence path",
)
CAMPAIGN_FIELDS = (
    "Campaign ID",
    "Pinned baseline SHA",
    "Pinned candidate SHA",
    "RunSpec snapshot",
    "Acceptance criteria source and derivation",
    "Gate checklist (frozen before runs)",
    "Evidence paths",
    "Verdict",
)
FIELD = re.compile(
    r"^[ \t]*(?:[-*] )?(?:\*\*)?(Current state|Decision needed|Next action):"
    r"(?:\*\*)?[ \t]*(.*?)[ \t]*$",
    re.I | re.M,
)
HEADING = re.compile(r"^(#{2,6})[ \t]+([^\n]+?)[ \t]*$", re.M)


def _contract_text(body: str) -> str:
    """Remove quoted/fenced material while retaining Markdown continuations."""
    lines = []
    fence = None
    for line in re.sub(r"<!--.*?-->", "", body or "", flags=re.S).splitlines():
        stripped = line.lstrip()
        if stripped.startswith(">"):
            continue
        marker = re.match(r"^(`{3,}|~{3,})", stripped)
        if marker:
            run = marker[1]
            if fence is None:
                fence = run
            elif run.startswith(fence) and not stripped[len(run) :].strip():
                fence = None
        elif fence is None:
            lines.append(line)
    return "\n".join(lines)


def _sections(body: str) -> dict[str, list[str]]:
    """Return visible Markdown section bodies keyed by their exact heading text."""
    text = _contract_text(body)
    matches = list(HEADING.finditer(text))
    sections: dict[str, list[str]] = {}
    for index, match in enumerate(matches):
        level = len(match[1])
        end = len(text)
        for following in matches[index + 1 :]:
            if len(following[1]) <= level:
                end = following.start()
                break
        title = match[2].strip()
        sections.setdefault(title, []).append(text[match.end() : end])
    return sections


def _field_values(section: str) -> dict[str, list[str]]:
    """Read compact bold fields while allowing a plain Markdown bullet."""
    values: dict[str, list[str]] = {}
    pattern = re.compile(
        r"^[ \t]*(?:[-*][ \t]+)?(?:\*\*)?([^:*\n]+?)(?:\*\*)?:[ \t]*(.*?)[ \t]*$"
    )
    current: str | None = None
    for line in section.splitlines():
        match = pattern.match(line)
        indented = line.startswith(("  ", "\t"))
        bullet = bool(re.match(r"^[ \t]*[-*][ \t]+", line))
        label = match[1].strip().lower() if match else ""
        named_subfield = label in {"reason", "substitute comparator", "why"}
        if match and (not indented or bullet or named_subfield):
            current = match[1].strip()
            values.setdefault(current, []).append(match[2].strip())
        elif current and indented and line.strip():
            values[current][-1] = f"{values[current][-1]} {line.strip()}".strip()
    return values


def _placeholder(value: str) -> bool:
    value = value.strip().strip("`*_ ")
    if not value or re.fullmatch(r"<[^>]+>", value):
        return True
    normalized = " ".join(value.lower().split())
    return normalized in {
        "...",
        "name, formula",
        "name, formula and unit",
        "current behavior,",
        (
            "current behavior, pinned revision, control case or reference fixture. "
            "if no baseline is available, state why and name the substitute comparator."
        ),
        "numeric threshold,",
        "numeric threshold, exact count, rate or binary rule",
        "cases/workload,",
        "cases/workload, sample count, repetitions and environment",
        "command, replay,",
        "command, replay, fixture or review artifact",
        "if no baseline is available",
        "if no baseline is available, state why and name the substitute comparator.",
        "tbd",
        "todo",
    } or "<campaign-id>" in normalized


def _ordinary_contract(body: str) -> tuple[list[str], list[str], list[str]]:
    sections = _sections(body)
    missing_sections = [name for name in ORDINARY_SECTIONS if len(sections.get(name, ())) != 1]
    evaluation = sections.get("Evaluation", [""])[0]
    fields = _field_values(evaluation)
    missing_fields = [
        name for name in EVALUATION_FIELDS
        if len(fields.get(name, ())) != 1 or _placeholder(fields[name][0])
    ]
    if len(fields.get("Baseline or comparator", ())) == 1:
        baseline = fields["Baseline or comparator"][0]
        if re.search(r"\bno baseline\b", baseline, re.I):
            fallback_text = re.sub(r"[*`_]", "", baseline + "\n" + evaluation)
            field_values = _field_values(evaluation)
            reason_values = [
                value for name, values in field_values.items()
                if "reason" in name.lower() or name.lower() in {"why", "because"}
                for value in values
            ]
            comparator_values = [
                value for name, values in field_values.items()
                if "substitute comparator" in name.lower()
                for value in values
            ]
            has_reason = any(not _placeholder(value) for value in reason_values)
            has_comparator = any(not _placeholder(value) for value in comparator_values)
            inline_reasons = re.findall(r"\bbecause\b[ \t:]*([^;\n]+)", fallback_text, re.I)
            inline_comparators = re.findall(
                r"substitute\s+comparator[ \t]*:[ \t]*([^;\n]+)",
                fallback_text,
                re.I,
            )
            has_reason = has_reason or any(not _placeholder(value) for value in inline_reasons)
            has_comparator = has_comparator or any(
                not _placeholder(value) for value in inline_comparators
            )
            if not has_reason or not has_comparator:
                missing_fields.append("Baseline fallback reason and substitute comparator")

    design = sections.get("Design", [""])[0]
    design_fields = _field_values(design)
    anchors = design_fields.get("Architecture anchor", [])
    anchor_issues: list[str] = []
    if len(anchors) != 1 or _placeholder(anchors[0]):
        anchor_issues.append("Architecture anchor must be `none` or A1–A9")
    else:
        value = anchors[0].strip().strip("`*_ ")
        value = re.sub(r"\[?(A[1-9])\]?\([^)]*\)", r"\1", value, flags=re.I)
        value = value.replace("`", "")
        if value.lower() == "none":
            match = None
        else:
            match = re.fullmatch(r"(A[1-9])(?:\s*(?:—|:|-)\s+|\s+)(.+)", value, re.I)
        if value.lower() != "none" and not match:
            anchor_issues.append("Architecture anchor must be `none` or A1–A9")
        elif match:
            reason = match[2].strip(" -—:")
            anchor_ids = re.findall(r"\bA\d+\b", value, re.I)
            if len(anchor_ids) != 1 or anchor_ids[0].upper() != match[1].upper():
                anchor_issues.append("Architecture anchor must name exactly one A1–A9")
            elif not reason or _placeholder(reason) or reason.lower() in {
                "reason", "with a reason", "tbd", "todo"
            }:
                anchor_issues.append("Named architecture anchors require a reason")
    return missing_sections, missing_fields, anchor_issues


def _campaign_contract(body: str) -> list[str]:
    sections = _sections(body)
    missing = []
    for name in CAMPAIGN_FIELDS:
        values = sections.get(name, [])
        if len(values) != 1 or not _campaign_value(name, values[0]):
            missing.append(name)
    return missing


def _campaign_value(name: str, value: str) -> bool:
    text = _contract_text(value or "").strip()
    if not text or _placeholder(text):
        return False
    if name == "Verdict":
        return text.strip("`*_ \n").upper() in {"PASS", "FAIL", "INCONCLUSIVE"}
    if name == "RunSpec snapshot":
        fields = dict(re.findall(r"(?m)^\s*([a-z]+):\s*(.*?)\s*$", text))
        required = ("repo", "revision", "backend", "device", "model", "scenario")
        return all(
            fields.get(key, "").strip()
            and fields[key].strip().lower() not in {"(candidate)", "candidate"}
            for key in required
        )
    if name == "Evidence paths":
        for segment in ("plan", "results", "patch", "validator"):
            match = re.search(rf"(?m)^[ \t]*{segment}:[ \t]*([^\s]+)", text)
            if not match or _placeholder(match[1]) or "<campaign-id>" in match[1]:
                return False
        return True
    if name in {"Campaign ID", "Pinned baseline SHA", "Pinned candidate SHA"}:
        return not re.fullmatch(r"<[^>]+>", text)
    return True


MIGRATION_CONSENT = re.compile(
    r"(?:\bi\s+(?:explicitly\s+)?(?:agree|consent|approve|accept)\w*\b"
    r"|我\s*(?:明确)?(?:同意|接受|批准))",
    re.I,
)
MIGRATION_MARKER = re.compile(
    r"(?:\b(?:migrat\w*|metric\s+block|four\s+sections)\b|迁移|指标块|四段|四节)",
    re.I,
)
MIGRATION_NEGATION = re.compile(
    r"(?:\b(?:do\s+not|don't|not|no|defer|uncertain|maybe)\b|不同意|不迁移|不要|无法|可能)",
    re.I,
)


def _migration_agreement_for_issue(body: str, issue_number: int) -> bool:
    """Require affirmative consent and a target matching this Issue."""
    normalized = re.sub(r"\s+", " ", own_text(body or "")).strip()
    for sentence in re.split(r"(?<=[.!?。！？])\s*", normalized):
        consent = MIGRATION_CONSENT.search(sentence)
        if not consent:
            continue
        if sentence.rstrip().endswith(("?", "？")):
            continue
        marker = MIGRATION_MARKER.search(sentence, consent.end())
        if not marker:
            continue
        clause = sentence[consent.end() : marker.end()]
        if MIGRATION_NEGATION.search(clause):
            continue
        target = re.search(
            r"(?:\b(?:migrat\w*|metric\s+block|four\s+sections)\b|迁移|指标块|四段|四节)"
            r"(?:\s+(?:of|for))?\s*"
            r"(?:this\s+issue|本\s*issue|本单|(?:\bissue\s*)?#\s*(\d+))",
            sentence[consent.end() :],
            re.I,
        )
        if target and (target[1] is None or int(target[1]) == issue_number):
            return True
    return False


def _metric_contract_applies(obj: dict, events: list[dict]) -> bool:
    created = obj.get("created_at")
    if created and instant(created) >= instant(METRIC_RULE_AT):
        return True
    author = (obj.get("user") or {}).get("login")
    if not author:
        return False
    author = author.lower()
    issue_number = int(obj.get("number", 0))
    return any(
        event.get("event") in {"commented", "comment"}
        and actor(event) == author
        and _migration_agreement_for_issue(event.get("body") or "", issue_number)
        for event in events
    )


def get_json(path: str) -> dict | list:
    command = ["gh", "api", "--method", "GET", path]
    response = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=90)
    if response.returncode:
        raise ValueError(f"GitHub GET {path}: {response.stderr.strip()}")
    return json.loads(response.stdout)


def paginated(path: str) -> list[dict]:
    rows = []
    page = 1
    while True:
        separator = "&" if "?" in path else "?"
        batch = get_json(f"{path}{separator}per_page=100&page={page}")
        rows.extend(batch)
        if len(batch) < 100:
            return rows
        page += 1


def progress_fields(body: str) -> dict:
    fields = {}
    for match in FIELD.finditer(own_text(body)):
        fields.setdefault(match[1].lower(), match[2])
    state = fields.get("current state", "").lstrip("`*").split()
    fields["word"] = re.split(r"[^a-z]", state[0].lower())[0] if state else ""
    return fields


def event_link(obj: dict, event: dict) -> str:
    return event.get("html_url") or f"{obj['html_url']}#event-{event['id']}"


def audit_object(
    obj: dict,
    events: list[dict],
    evidence: dict,
    snapshot: dict,
    cutover: dict | None,
    linked: dict | None = None,
) -> dict:
    """Evidence is a human interpretation of linked public records, never a write grant."""
    pr = "pull_request" in obj
    url = obj["html_url"]
    labels = sorted(v["name"] for v in obj["labels"])
    status = [v for v in labels if v.startswith("status:")]
    kinds = [v for v in labels if v.startswith("kind:")]
    result = {
        "number": obj["number"],
        "url": url,
        "type": "PR" if pr else "Issue",
        "labels": labels,
        "findings": [],
        "uninvited_standing_reviews": 0,
    }
    if pr:
        result["head"] = obj["head_sha"]

    def finding(code, detail, *, pending=False, add=(), remove=(), sources=()):
        result["findings"].append(
            {
                "code": code,
                "state": "pending" if pending else "advisory",
                "detail": detail,
                "add": list(add),
                "remove": list(remove),
                "sources": list(sources) or [url],
            }
        )

    proof = Evidence(obj, events, evidence, linked or {})
    source = proof.field
    for code, detail, pending, sources in proof.standing_reviews(pr):
        finding(code, detail, pending=pending, sources=sources)
        if code == "uninvited-standing-review":
            result["uninvited_standing_reviews"] += 1

    area_scope = source("area_scope")
    suggested = evidence.get("suggested_areas")
    valid_areas = isinstance(suggested, list) and all(
        isinstance(v, str) and v in AREAS for v in suggested
    )
    if area_scope and valid_areas and suggested:
        additions = sorted(set(suggested) - set(labels))
        if additions:
            finding(
                "area",
                "Cited responsibilities touched by this object.",
                add=additions,
                sources=[area_scope],
            )
    elif not any(v.startswith("area:") for v in labels):
        finding(
            "area", "Identify the changed responsibilities from the scope or diff.", pending=True
        )
    if pr:
        if status:
            finding("pr-status", "Use native PR progress.", remove=status)
        if cutover:
            report = replay_pr_kind(obj, events, snapshot, cutover)
            result["kind_history"] = report
            for gap in report["pending"]:
                finding("pr-kind-history", gap, pending=True, sources=[url, cutover["url"]])
            for addition in report["new_additions"]:
                finding(
                    "new-pr-kind",
                    f"Post-cutover addition of {addition['label']}.",
                    remove=[addition["label"]] if addition["label"] in kinds else [],
                    sources=[addition["url"], cutover["url"]],
                )
        elif kinds:
            finding(
                "pr-kind",
                "Historical kind observed; cutover evidence needed to date it.",
                pending=True,
            )
        return result

    if not kinds:
        selected = evidence.get("suggested_kind")
        if source("kind_choice") and selected in ISSUE_KINDS:
            finding(
                "issue-kind",
                "Creator's or delegate's cited purpose.",
                add=[selected],
                sources=[source("kind_choice")],
            )
        else:
            finding("issue-kind", "Creator or delegate selects the Issue's purpose.", pending=True)
    if len(kinds) > 1 and (len(kinds) > 2 or instant(obj["created_at"]) >= instant(KIND_RULE_AT)):
        finding(
            "issue-kind-count",
            "Resolve overlapping Issue kinds against the creator's purpose.",
            pending=True,
        )
    if len(status) > 1:
        finding("status-conflict", "Multiple scope decisions are displayed together.")
    proposed = "status:proposed" in status
    fields = progress_fields(obj.get("body") or "")
    word = fields["word"]
    closed = obj["state"] == "closed"
    if closed and set(kinds) & PROGRESS_KINDS and word in WORDS:
        finding(
            "closed-stale-progress",
            "Closed Issue retains progress text; report only and perform no write.",
        )
    if not closed and set(kinds) & PROGRESS_KINDS:
        if word not in WORDS or not fields.get("decision needed") or not fields.get("next action"):
            finding("progress-block", "Complete the three-line progress block.", pending=True)
        if word == "proposed" and not status:
            if source("open_question"):
                finding(
                    "open-decision",
                    "Named outstanding decision and owner.",
                    add=["status:proposed"],
                    sources=[source("open_question")],
                )
            else:
                finding(
                    "open-decision",
                    "Verify the open question and its decision owner.",
                    pending=True,
                )
        if "status:deferred" in status and word in WORDS - {"proposed"}:
            finding("deferred-progress", "A deferred decision uses proposed in the first line.")
        if word in {"active", "delivered"} and not source("scope_decision"):
            finding("accepted-scope", "Link the owner's accepted scope.", pending=True)
        if word in {"active", "delivered", "done"} and proposed:
            finding("progress-decision", "The progress word and undecided scope conflict.")
        if word == "delivered" and not source("delivery"):
            finding(
                "delivery",
                "Verify the agreed delivery artifacts and applicable merges.",
                pending=True,
            )
        if word == "blocked" and not source("blocker"):
            finding("blocker", "Verify the obstacle and who can unblock it.", pending=True)

    if not closed and kinds and _metric_contract_applies(obj, events):
        # Campaign acceptance keeps its pinned SHA, gate and verdict contract.
        # Every other newly created or explicitly migrated Issue uses the
        # compact four-section ordinary contract, including bug and docs kinds.
        if kinds == ["kind:acceptance"]:
            missing = _campaign_contract(obj.get("body") or "")
            if missing:
                finding(
                    "campaign-contract",
                    "Complete the Campaign fields: " + ", ".join(missing) + ".",
                    pending=True,
                )
        else:
            missing_sections, missing_fields, anchor_issues = _ordinary_contract(
                obj.get("body") or ""
            )
            if missing_sections:
                finding(
                    "ordinary-sections",
                    "Complete exactly one Scope, Design, Evaluation and Acceptance section.",
                    pending=True,
                )
            if missing_fields:
                finding(
                    "evaluation-metric-block",
                    "Complete the Evaluation metric fields: " + ", ".join(missing_fields) + ".",
                    pending=True,
                )
            if anchor_issues:
                finding("architecture-anchor", "; ".join(anchor_issues), pending=True)

    if proposed and closed:
        disposition = source("disposition")
        finding(
            "closed-proposed",
            "Check the recorded disposition and separate write authority.",
            pending=not disposition,
            remove=["status:proposed"] if disposition else [],
            sources=[url, disposition] if disposition else [url],
        )
    if proposed and not closed:
        decisions = [
            (source(key), target)
            for key, target in (
                ("whole_scope_acceptance", "status:accepted"),
                ("deferral", "status:deferred"),
            )
            if source(key)
        ]
        if len(decisions) > 1:
            finding(
                "scope-update",
                "Resolve which owner decision governs this scope.",
                pending=True,
                sources=[link for link, _ in decisions],
            )
        elif decisions:
            link, target = decisions[0]
            finding(
                "scope-update",
                "Recorded owner decision; verify write delegation separately.",
                add=[target],
                remove=["status:proposed"],
                sources=[link],
            )
            if not source("label_delegation"):
                finding(
                    "label-authority", "Verify the executor's applicable delegation.", pending=True
                )
    if any(v in status for v in ("status:accepted", "status:deferred")) and not source(
        "scope_decision"
    ):
        finding("status-decision", "Identify the applicable owner's decision.", pending=True)
    if closed or word == "done":
        cycles = [e for e in events if e.get("event") in {"reopened", "closed"}]
        last_open = next((e for e in reversed(cycles) if e["event"] == "reopened"), None)
        last_close = cycles[-1] if closed and cycles and cycles[-1]["event"] == "closed" else None

        reopened_at = record_time(last_open or {})
        closed_at = record_time(last_close or {})

        def current_cycle(record):
            created = record_time(record)
            if not created or (last_open and (not reopened_at or created <= reopened_at)):
                return False
            if closed:
                return bool(closed_at and text_version_time(record) < closed_at)
            return True

        def closure_proof(key):
            citation = evidence.get(key)
            entry = proof.proof(citation)
            if not entry or not current_cycle(entry[1]):
                return None
            if entry[0] not in proof.local and not current_cycle(proof.local[citation["via"]]):
                return None
            return entry

        links = []
        required = ["closure_summary", "goal_decision", "owner_authority"]
        role = evidence.get("closer_role")
        close_actor = actor(last_close or {})
        identity = closure_proof("closer_identity")
        if (
            role not in {"owner", "delegate"}
            or not close_actor
            or (evidence.get("closer_login") or "").lower() != close_actor
            or not identity
            or identity[2] not in own_text(identity[1].get("body") or "")
            or actor(identity[1]) != close_actor
            or not CAPACITY[role].search(identity[2])
            or (role == "owner" and CAPACITY["delegate"].search(identity[2]))
        ):
            role = None
        if role not in {"owner", "delegate"}:
            finding(
                "closure-identity",
                "Establish whether the actor was the owner or a delegate; "
                "a shared GitHub login is insufficient.",
                pending=True,
            )
        if role == "delegate":
            required.append("closure_delegation")
        for key in required:
            entry = closure_proof(key)
            if not entry:
                finding(key, f"Verify {key.replace('_', ' ')} for this open cycle.", pending=True)
            else:
                links.append(entry[0])
        result["closure"] = {
            "role": role,
            "sources": links,
            "close_event": event_link(obj, last_close) if last_close else None,
        }
    return result


def read_file(path: Path | None) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path else {}


def linked_comments(root, evidence, obj, events):
    """Read explicitly cited parent comments only when a local record references them."""
    local = {e["html_url"]: e for e in events if e.get("html_url")}
    local[obj["html_url"]] = obj
    refs = list(evidence.values())
    for item in evidence.get("standing_reviews", []):
        if isinstance(item, dict):
            refs.extend(item.values())
    linked = {}
    for item in refs:
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            continue
        url = item["url"]
        match = ISSUE_COMMENT.fullmatch(url)
        via = local.get(item.get("via")) or {}
        if match and url not in local and url not in linked and url in (via.get("body") or ""):
            record = get_json(f"{root}/issues/comments/{match[1]}")
            if record.get("html_url") == url:
                linked[url] = record
    return linked


def inspect(root, number, evidence, snapshot, cutover):
    path = f"{root}/issues/{number}"
    obj = get_json(path)
    if "pull_request" in obj:
        obj["head_sha"] = get_json(f"{root}/pulls/{number}")["head"]["sha"]
    events = paginated(f"{path}/timeline")
    linked = linked_comments(root, evidence, obj, events)
    after = get_json(path)
    if any(obj[k] != after[k] for k in ("updated_at", "body", "state", "labels")) or (
        "head_sha" in obj and get_json(f"{root}/pulls/{number}")["head"]["sha"] != obj["head_sha"]
    ):
        return {
            "number": number,
            "url": obj["html_url"],
            "pending": "Changed during inspection; retry.",
        }
    return audit_object(obj, events, evidence, snapshot, cutover, linked)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="*", help="Issue or PR numbers")
    parser.add_argument(
        "--recent-hours", type=int, help="inspect Issues and PRs updated in this window"
    )
    parser.add_argument(
        "--cutover-pr", type=int, help="the merged inspector PR; reads its actual merge event"
    )
    parser.add_argument("--snapshot", type=Path, help="original timestamp and per-object kind rows")
    parser.add_argument(
        "--evidence", type=Path, help="reviewed public evidence keyed by object number"
    )
    parser.add_argument("--handoff", type=Path, help="operator's freeze and dry-run record")
    args = parser.parse_args(argv)
    if bool(args.numbers) == (args.recent_hours is not None):
        parser.error("supply object numbers or one recent time window")
    if args.recent_hours is not None and args.recent_hours <= 0:
        parser.error("--recent-hours must be positive")
    if any(n <= 0 for n in args.numbers) or (args.cutover_pr is not None and args.cutover_pr <= 0):
        parser.error("use positive object numbers")
    if args.handoff and not args.cutover_pr:
        parser.error("--handoff needs --cutover-pr")
    root = f"repos/{REPO}"
    try:
        snapshot, evidence, cutover = read_file(args.snapshot), read_file(args.evidence), None
        if args.cutover_pr:
            pr = get_json(f"{root}/pulls/{args.cutover_pr}")
            if not pr["merged"] or pr["base"]["ref"] != "main":
                raise ValueError("the inspector PR must have merged into main")
            cutover = merge_event(
                paginated(f"{root}/issues/{args.cutover_pr}/timeline"),
                pr["merge_commit_sha"],
                pr["html_url"],
            )
        report = {"cutover": cutover, "objects": []}
        report["published_samples"] = {
            "original_2026_11_24": {"issues": 186, "prs": 323, "prs_with_kind": 176},
            "shanghai_30_complete_days": {"issues": 181, "prs": 319, "prs_with_kind": 184},
        }
        numbers = args.numbers
        if args.recent_hours:
            since = datetime.now(timezone.utc) - timedelta(hours=args.recent_hours)
            report["updated_since"] = since.isoformat()
            query = urlencode(
                {"state": "all", "since": since.isoformat(), "sort": "updated", "direction": "asc"}
            )
            numbers = [o["number"] for o in paginated(f"{root}/issues?{query}")]
        if args.handoff:
            report["handoff_pending"] = handoff_gaps(read_file(args.handoff), cutover)
        for number in dict.fromkeys(numbers):
            report["objects"].append(
                inspect(root, number, evidence.get(str(number), {}), snapshot, cutover)
            )
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(f"Could not complete read-only label inspection: {exc}", file=sys.stderr)
        return 1
    return 0  # Advisory findings can be nonempty.


if __name__ == "__main__":
    raise SystemExit(main())
