"""Triage one immutable proposal. A scope match is never proof of consent or acceptance."""

from __future__ import annotations

import re
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.evidence import optimization_records
from tools.knowledge.lifecycle_inputs import (
    INVENTORIES,
    RECORDS,
    Tree,
    compare,
    evidence_prefix,
    parse_json,
    safe_name,
)

_LINK = re.compile(
    r"https://github\.com/InferMatrixLab/InferRSI/(?:issues|pull)/[1-9]\d*"
    r"(?:#(?:issuecomment-|pullrequestreview-)[1-9]\d*)?"
)
_RAW = re.compile(
    r"\.(?:7z|bin|csv|gz|jsonl|log|ndjson|parquet|pkl|tar|tgz|trace|tsv|xlsx|xz|zip|zst)$"
    r"|(?:^|/)(?:artifacts|observations?|rollout|transcript|trials)\.json$", re.I,
)
_INSPECT = 512 * 1024
_TRACES = re.compile(
    rb'"(?:observation_id|trial_id|candidate_samples|baseline_samples|traceEvents)"\s*:'
    rb'|"type"\s*:\s*"(?:session_meta|event_msg|response_item|turn_context)"'
)


def _payloads(head: Tree, paths: set[str]) -> set[str]:
    """Advisory triage, including renamed archives and traces. Never unpack input."""
    candidates = [
        p for p in sorted(paths) if head.files[p].size <= _INSPECT
        and head.files[p].mode in ("100644", "100755")
    ]
    result = set()
    for start in range(0, len(candidates), 64):
        for path, raw in head.read(candidates[start:start + 64]).items():
            if (raw.startswith((b"PK\x03\x04", b"\x1f\x8b", b"7z\xbc\xaf", b"\x28\xb5\x2f\xfd",
                                b"\xfd7zXZ\x00", b"PAR1"))
                    or raw[257:262] == b"ustar"
                    or (raw.lstrip().startswith((b"{", b"[")) and _TRACES.search(raw))):
                result.add(path)
    return result


def _names(values) -> set[str]:
    if (not isinstance(values, list) or not values
            or not all(isinstance(s, str) and s.strip() == s and s for s in values)
            or len(set(values)) != len(values)):
        raise ValueError("expected a nonempty list of distinct identifiers")
    return set(values)


def _feedback(tree: Tree, root: str, files: set[str], bundle: str) -> set[str]:
    record_id = bundle.removeprefix("records/")
    names = ("record.json", *optimization_records.ALL_ARTIFACT_PATHS)
    allowed = {f"{root}/{name}" for name in names}
    if (not bundle.startswith("records/")
            or not re.fullmatch(optimization_records.RECORD_ID, record_id)
            or not files <= allowed
            or files != {p for p in tree.files if p.startswith(root + "/")}):
        raise ValueError("scope does not match exactly one feedback record")
    with TemporaryDirectory() as temporary:
        directory = Path(temporary) / record_id
        for path, raw in tree.read(files).items():
            target = directory / path.removeprefix(root + "/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        optimization_records.load_record(directory)
    return {record_id}


def _trials(tree: Tree, purpose: str, root: str, files: set[str], bundle: str) -> set[str]:
    if purpose == "feedback":
        return _feedback(tree, root, files, bundle)
    if "/" in bundle or bundle in ("records", "_template"):
        raise ValueError("expected one dedicated evidence bundle")
    if purpose == "attribution":
        rounds = []
        for path, raw in tree.read(files).items():
            match = re.fullmatch(r"search/round-([1-9]\d*)\.json", path.removeprefix(root + "/"))
            doc = parse_json(raw)
            trace = doc.get("trace") if isinstance(doc, dict) else None
            if (not match or not isinstance(doc, dict)
                    or type(doc.get("schema_version")) is not int or doc["schema_version"] != 2
                    or doc.get("campaign_id") != bundle
                    or type(doc.get("round")) is not int or str(doc["round"]) != match[1]
                    or (trace is not None and (not isinstance(trace, dict)
                        or set(trace) != {"archive", "lines"} or trace["archive"] is not True))):
                raise ValueError("only the approved round export may be included")
            rounds.append(match[1])
        return set(rounds)
    index = root + "/results/trials.jsonl"
    if purpose != "archive" or index not in files:
        raise ValueError("archive scope requires the trial index")
    rows = [parse_json(line) for line in tree.read([index])[index].splitlines()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("invalid trial index")
    for column in ("observation_id", "trial_id", "id"):
        if any(column in row for row in rows):
            return _names([row.get(column) for row in rows])
    # Some historical indexes have repeated attempt and result names but no row ID.
    if all(row.get("source_result") and row.get("attempt") for row in rows):
        return {f"results/trials.jsonl#L{i}" for i in range(1, len(rows) + 1)}
    raise ValueError("unknown trial index")


def _matches(
    fork: Tree, head: Tree, changed: set[str], decisions: dict | None, prefix: str,
) -> list[dict]:
    if decisions is None:
        return []
    if (not isinstance(decisions, dict) or set(decisions) != {"fork", "head", "scopes"}
            or decisions["fork"] != fork.revision or decisions["head"] != head.revision
            or not isinstance(decisions["scopes"], list)):
        raise ValueError("decisions must bind the exact proposal revisions")
    matched = set()
    for entry in decisions["scopes"]:
        if (not isinstance(entry, dict)
                or set(entry) != {"purpose", "decision", "object", "files", "trials"}
                or not isinstance(entry["decision"], str)
                or not _LINK.fullmatch(entry["decision"])):
            raise ValueError("expected a reviewable repository decision")
        root, files = safe_name(entry["object"]), _names(entry["files"])
        if (not root.startswith(prefix) or matched.intersection(files)
                or not files <= changed & head.files.keys()
                or not all(safe_name(p).startswith(root + "/")
                           and head.files[p].mode in ("100644", "100755") for p in files)):
            raise ValueError("exception does not match the submitted paths")
        trials = _trials(head, entry["purpose"], root, files, root.removeprefix(prefix))
        if trials != _names(entry["trials"]):
            raise ValueError("exception differs from the submitted trials")
        matched.update(files)
    return decisions["scopes"]


def proposal(fork: Tree, head: Tree, decisions: dict | None = None) -> dict:
    old, new = evidence_prefix(fork), evidence_prefix(head)
    delta = compare(fork, head)
    # Gate actual submissions, leaving unchanged legacy Records and seal-only work readable.
    authored = [p for p in delta if p.startswith(RECORDS) and p.endswith(".json")
                and p in head.files]
    if authored:
        from tools.knowledge.lifecycle_records import Records

        records = Records.load(head)
        for path in authored:
            row = records.rows["package:" + path.removeprefix(RECORDS).removesuffix(".json")]
            if row["schema_version"] != 2 or "scope_review" not in row:
                raise ValueError(f"{path}: new or modified Record requires scope_review")
    scopes = _matches(fork, head, set(delta), decisions, new)
    matched = {p for entry in scopes for p in entry["files"]}
    # Retain both sides of a relocation, even when every Git blob is identical.
    evidence = [p for p in delta if p.startswith((old, new))]
    payloads = _payloads(head, (head.files.keys() & delta.keys()) - set(evidence))
    known = {blob.oid for tree, prefix in ((fork, old), (head, new))
             for p, blob in tree.files.items() if p.startswith(prefix) and blob.size}
    review = {}
    for path in delta:
        if path in matched:
            continue
        reasons = []
        blob = head.files.get(path)
        if path in evidence:
            reasons.append("separate_authorization")
        elif path in INVENTORIES:
            reasons.append("managed_inventory")
        elif blob:
            if blob.oid in known:
                reasons.append("evidence_copy")
            if _RAW.search(path) or path in payloads:
                reasons.append("raw_material")
            if blob.size > _INSPECT or blob.mode not in ("100644", "100755"):
                reasons.append("inspect_payload")
        if reasons:
            review[path] = reasons
    return {
        "ordinary": not evidence and not review, "evidence_paths": evidence,
        "review": review, "scope_matches": scopes, "changes": delta,
    }
