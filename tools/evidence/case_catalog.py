"""Read tracked case declarations and the seven historical Inkling score summaries."""
import hashlib
import re
from collections import defaultdict
from pathlib import Path

from .evidence_archives import EVIDENCE_ROOT, parse_json, safe_name
from .optimization_records import number, public_id, regular

_FIELDS = {"schema_version", "case_id", "name", "kind", "entrypoint", "artifacts"}
_KINDS = ("protocol", "example", "diagnostic", "exploratory")
_INKLING = "inkling2_mini_mlx"
_SCORES = {
    f"rounds/r{n}/score-{phase}.json": (n, phase)
    for n in range(1, 5) for phase in ("evolve", "holdout") if n > 1 or phase == "evolve"
}
REVIEWED_SNAPSHOTS = {
    "hy4_flash_fp8_l20x_inferrsi_codex": (
        "cf71074a64f84b9b61e2927cc16859db890eacee0043b2029f6b88aa0165528f"
    ),
    "hy4_flash_fp8_l20x_inferrsi_gemini4_neon": (
        "ff9688c893af88be790ad54d3b3cce3bde77ab7d9d722c816c6c0508da77bab0"
    ),
}
_MAX_SNAPSHOT_BYTES = 256 * 1024


def _file(repo, relative):
    *parents, leaf = safe_name(relative).split("/")
    try:
        path = regular(Path(repo), directory=True)
        for part in parents:
            path = regular(path / part, directory=True)
        return regular(path / leaf)
    except OSError as exc:
        raise ValueError("Missing or unreadable case file") from exc


def _read(repo, relative):
    try:
        with _file(repo, relative).open("rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError("Oversized case metadata")
        return parse_json(data)
    except (OSError, RecursionError) as exc:
        raise ValueError("Unreadable case metadata") from exc


def _validate(doc, case_id):
    if (not isinstance(doc, dict) or doc.keys() != _FIELDS
            or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
            or doc["case_id"] != case_id or doc["kind"] not in _KINDS
            or not isinstance(doc["name"], str) or not doc["name"].isprintable()
            or not doc["name"].strip() or len(doc["name"]) > 120
            or not isinstance(doc["artifacts"], list)):
        raise ValueError("Invalid case declaration")
    names = ["case.json", doc["entrypoint"], *doc["artifacts"]]
    if len({safe_name(name).casefold() for name in names}) != len(names):
        raise ValueError("Duplicate case file")
    return names


def catalog(repo, tracked):
    """Enumerate only Git-tracked case directories. Never import their entry points."""
    directories = defaultdict(set)
    for path in tracked:
        if path.startswith(EVIDENCE_ROOT + "/"):
            continue  # The evidence inventory owns this subtree, including any case.json files.
        if path.startswith("trace/") and path.count("/") >= 2:
            _, case_id, name = safe_name(path).split("/", 2)
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", case_id):
                raise ValueError("Invalid case directory")
            directories[case_id].add(name)
    entries = []
    for case_id, names in sorted(directories.items()):
        prefix = f"trace/{case_id}"
        if "case.json" not in names:
            raise ValueError("Missing tracked case declaration")
        doc = _read(repo, prefix + "/case.json")
        for name in _validate(doc, case_id):
            if name not in names:
                raise ValueError("Untracked case file")
            _file(repo, prefix + "/" + name)
        entries.append({**doc, "path": prefix, "files": len(names)})
    return entries


def inkling(repo, entry):
    """Retain separate candidate/split observations without promoting historical labels."""
    root = f"trace/{_INKLING}"
    if (not isinstance(entry, dict) or entry.get("path") != root
            or entry.get("kind") != "exploratory"):
        raise ValueError("Expected the Inkling case")
    _validate({k: v for k, v in entry.items() if k not in ("path", "files")}, _INKLING)
    if set(entry["artifacts"]) != _SCORES.keys():
        raise ValueError("Expected the seven recorded Inkling score files")
    attempts = []
    for name, (n, phase) in _SCORES.items():
        doc = _read(repo, root + "/" + name)
        if not isinstance(doc, dict) or not isinstance(doc.get("cands"), dict) or not doc["cands"]:
            raise ValueError("Missing Inkling candidate scores")
        for candidate, row in doc["cands"].items():
            if (not isinstance(row, dict) or public_id(candidate) is None
                    or not re.fullmatch(r"[a-zA-Z0-9_-]+", candidate)):
                raise ValueError("Invalid Inkling candidate")
            attempt = {"candidate_id": candidate, "round": n, "phase": phase,
                       "status": "recorded", "ref": f"{name}#/cands/{candidate}",
                       "metrics": [], "quality_verdict": None}
            value = number(row.get("dec_med"))
            if value is not None and value >= 0:
                attempt["metrics"].append({"name": "decode", "value": value, "unit": "tok/s"})
            if row.get("verdict") in ("留", "差距<5%，不下结论", "keep"):
                attempt["declared_label"] = row["verdict"]
            attempts.append(attempt)
    return {"kind": "inkling", "name": entry["name"], "root": root, "verification": "exploratory",
            "verdict": None, "exclusion_reasons": ["exploratory_only", "split_not_independent"],
            "attempts": attempts, "controls": []}


def http_snapshot(repo, entry):
    """Allow only the reviewed, path-free example. Do not trust arbitrary result files."""
    if entry["case_id"] != "qwen_image_http" or entry["artifacts"] != ["case_trace.json"]:
        raise ValueError("Expected the Qwen HTTP snapshot")
    with _file(repo, "trace/qwen_image_http/case_trace.json").open("rb") as stream:
        raw = stream.read(65537)
    # Normalize checkout line endings without changing JSON content on Windows.
    raw = raw.replace(b"\r\n", b"\n")
    approved = "64462f693bfab3f2a9f65117e6fcc5c3a86e7bd5e34105f73982b34aac77abee"
    if hashlib.sha256(raw).hexdigest() != approved:
        raise ValueError("Unreviewed Qwen HTTP snapshot")
    return parse_json(raw)


def reviewed_snapshot(repo, entry):
    """Allow only hash-pinned, redacted Case Trace snapshots tracked under trace/."""
    case_id = entry["case_id"]
    approved = REVIEWED_SNAPSHOTS.get(case_id)
    if approved is None or entry["artifacts"] != ["case_trace.json"]:
        raise ValueError("Expected a reviewed Case Trace snapshot")
    with _file(repo, f"trace/{case_id}/case_trace.json").open("rb") as stream:
        raw = stream.read(_MAX_SNAPSHOT_BYTES + 1)
    if len(raw) > _MAX_SNAPSHOT_BYTES:
        raise ValueError("Oversized Case Trace snapshot")
    # Normalize checkout line endings without changing JSON content on Windows.
    raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != approved:
        raise ValueError("Unreviewed Case Trace snapshot")
    return parse_json(raw)
