"""Check one landed Record and route pair without granting or publishing either."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from inferrsi.knowledge.atomic.atom_parts import RECORD_LIBRARY, atom_source_span
from inferrsi.knowledge.atomic.json import member_spans
from tools.knowledge.git_read import check_git_version
from tools.knowledge.lifecycle_inputs import (
    GRANT,
    KNOWLEDGE,
    RECORDS,
    Tree,
    _ancestor,
    _git,
    compare,
    parse_json,
)
from tools.knowledge.lifecycle_records import Records
from tools.knowledge.lifecycle_release import frozen_refs
from tools.knowledge.plan_pins import REPOSITORY, plan

STAGING = "knowledge-candidates/"
ROUTER = "tasks/inference-task-router/"
ROUTES = ROUTER + "references/routes/"


def _digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _pair(main: Tree, landed: Tree) -> tuple[str, str]:
    """A dedicated squash adds exactly two inert files. Never infer a source from HEAD."""
    if not _ancestor(landed.revision, main.revision):
        raise ValueError("staged commit is outside the supplied main history")
    parents = _git("rev-list", "--parents", "-1", landed.revision).decode().split()[1:]
    if len(parents) != 1:
        raise ValueError("expected a single-parent staging commit")
    before = Tree.load(parents[0])
    paths = {p for p in landed.files if p.startswith(STAGING)}
    if (len(paths) != 2 or paths != set(compare(before, landed))
            or any(p in before.files for p in paths)):
        raise ValueError("stage only one new Record and one new route")
    if any(p.startswith(STAGING) or p == GRANT or p.startswith(KNOWLEDGE + "atoms/")
           for p in compare(landed, main)):
        raise ValueError("staging files, grant or source descriptors changed since landing")
    record, card = sorted(p.removeprefix(STAGING) for p in paths)
    if (not re.fullmatch(r"records/[A-Za-z0-9_.-]+\.json", record)
            or not re.fullmatch(re.escape(ROUTES) + r"[a-z0-9-]+\.json", card)):
        raise ValueError("expected a Record and a task-router card")
    return record, card


def _condition(raw: bytes, start: int, end: int) -> bool:
    """Match the full string, including when its contents contain escaped quotes."""
    member = member_spans(raw).get("/choose_when")
    if member is None:
        return False
    # The member starts at the key. The validated key "choose_when" contains no colon.
    value = raw[member.start:member.end].partition(b":")[2].lstrip()
    return (value[:1] == value[-1:] == b'"'
            and (start, end) == (member.end - len(value) + 1, member.end - 1))


def _check_pins(
    tree: Tree, originals: dict[str, bytes], card: str, candidate: bytes,
    pins: dict, excerpts: dict,
) -> dict:
    """Every rolling excerpt needs an explicit reviewed range, even if its bytes stayed put."""
    frozen = frozen_refs(tree)
    whole, spans, history = set(), {}, {}
    atoms = [p for p in tree.files if p.startswith(KNOWLEDGE + "atoms/") and p.endswith(".json")]
    for raw in tree.read(atoms).values():
        doc = parse_json(raw)
        metadata = doc["metadata"]
        ref = doc.get("authority", "package") + ":" + metadata["id"]
        if ref in frozen or metadata["atom"]["source_span"]["path"] not in originals:
            continue
        source, path, start, end = atom_source_span(metadata)
        body = originals[path]
        if (ref not in pins or source.get("type") != "git" or source.get("repo") != REPOSITORY
                or source.get("path") != path or source.get("sha256") != _digest(body)
                or not 0 <= start < end <= len(body)
                or metadata["atom"]["source_span"]["sha256"] != _digest(body[start:end])):
            raise ValueError(f"unverified published source for {ref}")
        commit = source["commit"]
        if commit not in history:
            history[commit] = Tree.load(commit)
            if not _ancestor(commit, tree.revision):
                raise ValueError(f"source outside published history for {ref}")
        if history[commit].read([path])[path] != body:
            raise ValueError(f"published bytes differ from their source for {ref}")
        if (start, end) == (0, len(body)) and metadata["atom"]["layer"] == "L3":
            whole.add(path)
            continue
        bounds = excerpts.get(ref)
        if (path != card or not isinstance(bounds, list) or len(bounds) != 2
                or any(type(n) is not int for n in bounds)
                or not 0 <= bounds[0] < bounds[1] <= len(candidate)
                or not _condition(body, start, end) or not _condition(candidate, *bounds)
                or candidate[bounds[0]:bounds[1]] != body[start:end]):
            raise ValueError(f"review the exact route excerpt for {ref}")
        spans[ref] = {"before": [start, end], "after": bounds, "sha256": _digest(body[start:end])}
    if whole != set(originals) or not spans or spans.keys() != excerpts.keys():
        raise ValueError("expected both released originals and all route excerpts")
    return spans


def check(main: str, landed: str, review: dict) -> tuple[dict, dict[str, bytes]]:
    """Return a receipt and checkout inputs. The caller supplies the trusted main revision."""
    check_git_version("Staged source review")
    active, staged = Tree.load(main), Tree.load(landed)
    record, route = _pair(active, staged)
    targets = {RECORD_LIBRARY + name: STAGING + name for name in (record, route)}
    if any(active.files.get(p) != staged.files.get(p) for p in targets):
        raise ValueError("active source changed since landing")
    old = active.read(targets)
    new = staged.read(targets.values())
    digests = {path: {"before": _digest(old[path]), "after": _digest(new[src])}
               for path, src in targets.items()}
    grant = parse_json(active.read([GRANT])[GRANT])
    if (not isinstance(review, dict) or set(review) != {"generation", "files", "excerpts"}
            or review["generation"] != grant["generation"] or review["files"] != digests
            or not isinstance(review["excerpts"], dict)
            or any(v["before"] == v["after"] for v in digests.values())):
        raise ValueError("review must bind the current generation and both file changes")
    card = RECORD_LIBRARY + route
    route_bytes = new[targets[card]]
    for raw in (old[card], route_bytes):
        value = parse_json(raw)
        if (not isinstance(value, dict) or value.get("task") != Path(route).stem
                or not isinstance(value.get("choose_when"), str)):
            raise ValueError("route identity mismatch")
    spans = _check_pins(active, old, card, route_bytes, grant["pins"], review["excerpts"])
    if any(plan(rev)["status"] != "empty" for rev in dict.fromkeys((landed, main))):
        raise ValueError("published pin plan must be empty")

    records = active.read(p for p in active.files if p.startswith(RECORDS))
    previous = Records.from_files(records)
    records[RECORD_LIBRARY + record] = new[STAGING + record]
    candidate = Records.from_files(records)
    if candidate.rows["package:" + Path(record).stem]["schema_version"] != 2:
        raise ValueError("staged Record must use schema v2")
    candidate.check_against(previous)
    receipt = {
        "main": main, "landed": landed, "published_generation": grant["generation"],
        "sources": {path: {"staged": src, **digests[path]} for path, src in targets.items()},
        "excerpts": spans, "changed_items": len(candidate.impact(previous)),
    }
    guide = active.read([RECORD_LIBRARY + ROUTER + "SKILL.md"])
    return receipt, {**records, **guide, card: route_bytes}


def _preview(parent: Path, files: dict[str, bytes]) -> Path:
    """Make a data-only checkout for explicit, standalone Find and Read."""
    parent = parent.resolve(strict=True)
    checkout = Path(_git("rev-parse", "--show-toplevel").decode().strip()).resolve()
    if parent.is_relative_to(checkout):
        raise ValueError("choose a preview parent outside the checkout")
    root = Path(mkdtemp(prefix="knowledge-preview-", dir=parent))
    try:
        for rel, raw in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        (root / "pyproject.toml").write_bytes(b'[project]\nname = "inferrsi"\n')
        (root / "src/inferrsi/__init__.py").touch()
    except BaseException:
        shutil.rmtree(root)
        raise
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, help="Verified main commit ID")
    parser.add_argument("--landed", required=True, help="Landed staging commit ID")
    parser.add_argument("--review", required=True, type=Path, help="Independent review JSON")
    parser.add_argument("--preview-parent", type=Path, help="Create a fresh local checkout here")
    args = parser.parse_args()
    try:
        receipt, files = check(args.main, args.landed, parse_json(args.review.read_bytes()))
        if args.preview_parent:
            receipt["checkout"] = str(_preview(args.preview_parent, files))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
