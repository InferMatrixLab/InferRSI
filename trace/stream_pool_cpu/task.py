"""Frozen inputs and source-only edits for the first scheduler example."""

import ast
import difflib
import json
import shutil
import tarfile
from pathlib import Path

from inferrsi.harness.manager.stream_pool.admission import require
from inferrsi.harness.records.artifact_primitives import sha256

HERE = Path(__file__).resolve().parent
FAULTS = {
    "chunk": ("early_output", "A", 1),
    "shared": ("block_alias", "B", 3),
    "cancel": ("output_after_cancel", "B", 1),
}


def load(path, frozen=None):
    """The task profile is a trust anchor, never a candidate-provided command."""
    raw = path.read_bytes()
    require(raw == (HERE / "profile.json").read_bytes(), "unexpected profile")
    profile = json.loads(raw)
    if frozen is not None:
        frozen.mkdir()
        (frozen / "model").mkdir()
        (frozen / "profile.json").write_bytes(raw)
    for name, expected in profile["files"].items():
        source = HERE / name
        if frozen is not None:
            target = frozen / ("model/config.json" if name == "cases/config.json" else source.name)
            target.write_bytes(source.read_bytes())
            source = target
        require(sha256(source) == expected, f"unexpected input {name}")
    for name, edit in profile["edits"].items():
        require(sha256(HERE / "patches" / f"{name}.patch") == edit["patch"], "patch mismatch")
    return profile


def scenarios(variant, spec):
    require(spec["max_num_active_seqs"] == spec["max_num_seqs"] == 1, "invalid capacity")
    rows = []
    for row in spec["cases"]:
        if variant in FAULTS and row["id"] != variant:
            continue
        case = {key: spec[key] for key in ("block_size", "capacity", "seed", "policy", "max_steps")}
        case.update(id=row["id"], trigger=row["trigger"], budget=row.get("budget", 64),
                    slots=row.get("slots", spec["max_num_seqs"]), requests={})
        if "first" in row:
            case["first"] = row["first"][int(variant != "original")]
        if "cancel" in row:
            case["cancel"] = row["cancel"]
        for key in row.get("only", "AB"):
            data = spec["requests"][key] | row.get(key, {})
            prefix = row.get("prefix", 0)
            data["prompt"] = [1] * prefix + [ord(key)] * (data.pop("length") - prefix)
            case["requests"][key] = data
        rows.append(case)
    return rows


def extract(archive, root, revision, expected_archive):
    """Materialize regular package files only, excluding links and cached bytecode."""
    require(sha256(archive) == expected_archive, "archive mismatch")
    prefix = "vllm-" + revision + "/"
    with tarfile.open(archive, "r:gz") as package:
        for item in package:
            if item.isfile() and item.name.startswith(prefix + "vllm/"):
                path = Path(item.name.removeprefix(prefix))
                require(".." not in path.parts and path.suffix != ".pyc", "unsafe source")
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with package.extractfile(item) as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target)


def unpack(archive, root, profile):
    extract(archive, root, profile["revision"], profile["archive"])
    for name, expected in profile["sources"].items():
        require(sha256(root / name) == expected, "unexpected upstream file")


def edit_source(root, profile, name):
    """Require an exact insertion at a single approved site without patch fuzz."""
    edit = profile["edits"][name]
    relative = edit["file"]
    path = root / relative
    require(sha256(path) == profile["sources"][relative], "unexpected source")
    patch = HERE / "patches" / f"{name}.patch"
    require(sha256(patch) == edit["patch"], "unexpected patch")
    lines = path.read_bytes().decode().splitlines(keepends=True)
    pos = edit["after"]
    added = [line[1:] for line in patch.read_text().splitlines(True)[3:] if line.startswith("+")]
    if name == "order":
        classes = [n for n in ast.parse("".join(lines)).body
                   if isinstance(n, ast.ClassDef) and n.name == "Request"]
        methods = [n for n in classes[0].body
                   if isinstance(n, ast.FunctionDef) and n.name == "__lt__"]
        allowed = [
            "        if self.num_prompt_tokens != other.num_prompt_tokens:\n",
            "            return self.num_prompt_tokens < other.num_prompt_tokens\n",
        ]
        require(len(classes) == len(methods) == 1 and added == allowed
                and methods[0].lineno <= pos < methods[0].end_lineno, "outside allowed comparison")
    updated = lines[:pos] + added + lines[pos:]
    expected = difflib.unified_diff(lines, updated, "a/" + relative, "b/" + relative, n=0)
    require("".join(expected).encode() == patch.read_bytes(), "inexact patch")
    path.write_bytes("".join(updated).encode())
    require(sha256(path) == edit["result"], "unexpected patched source")
