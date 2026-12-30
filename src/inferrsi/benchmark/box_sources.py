"""Locate Python modules in a sealed cumulative edit without executing the candidate.

The task's normal checkout, validation and independent scoring still run for every
attempt. A non-Python or unresolvable edit cannot use host-side module preparation.
"""

import ast
import hashlib
import json
import os
import re
import runpy
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _paths(patch):
    paths = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            match = re.fullmatch(r"diff --git a/([A-Za-z0-9_./-]+\.py) b/\1", line)
            if not match or any(p in ("", ".", "..", ".git") for p in match[1].split("/")):
                raise ValueError("Unsupported Python edit")
            paths.append(match[1])
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Expected distinct Python modules")
    return paths


def _staged(paths, before, after):
    result = []
    for name in paths:
        original, edited = before / name, after / name
        if (original.is_symlink() or edited.is_symlink()
                or not original.is_file() or not edited.is_file()
                or (original.stat().st_mode ^ edited.stat().st_mode) & 0o111):
            raise ValueError("Expected a regular Python file edit")
        old, new = original.read_bytes(), edited.read_bytes()
        if old == new:
            raise ValueError("No changed source")
        result.append({"name": name, "before": old.decode(), "after": new.decode()})
    return result


def _git(settings, paths, patch):
    spec = json.loads((ROOT / "task.json").read_bytes())
    if "baseline_vllm_ascend_commit" in settings:
        commit = settings["baseline_vllm_ascend_commit"]
        prefix = "vllm_ascend/"
    else:
        commit, prefix = spec["revision"], "vllm_omni/"
    if not re.fullmatch("[0-9a-f]{40}", commit) or any(not p.startswith(prefix) for p in paths):
        raise ValueError("Python edit is outside the pinned engine")
    # Never import a worktree or stage edits there. Resolve each blob at the
    # task's pinned commit, not the caller's HEAD, and apply in a scratch tree.
    with tempfile.TemporaryDirectory(prefix="box-preparation-") as work:
        base, edit = Path(work) / "before", Path(work) / "after"
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        for name in paths:
            blob = subprocess.run(
                ["git", "cat-file", "blob", f"{commit}:{name}"], cwd=settings["repo"],
                env=env, capture_output=True, check=True, timeout=30,
            ).stdout
            for root in (base, edit):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(blob)
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"], cwd=edit, input=patch.encode(),
            env={**env, "GIT_CEILING_DIRECTORIES": work},
            capture_output=True, check=True, timeout=30,
        )
        files = {p.relative_to(edit).as_posix() for p in edit.rglob("*") if not p.is_dir()}
        if files != set(paths) or any(p.is_symlink() for p in edit.rglob("*")):
            raise ValueError("Changed module set")
        return _staged(paths, base, edit)


def modules(candidate, settings):
    raw = candidate.read_bytes()
    if raw == (ROOT / "baseline.py").read_bytes():
        return []
    text = ast.literal_eval(raw.decode())
    if not isinstance(text, str) or not text.startswith("diff --git "):
        raise ValueError("Expected a cumulative Git patch literal")
    paths = _paths(text)
    if "repo" in settings:
        return _git(settings, paths, text)
    protocol = runpy.run_path(str(ROOT / "optimization.py"))
    if "args" in settings:
        base = Path(settings["args"]["baseline"])
        baseline = runpy.run_path(str(ROOT / "baseline.py"))
        if baseline["_digest"](protocol["_tree"](base / "vllm_gr")) != settings["source"]:
            raise ValueError("Changed OneRec reference")
        with protocol["patched_source"](base, protocol["read_patch"](candidate)) as staged:
            return _staged(paths, base, staged)
    base = Path(settings["snapshot"]) if "snapshot" in settings else ROOT
    with protocol["checkout"](candidate, settings) as (staged, _):
        return _staged(paths, base, staged)


def assess(directory, settings, execution):
    """Replay exactly the sealed edit in the isolated protocol child, without importing it."""
    path = directory / "candidate.py"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid source preparation candidate")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != execution["candidate_sha256"]:
        raise ValueError("Source preparation candidate changed")
    with tempfile.TemporaryDirectory(prefix="box-replay-") as work:
        candidate = Path(work) / "candidate.py"
        candidate.write_bytes(raw)
        return {"modules": [
            {"name": module["name"],
             "parent_sha256": hashlib.sha256(module["before"].encode()).hexdigest(),
             "candidate_sha256": hashlib.sha256(module["after"].encode()).hexdigest()}
            for module in modules(candidate, settings)
        ]}
