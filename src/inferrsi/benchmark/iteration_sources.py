# SPDX-License-Identifier: Apache-2.0
"""Sealed Python source edits and offline replay for snapshot-driven task packages."""

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path


class InvalidPatch(ValueError):
    """A candidate-only error reproducible from immutable task inputs."""


def sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def files(root, *, source=False):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a regular directory")
    items = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Linked input or measurement evidence")
        rel = path.relative_to(root)
        if source and ("__pycache__" in rel.parts or path.suffix in (".pyc", ".pyo")):
            continue
        if not path.is_dir():
            items[rel.as_posix()] = sha(path)
    if not items:
        raise ValueError("Empty input or measurement directory")
    return items


def _read_patch(candidate, baseline):
    if sha(candidate) == sha(baseline):
        return b""
    try:
        value = ast.literal_eval(candidate.read_text(encoding="utf-8"))
        if isinstance(value, str) and value.startswith("diff --git "):
            return value.encode()
    except (SyntaxError, ValueError, RecursionError):
        pass
    raise InvalidPatch("invalid_patch_encoding")


def _apply(root, patch, editable):
    before = files(root)
    modes = {name: (root / name).stat().st_mode for name in before}
    for line in patch.splitlines():
        if line.startswith(b"diff --git "):
            fields = line.split()
            if (len(fields) != 4 or not fields[2].startswith(b"a/")
                    or fields[3] != b"b/" + fields[2][2:]
                    or not editable(os.fsdecode(fields[2][2:]))):
                raise InvalidPatch("patch_scope_violation")
    # Run outside the caller's Git checkout. Never allow the patch to escape this snapshot.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    result = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"], cwd=root, input=patch,
        env={**env, "GIT_CEILING_DIRECTORIES": str(root.parent)},
        capture_output=True, timeout=60,
    )
    if result.returncode:
        raise InvalidPatch("patch_apply_failed")
    try:
        after = files(root)
    except ValueError as error:
        raise InvalidPatch("patch_scope_violation") from error
    if before.keys() != after.keys() or any(
        (root / name).stat().st_mode != mode for name, mode in modes.items()
    ):
        raise InvalidPatch("patch_scope_violation")
    if before == after:
        raise InvalidPatch("empty_patch")
    for name in after:
        if before[name] == after[name]:
            continue
        if not editable(name):
            raise InvalidPatch("patch_scope_violation")
        try:
            compile((root / name).read_bytes(), name, "exec")
        except (ValueError, SyntaxError) as error:
            raise InvalidPatch("patch_syntax_error") from error


@contextmanager
def patched_source(candidate, baseline, inputs, editable):
    """Materialize and check a cumulative patch against the original source each time."""
    patch = _read_patch(candidate, baseline)
    with tempfile.TemporaryDirectory(prefix="iteration-") as work:
        root = Path(work).resolve()
        for name, path in inputs.items():
            if path.is_dir():
                shutil.copytree(path, root / name, symlinks=True,
                                ignore=shutil.ignore_patterns("__pycache__", "*.py[co]"))
            else:
                shutil.copy2(path, root / name, follow_symlinks=False)
        if patch:
            _apply(root, patch, editable)
        original = digest(files(root))
        identity = {"candidate_sha256": sha(candidate), "source_sha256": original,
                    "patch_sha256": hashlib.sha256(patch).hexdigest(), "changed": bool(patch)}
        yield root, identity
        if digest(files(root)) != original or sha(candidate) != identity["candidate_sha256"]:
            raise ValueError("Source changed during measurement")


def arguments(candidate, output, settings):
    return ["iterate", str(candidate), str(output), json.dumps(settings, allow_nan=False)]


def run(argv, checkout, measure):
    cli = argparse.ArgumentParser(description="Measure one sealed source candidate")
    cli.add_argument("candidate", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("settings", type=json.loads)
    args = cli.parse_args(argv)
    output = args.output
    output.mkdir(parents=True)
    try:
        with checkout(args.candidate, args.settings) as (source, identity):
            measure(source, output, args.settings)
    except InvalidPatch as error:
        (output / "rejection.json").write_text(json.dumps({"reason": str(error)}))
        return 2
    receipt = {**identity, "settings": digest(args.settings), "outputs": digest(files(output))}
    (output / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    return 0


def assess(directory, settings, execution, checkout, grade):
    """Rebuild source and score retained facts. Never import or run candidate code here."""
    candidate, output = directory / "candidate.py", directory / "measurement"
    evidence = files(output)
    status = execution.get("status"), execution.get("returncode")
    if type(status[1]) is not int:
        raise ValueError("Expected a recorded integer exit status")
    try:
        with checkout(candidate, settings) as (source, identity):
            if status != ("completed", 0):
                raise ValueError("Incomplete candidate measurement")
            receipt = json.loads((output / "receipt.json").read_bytes())
            samples = {k: v for k, v in evidence.items() if k != "receipt.json"}
            if receipt != {**identity, "settings": digest(settings), "outputs": digest(samples)}:
                raise ValueError("Candidate, measurement or frozen input mismatch")
            result = grade(source, output, settings, identity)
    except InvalidPatch as error:
        if (status != ("failed", 2) or set(evidence) != {"rejection.json"}
                or json.loads((output / "rejection.json").read_bytes()) != {"reason": str(error)}):
            raise ValueError("Unconfirmed candidate rejection") from error
        return {"status": "candidate_failure", "verdict": "FAIL", "reason": str(error),
                "score": None, "eligible": False, "quality_passed": None,
                "candidate_sha256": sha(candidate),
                "evidence_files": {"measurement/rejection.json": evidence["rejection.json"]}}
    return {**result, **identity, "evidence_files": {
        "measurement/" + key: value for key, value in evidence.items()
    }}
