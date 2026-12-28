# SPDX-License-Identifier: Apache-2.0
"""OneRec session protocol. Candidates contain data, not evaluator Python code."""

import argparse
import ast
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ("model", "prompts", "catalog", "gr_config", "constraint_table")
SCOPE = "platforms/npu/"


class InvalidPatch(ValueError):
    """A deterministic failure before executing a candidate."""


def read_patch(candidate: Path) -> bytes:
    if candidate.is_symlink() or not candidate.is_file():
        raise InvalidPatch("invalid_candidate")
    raw = candidate.read_bytes()
    if raw == (ROOT / "baseline.py").read_bytes():
        return b""
    try:
        text = ast.literal_eval(raw.decode("utf-8"))
        if isinstance(text, str) and text.startswith("diff --git "):
            return text.encode("utf-8")
    except (ValueError, SyntaxError, RecursionError):
        pass
    raise InvalidPatch("invalid_patch_encoding")


def _tree(root):
    import hashlib

    files = {}
    if not (root / "__init__.py").is_file() or root.is_symlink():
        raise ValueError("Expected a vLLM-GR source tree")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlinks in the engine package are unsupported")
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(root).as_posix()] = (
                path.stat().st_mode & 0o111,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
    return files


@contextmanager
def patched_source(baseline: Path, patch: bytes):
    """Check patch scope before and after application to a disposable checkout."""
    before = _tree(baseline / "vllm_gr")
    with tempfile.TemporaryDirectory(prefix="onerec-") as work:
        root = Path(work).resolve()
        pkg = root / "vllm_gr"
        shutil.copytree(baseline / "vllm_gr", pkg, ignore=shutil.ignore_patterns("__pycache__"))
        if patch:
            for line in patch.splitlines():
                if line.startswith(b"diff --git "):
                    parts = line.split()
                    if (
                        len(parts) != 4
                        or not parts[2].startswith(b"a/vllm_gr/platforms/npu/")
                        or not parts[2].endswith(b".py")
                        or parts[3] != b"b/" + parts[2][2:]
                        or b".." in parts[2]
                        or b"\\" in parts[2]
                    ):
                        raise InvalidPatch("patch_scope_violation")
                if line.startswith(
                    (
                        b"old mode ",
                        b"new mode ",
                        b"deleted file mode ",
                        b"rename ",
                        b"copy ",
                        b"GIT binary patch",
                    )
                ):
                    raise InvalidPatch("unsupported_patch")
                if line.startswith(b"new file mode ") and line != b"new file mode 100644":
                    raise InvalidPatch("unsupported_mode")
            proc = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.autocrlf=false",
                    "apply",
                    "--no-index",
                    "--whitespace=nowarn",
                    "-",
                ],
                cwd=root,
                input=patch,
                capture_output=True,
                timeout=60,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": str(root.parent)},
            )
            if proc.returncode:
                raise InvalidPatch("patch_apply_failed")
            if set(root.iterdir()) != {pkg}:
                raise InvalidPatch("patch_scope_violation")
            try:
                after = _tree(pkg)
            except ValueError as exc:
                raise InvalidPatch("patch_scope_violation") from exc
            changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
            if not changed:
                raise InvalidPatch("empty_patch")
            for name in changed:
                if (
                    not name.startswith(SCOPE)
                    or not name.endswith(".py")
                    or name not in after
                    or after[name][0] != before.get(name, (0,))[0]
                ):
                    raise InvalidPatch("patch_scope_violation")
                try:
                    compile((pkg / name).read_bytes(), name, "exec")
                except (SyntaxError, ValueError) as exc:
                    raise InvalidPatch("patch_syntax_error") from exc
        yield root


def validate_arguments(arguments):
    """Pin source and input identities before any candidate is proposed."""
    import runpy

    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("baseline", *ASSETS):
        parser.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    for name in ("warmup", "samples", "pairs"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    parser.add_argument("--min-improvement-pct", type=float, required=True)
    args = parser.parse_args(arguments)
    for key, path in vars(args).items():
        if isinstance(path, Path):
            if not path.is_absolute():
                raise ValueError("Session paths must be absolute")
            setattr(args, key, str(path.resolve(strict=True)))
    if (
        args.warmup < 1
        or args.samples < 1
        or args.pairs < 2
        or not 0 <= args.min_improvement_pct < 100
        or not math.isfinite(args.timeout_seconds)
        or args.timeout_seconds <= 0
    ):
        raise ValueError("Invalid OneRec evaluation budget")
    api = runpy.run_path(str(ROOT / "baseline.py"))
    _, _, inputs = api["_inputs"](vars(args))
    return {
        "args": vars(args),
        "inputs": inputs,
        "source": api["_digest"](_tree(Path(args.baseline) / "vllm_gr")),
    }


def arguments(candidate, output, settings):
    return [
        "iterate",
        "--candidate",
        str(candidate),
        "--output-dir",
        str(output),
        "--settings",
        json.dumps(settings, allow_nan=False),
    ]


def _identity(candidate, settings):
    import hashlib

    from baseline import _digest

    baseline = Path(settings["args"]["baseline"])
    if _digest(_tree(baseline / "vllm_gr")) != settings["source"]:
        raise ValueError("Frozen baseline changed")
    patch = read_patch(candidate)
    return patch, {
        "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
    }


def run(candidate, output, settings, execute, evaluate):
    """Always use the standalone measurement path, including for the independent final."""
    from grader import atomic_write_json

    try:
        patch, identity = _identity(candidate, settings)
        args = argparse.Namespace(**settings["args"])
        args.baseline = Path(args.baseline)
        for field in ASSETS:
            setattr(args, field, Path(getattr(args, field)))
        with patched_source(args.baseline, patch) as args.candidate:
            evaluate(args, output, execute, identity=identity, expected_inputs=settings["inputs"])
    except InvalidPatch as exc:
        atomic_write_json(output / "rejection.json", {"reason": str(exc)})
        return 2
    return 0


def assess(directory, settings, execution):
    """Rebuild the candidate independently and regrade raw records, including A/A."""
    sys.path.insert(0, str(ROOT))
    try:
        return _replay(directory, settings, execution)
    finally:
        sys.path.pop(0)


def _replay(directory, settings, execution):
    from benchmark import prepare
    from grader import assess as grade
    from grader import read, require, sha256

    out = directory / "measurement"
    candidate = directory / "candidate.py"
    state = (execution.get("status"), execution.get("returncode"))

    def incomplete(reason):
        return dict(
            status="infrastructure_failure",
            verdict="INCONCLUSIVE",
            reason=reason,
            score=None,
            eligible=False,
        )

    if out.is_symlink() or any(p.is_symlink() for p in out.rglob("*")):
        return incomplete("linked_evidence")
    try:
        patch, identity = _identity(candidate, settings)
        args = argparse.Namespace(**settings["args"])
        base = Path(args.baseline)
        with patched_source(base, patch) as checkout:
            plan = prepare(
                args,
                {"baseline": base, "candidate": checkout},
                {k: getattr(args, k) for k in ASSETS},
            )
    except InvalidPatch as exc:
        path = out / "rejection.json"
        if state != ("failed", 2) or not path.is_file() or read(path) != {"reason": str(exc)}:
            return incomplete("unconfirmed_rejection")
        return dict(
            status="candidate_failure",
            verdict="FAIL",
            reason=str(exc),
            candidate_sha256=sha256(candidate),
            score=None,
            eligible=False,
            evidence_files={"measurement/rejection.json": sha256(path)},
        )
    if state != ("completed", 0):
        return incomplete("incomplete_execution")
    plan.update(identity)
    path = out / "plan.json"
    require(plan["inputs"] == settings["inputs"] and read(path) == plan, "Frozen plan changed")
    digest = sha256(path)
    data = grade(out, digest)
    files = [path]
    for folder in (out / "trials").iterdir():
        files.extend(
            folder / name for name in ("result.json", "execution.json", "observations.json.gz")
        )
    evidence = {p.relative_to(directory).as_posix(): sha256(p) for p in files}
    quality = data["quality_passed"]
    graph = data["graph_passed"]
    valid = quality and graph
    changed = bool(patch)
    accepted = valid and changed and data["verdict"] == "PASS"
    speedup = data.get("speedup") if changed else 1.0
    if not quality:
        reason = "quality_mismatch"
    elif not graph:
        reason = "graph_mismatch"
    elif not changed:
        reason = "no_change"
    else:
        reason = "target_reached" if accepted else "target_not_reached"
    return {
        **identity,
        "status": "completed" if valid else "candidate_failure",
        "verdict": "PASS" if accepted else "FAIL",
        "reason": reason,
        "eligible": accepted,
        "score": speedup if valid else None,
        "raw_speedup": data.get("speedup"),
        "quality_passed": quality,
        "graph_passed": graph,
        "plan_sha256": digest,
        "pair_reductions_pct": data.get("pair_reductions_pct"),
        "per_arm": data.get("per_arm"),
        "error": data.get("error"),
        "evidence_files": evidence,
    }
