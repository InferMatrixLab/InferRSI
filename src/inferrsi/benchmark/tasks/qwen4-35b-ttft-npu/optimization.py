# SPDX-License-Identifier: Apache-2.0
"""Iterative evaluation protocol for Qwen4-35B-A3B 128K TTFT. No device imports."""

import argparse
import ast
import hashlib
import json
import math
import os
import re
import runpy
import statistics
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import NamedTuple

ALLOWED_SCOPE = "vllm_ascend/"
DISALLOWED_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a", ".egg-info")
CLEANUP_FAILURE_EXIT_CODE = 86
STATIC_FAILURE_REASONS = frozenset(
    {
        "invalid_patch_encoding",
        "patch_scope_violation",
        "patch_apply_failed",
        "patch_syntax_error",
    }
)
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class PatchScopeError(ValueError):
    pass


class PatchApplyError(ValueError):
    pass


class PatchSyntaxError(ValueError):
    pass


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_tree_hashes(root: Path, prefix: str = "") -> dict[str, str]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected regular directory: {root}")
    hashes: dict[str, str] = {}
    for current, dirs, files in os.walk(root):
        dirs.sort()
        for name in dirs:
            if (Path(current) / name).is_symlink():
                raise ValueError(f"Symbolic link not permitted: {Path(current) / name}")
        for name in sorted(files):
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected regular file: {path}")
            rel = path.relative_to(root).as_posix()
            key = f"{prefix}{rel}" if prefix else rel
            hashes[key] = sha_file(path)
    return hashes


def read_patch(path: Path, *, baseline_bytes: bytes | None = None) -> bytes:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Candidate must be a regular file")
    raw = path.read_bytes()
    if baseline_bytes is not None and raw == baseline_bytes:
        return b""
    try:
        patch = ast.literal_eval(raw.decode("utf-8"))
        if isinstance(patch, str) and (not patch or patch.startswith("diff --git ")):
            return patch.encode("utf-8")
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        pass
    raise ValueError("Expected a Git patch encoded as one string literal")


def candidate_failure_result(candidate: Path, reason: str) -> dict:
    return {
        "status": "candidate_failure",
        "verdict": "FAIL",
        "reason": reason,
        "candidate_sha256": sha_file(candidate),
        "eligible": False,
        "score": None,
    }


def _has_disallowed_path(rel: str) -> bool:
    parts = Path(rel).parts
    if any(part == ".." or part.endswith(".egg-info") for part in parts):
        return True
    return rel.endswith(DISALLOWED_SUFFIXES)


def checkout_and_patch(repo: Path, commit: str, patch: bytes, engine: Path) -> tuple[str, str]:
    if not _GIT_SHA_RE.fullmatch(commit):
        raise ValueError("Invalid pinned commit SHA")
    clone = subprocess.run(
        ["git", "clone", "-q", "--shared", "--no-checkout", "--", str(repo), str(engine)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if clone.returncode != 0:
        raise RuntimeError(f"git clone failed: {clone.stderr.strip()}")

    def git(*args: str, data: bytes | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=engine,
            input=data,
            capture_output=True,
            timeout=120,
            check=False,
        )

    co = git("checkout", "--quiet", "--detach", commit)
    if co.returncode != 0:
        raise RuntimeError(f"git checkout failed: {co.stderr.decode('utf-8', 'replace').strip()}")

    if patch:
        applied = git("apply", "--index", "--whitespace=nowarn", "-", data=patch)
        if applied.returncode != 0:
            detail = applied.stderr.decode("utf-8", "replace").strip()
            raise PatchApplyError(f"git apply failed: {detail}")
        raw_names = git("diff", "--cached", "--no-renames", "--name-only", "-z")
        if raw_names.returncode != 0:
            raise RuntimeError("git diff --cached failed")
        names = [os.fsdecode(item) for item in raw_names.stdout.split(b"\0") if item]
        if not names:
            raise PatchApplyError("Non-empty patch produced no staged file changes")
        for rel in names:
            if not rel.startswith(ALLOWED_SCOPE) or _has_disallowed_path(rel):
                raise PatchScopeError(f"Patch modifies path outside {ALLOWED_SCOPE}: {rel}")
        staged = git("diff", "--cached", "--no-renames", "--raw", "-z")
        if staged.returncode != 0:
            raise RuntimeError("git diff --cached --raw failed")
        tokens = staged.stdout.split(b"\0")
        idx = 0
        while idx + 1 < len(tokens):
            meta = os.fsdecode(tokens[idx])
            rel = os.fsdecode(tokens[idx + 1])
            idx += 2
            if not meta.startswith(":"):
                continue
            fields = meta[1:].split()
            if len(fields) >= 2 and ("120000" in fields[:2] or "160000" in fields[:2]):
                raise PatchScopeError(f"Symlinks and submodules are not permitted: {rel}")
        for rel in names:
            target = engine / rel
            if target.is_symlink():
                raise PatchScopeError(f"Symlinks are not permitted: {rel}")
            if target.is_file() and rel.endswith(".py"):
                try:
                    ast.parse(target.read_bytes(), filename=rel)
                except (SyntaxError, ValueError) as exc:
                    raise PatchSyntaxError(f"Python syntax error in {rel}: {exc}") from exc

    tree_proc = git("write-tree")
    status_proc = git("status", "--short")
    if tree_proc.returncode != 0 or status_proc.returncode != 0:
        raise RuntimeError("Failed to read git checkout state")
    tree = tree_proc.stdout.decode("utf-8").strip()
    status = status_proc.stdout.decode("utf-8").strip()
    if not _GIT_SHA_RE.fullmatch(tree):
        raise RuntimeError("Unexpected git write-tree output")
    if bool(patch) != bool(status):
        raise PatchApplyError("Checkout dirty status disagrees with submitted patch")
    return tree, status


def _is_skipped_build_part(part: str) -> bool:
    return part in {"..", "__pycache__"} or part.endswith((".pyc", ".pyo", ".egg-info"))


def _resolve_in_scope_build_file(entry: Path, scope_root: Path, rel: str) -> Path:
    if entry.is_symlink():
        try:
            target = entry.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Dangling symlink in staged prebuilt artifact: {rel}") from exc
        if not target.is_relative_to(scope_root) or not target.is_file():
            raise ValueError(f"Out-of-scope symlink in staged prebuilt artifact: {rel}")
        return target
    if not entry.is_file():
        raise ValueError(f"Unsupported staged prebuilt artifact entry: {rel}")
    return entry


def _hash_gitignored_build_artifacts(repo: Path) -> str:
    repo = Path(repo).resolve()
    scope_root = (repo / "vllm_ascend").resolve()
    proc = subprocess.run(
        ["git", "-C", str(repo), "status", "--ignored", "--porcelain", "-z", "--", "vllm_ascend"],
        capture_output=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git status --ignored failed: {proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    manifest: dict[str, str] = {}
    for raw_entry in proc.stdout.split(b"\0"):
        if not raw_entry.startswith(b"!! "):
            continue
        rel = os.fsdecode(raw_entry[3:]).rstrip("/")
        if not rel.startswith(ALLOWED_SCOPE):
            continue
        if any(_is_skipped_build_part(part) for part in Path(rel).parts):
            continue
        src = repo / rel
        if not (src.exists() or src.is_symlink()):
            continue
        if src.is_symlink():
            manifest[rel] = sha_file(_resolve_in_scope_build_file(src, scope_root, rel))
        elif src.is_dir():
            for current, dirs, files in os.walk(src, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not _is_skipped_build_part(d))
                cur_path = Path(current)
                for dname in dirs:
                    dpath = cur_path / dname
                    if dpath.is_symlink():
                        drel = dpath.relative_to(repo).as_posix()
                        raise ValueError(
                            f"Directory symlink not permitted in staged prebuilt artifacts: {drel}"
                        )
                for fname in sorted(files):
                    if _is_skipped_build_part(fname):
                        continue
                    fpath = cur_path / fname
                    frel = fpath.relative_to(repo).as_posix()
                    manifest[frel] = sha_file(
                        _resolve_in_scope_build_file(fpath, scope_root, frel)
                    )
        elif src.is_file():
            manifest[rel] = sha_file(src)
    return sha_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _validate_patch_offline(repo: Path, commit: str, patch: bytes) -> tuple[str, str]:
    with tempfile.TemporaryDirectory(prefix="inferrsi-ttft-patch-") as tmp:
        return checkout_and_patch(repo, commit, patch, Path(tmp) / "engine")


def _positive(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _run_benchmark_cli(args: list[str], *, timeout: float = 60.0) -> tuple[int, dict, str]:
    entry = Path(__file__).resolve().with_name("benchmark.py")
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(entry), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )
    payload: dict = {}
    if proc.stdout.strip():
        payload = json.loads(proc.stdout)
    return proc.returncode, payload, proc.stderr.strip()


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", required=True, type=Path)
    cli.add_argument("--repo", required=True, type=Path)
    cli.add_argument("--model-path", required=True, type=Path)
    cli.add_argument("--reference-trial", required=True, type=Path)
    cli.add_argument("--reference-identity", required=True, type=Path)
    cli.add_argument("--host", default="127.0.0.1")
    cli.add_argument("--port", type=int, default=0)
    cli.add_argument("--tokenizer-path", type=Path, default=None)
    cli.add_argument("--max-model-len", type=int, default=None)
    cli.add_argument("--extra-serve-arg", action="append", default=[])
    cli.add_argument("--ready-timeout-seconds", type=float, default=1800.0)
    cli.add_argument("--collect-timeout-seconds", type=float, default=600.0)
    return cli


def validate_arguments(arguments: list[str]) -> dict:
    args = parser().parse_args(arguments)
    prepared = args.prepared.resolve(strict=True)
    repo = args.repo.resolve(strict=True)
    model_path = args.model_path.resolve(strict=True)
    ref_trial = args.reference_trial.resolve(strict=True)
    ref_identity = args.reference_identity.resolve(strict=True)
    tokenizer_path = args.tokenizer_path.resolve(strict=True) if args.tokenizer_path else None

    if not prepared.is_dir() or prepared.is_symlink():
        raise ValueError("--prepared must be a regular directory")
    if not repo.is_dir():
        raise ValueError("--repo must be an existing vllm-ascend git repository directory")
    if not model_path.is_dir():
        raise ValueError("--model-path must be an existing local checkpoint directory")
    if not ref_trial.is_dir() or ref_trial.is_symlink():
        raise ValueError("--reference-trial must be a regular directory")
    if not ref_identity.is_file() or ref_identity.is_symlink():
        raise ValueError("--reference-identity must be a regular file")
    if tokenizer_path is not None and not tokenizer_path.is_dir():
        raise ValueError("--tokenizer-path must be a directory")
    if args.port != 0 and not (1 <= args.port <= 65535):
        raise ValueError("--port must be 0 or in 1..65535")
    if not _positive(args.ready_timeout_seconds) or not _positive(args.collect_timeout_seconds):
        raise ValueError("Timeout settings must be positive finite numbers")

    task_dir = Path(__file__).resolve().parent
    for name in (
        "task.json",
        "workload.jsonl",
        "baseline.py",
        "model-assets.json",
        "sources.json",
        "TASK.md",
        "LICENSE",
        "benchmark.py",
        "optimization.py",
    ):
        if sha_file(prepared / name) != sha_file(task_dir / name):
            raise ValueError(f"Prepared {name} does not match the packaged task bundle")

    prepared_files = _collect_tree_hashes(prepared)
    policy = json.loads((prepared / "policy.json").read_bytes())
    commit = policy["baseline_vllm_ascend_commit"]

    rev = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if rev.returncode != 0 or rev.stdout.strip() != commit:
        raise ValueError(f"--repo does not contain pinned commit {commit}")

    manifest = json.loads((prepared / "model-assets.json").read_bytes())
    for entry in manifest["files"]:
        asset = model_path / entry["path"]
        if not asset.is_file() or asset.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing or wrong-size local model asset: {entry['path']}")

    rc, verified, stderr = _run_benchmark_cli(
        [
            "verify-baseline",
            "--prepared",
            str(prepared),
            "--trial",
            str(ref_trial),
            "--identity",
            str(ref_identity),
        ]
    )
    if rc != 0 or verified.get("status") != "verified":
        detail = verified.get("reason") or stderr or "baseline verification failed"
        raise ValueError(f"Invalid baseline reference: {detail}")

    if (
        args.max_model_len is not None
        and args.max_model_len != verified.get("resolved_max_model_len")
    ):
        raise ValueError("--max-model-len must match the verified baseline identity")

    staged_artifacts_sha = _hash_gitignored_build_artifacts(repo)
    reference_files = {
        "baseline-identity.json": sha_file(ref_identity),
        **_collect_tree_hashes(ref_trial, prefix="baseline/"),
    }
    return {
        "task_id": policy["task_id"],
        **({"box_ineligible_reason": "prepare an a2-box baseline with standard serving flags"}
           if (policy["profile"] != "a2-box" or args.extra_serve_arg or args.port
               or args.host != "127.0.0.1" or policy["max_cached_prefix_tokens"] != 0)
           else {"box_profile": "ttft-first-token-v1"}),
        "baseline_vllm_ascend_commit": commit,
        "prepared": str(prepared),
        "repo": str(repo),
        "model_path": str(model_path),
        "reference_trial": str(ref_trial),
        "reference_identity": str(ref_identity),
        "host": args.host,
        "port": args.port,
        "tokenizer_path": str(tokenizer_path) if tokenizer_path is not None else None,
        "max_model_len": args.max_model_len,
        "extra_serve_args": list(args.extra_serve_arg),
        "ready_timeout_seconds": float(args.ready_timeout_seconds),
        "collect_timeout_seconds": float(args.collect_timeout_seconds),
        "prepared_files": prepared_files,
        "reference_files": reference_files,
        "staged_artifacts_sha256": staged_artifacts_sha,
    }


def arguments(candidate: Path, output: Path, settings: dict) -> list[str]:
    argv = [
        "evaluate",
        "--candidate",
        str(candidate),
        "--output-dir",
        str(output),
        "--prepared",
        settings["prepared"],
        "--repo",
        settings["repo"],
        "--model-path",
        settings["model_path"],
        "--reference-trial",
        settings["reference_trial"],
        "--reference-identity",
        settings["reference_identity"],
        "--host",
        settings["host"],
        "--port",
        str(settings["port"]),
        "--ready-timeout-seconds",
        str(settings["ready_timeout_seconds"]),
        "--collect-timeout-seconds",
        str(settings["collect_timeout_seconds"]),
    ]
    if settings.get("tokenizer_path"):
        argv.extend(["--tokenizer-path", settings["tokenizer_path"]])
    if settings.get("max_model_len") is not None:
        argv.extend(["--max-model-len", str(settings["max_model_len"])])
    for extra in settings.get("extra_serve_args", []):
        argv.append(f"--extra-serve-arg={extra}")
    return argv


def _quality_passed(assess_report: dict, policy: dict) -> bool:
    gates = policy["gates"]
    cases = assess_report.get("cases")
    if (
        assess_report.get("verdict") not in {"PASS", "FAIL"}
        or not isinstance(cases, list)
        or len(cases) != len(policy["concurrencies"])
    ):
        return False
    for case in cases:
        bm = case["baseline"]
        cm = case["candidate"]
        if cm["needle_recall"] < gates["min_needle_recall"]:
            return False
        tpot_limit = bm["tpot_median_ms"] * (1.0 + gates["max_tpot_regression_pct"] / 100.0)
        # Keep replay in sync with benchmark.py:_exceeds_tpot_limit.
        tpot = cm["tpot_median_ms"]
        if not _positive(tpot) or (
            tpot > tpot_limit and not math.isclose(tpot, tpot_limit, rel_tol=1e-12)
        ):
            return False
    return True


def build_iterative_result(
    *,
    policy: dict,
    assess_report: dict,
    candidate: Path,
    patch: bytes,
    checkout_tree: str,
) -> dict:
    if assess_report.get("verdict") not in {"PASS", "FAIL"}:
        raise ValueError(
            "Offline assessment returned INCONCLUSIVE: "
            + "; ".join(assess_report.get("reasons") or ["unknown error"])
        )
    cases = assess_report["cases"]
    if not cases or len(cases) != len(policy["concurrencies"]):
        raise ValueError("Incomplete concurrency cases in offline assessment")
    raw_speedup = math.exp(
        statistics.mean(math.log(float(c["observed_speedup"])) for c in cases)
    )
    if not _positive(raw_speedup):
        raise ValueError("Non-positive observed speedup")
    quality_ok = _quality_passed(assess_report, policy)
    changed = bool(patch)
    speedup = raw_speedup if changed else 1.0
    target_met = bool(quality_ok and changed and assess_report["verdict"] == "PASS")
    return {
        "schema_version": 1,
        "task_id": policy["task_id"],
        "policy_sha256": assess_report["policy_sha256"],
        "baseline_vllm_ascend_commit": policy["baseline_vllm_ascend_commit"],
        "candidate_sha256": sha_file(candidate),
        "patch_sha256": sha_bytes(patch),
        "checkout_tree": checkout_tree,
        "raw_speedup": raw_speedup,
        "speedup": speedup,
        "quality_passed": quality_ok,
        "target_met": target_met,
        "verdict": "PASS" if target_met else "FAIL",
        "assess_verdict": assess_report["verdict"],
        "assess_reasons": list(assess_report["reasons"]),
        "cases": cases,
    }


def _check_inputs(output: Path, candidate: Path, settings: dict) -> bytes:
    observed_ref = {
        "baseline-identity.json": sha_file(output / "baseline-identity.json"),
        **_collect_tree_hashes(output / "baseline", prefix="baseline/"),
    }
    if observed_ref != settings["reference_files"]:
        raise ValueError("Baseline reference changed after freeze")
    baseline_bytes = (Path(settings["prepared"]) / "baseline.py").read_bytes()
    patch = read_patch(candidate, baseline_bytes=baseline_bytes)
    if (output / "engine.patch").read_bytes() != patch:
        raise ValueError("Recorded engine.patch disagrees with submitted candidate")
    return patch


def _verify_graph_workers(evidence, pids):
    """Bind each mutation, all-rank check and graph recapture to the serving workers."""
    shapes = {}
    for stage in ("install", "evaluation_reset", "check", "uninstall", "idle_reset"):
        event = evidence[stage]
        phase = "observed" if stage == "check" else "committed"
        participants = event["details"]["participants"]
        if (event["code"] != "ok" or event["phase"] != phase or not event["transaction_id"]
                or set(participants) != {f"workers/rank{rank}" for rank in pids}):
            raise ValueError("Box patch transaction or worker group did not settle")
        for rank, pid in pids.items():
            worker = participants[f"workers/rank{rank}"]
            if (worker["rank"] != rank or worker["pid"] != pid or worker["code"] != "ok"
                    or worker["phase"] != phase
                    or any(worker[k] != event[k] for k in ("operation_id", "transaction_id"))
                    or any(worker[k] != event["identity"][k]
                           for k in ("instance_id", "generation", "activation_id"))):
                raise ValueError("Box participant differs from the serving worker or operation")
            if stage not in ("install", "uninstall"):
                continue
            graphs = worker["graphs"]
            buckets = {"target": graphs, **graphs["managed_graphs"]}
            if (worker["abstain"] is not False
                    or worker["source_hashes"] != event["details"]["source_hashes"]
                    or graphs["release_old"] is not True or graphs["freed_graphs_count"] <= 0
                    or set(buckets) != {"target", "speculator_prefill", "speculator_decode"}
                    or any(not g["captured_sizes"] or g["eager_sizes"] for g in buckets.values())):
                raise ValueError("Incomplete target or MTP graph recapture")
            for name, group in buckets.items():
                sizes = group["captured_sizes"]
                if shapes.setdefault(name, sizes) != sizes:
                    raise ValueError("Inconsistent graph sizes across workers or rollback")


def _has_valid_captured_replays(chk_row, inst_row) -> bool:
    buckets = chk_row.get("replay_buckets") if isinstance(chk_row, dict) else None
    graphs = inst_row.get("graphs") if isinstance(inst_row, dict) else None
    captured_sizes = graphs.get("captured_sizes") if isinstance(graphs, dict) else None
    if (
        not isinstance(buckets, dict)
        or not buckets
        or not isinstance(captured_sizes, list)
        or not captured_sizes
        or any(type(size) is not int or size <= 0 for size in captured_sizes)
    ):
        return False
    allowed = {str(size) for size in captured_sizes}
    return all(
        isinstance(bucket, str)
        and bucket in allowed
        and type(count) is int
        and count > 0
        for bucket, count in buckets.items()
    )


def _rank_witness_zero(chk_row, key: str) -> bool:
    if not isinstance(chk_row, dict):
        return False
    rank_witnesses = chk_row.get("witnesses")
    if not isinstance(rank_witnesses, dict) or key not in rank_witnesses:
        return False
    count = rank_witnesses[key]
    return type(count) is int and count == 0


def _ttft_target_witness_proved(key: str, witness, evidence: dict, pids: dict[int, int]) -> bool:
    if not isinstance(witness, dict):
        return False
    expected = sorted(pids)
    if (
        witness.get("hit") is True
        and witness.get("policy_satisfied") is True
        and witness.get("ranks_hit") == expected
        and witness.get("expected_ranks") == expected
    ):
        return True
    if (
        witness.get("hit") is not False
        or type(witness.get("calls")) is not int
        or witness["calls"] != 0
        or witness.get("ranks_hit") != []
        or witness.get("expected_ranks") != expected
        or witness.get("witness_uneven", False) is not False
    ):
        return False
    install_parts = ((evidence.get("install") or {}).get("details") or {}).get("participants")
    check_parts = ((evidence.get("check") or {}).get("details") or {}).get("participants")
    if not isinstance(install_parts, dict) or not isinstance(check_parts, dict) or not expected:
        return False
    is_triton = "compiled_cache_entries" in witness or "triton_launches" in witness
    if is_triton and not (
        type(witness.get("compiled_cache_entries")) is int
        and witness["compiled_cache_entries"] > 0
    ):
        return False
    for rank in expected:
        label = f"workers/rank{rank}"
        inst_row = install_parts.get(label)
        chk_row = check_parts.get(label)
        if not isinstance(inst_row, dict) or not isinstance(chk_row, dict):
            return False
        graphs = inst_row.get("graphs")
        recorded = graphs.get("recorded_capture_calls") if isinstance(graphs, dict) else None
        if not (
            isinstance(recorded, dict)
            and type(recorded.get(key)) is int
            and recorded[key] > 0
            and _has_valid_captured_replays(chk_row, inst_row)
            and _rank_witness_zero(chk_row, key)
        ):
            return False
        graph_triton = graphs.get("triton") if isinstance(graphs, dict) else None
        top_triton = inst_row.get("triton")
        chk_triton = chk_row.get("triton_witnesses")
        rank_triton = (
            is_triton
            or (isinstance(top_triton, dict) and key in top_triton)
            or (isinstance(graph_triton, dict) and key in graph_triton)
            or (isinstance(chk_triton, dict) and key in chk_triton)
        )
        if rank_triton:
            g_entry = graph_triton.get(key) if isinstance(graph_triton, dict) else None
            c_entry = chk_triton.get(key) if isinstance(chk_triton, dict) else None
            if not (
                isinstance(g_entry, dict)
                and type(g_entry.get("triton_launches")) is int
                and g_entry["triton_launches"] > 0
                and type(g_entry.get("compiled_cache_entries")) is int
                and g_entry["compiled_cache_entries"] > 0
                and isinstance(c_entry, dict)
                and type(c_entry.get("compiled_cache_entries")) is int
                and c_entry["compiled_cache_entries"] > 0
            ):
                return False
    return True


def _verify_box(output, proof, receipt, candidate, identity, policy, tree, *, diagnostic=False):
    """Only the managed search executor can admit version-two checkout evidence."""
    path = output / "box-receipt.json"
    if (not proof or proof != json.loads(path.read_bytes())
            or proof.get("version") != 1 or proof.get("adapter") != "ascend_ttft"
            or (proof.get("mode") not in {"hot_patch", "warm_restart", "cold_restart"}
                and not (diagnostic and proof.get("mode") == "reference"))
            or proof.get("cleanup_verified") is not True
            or type(proof.get("pid")) is not int or proof["pid"] != identity["launch_pid"]
            or proof.get("candidate_sha256") != sha_file(candidate)
            or proof.get("tree") != tree
            or proof.get("commit") != policy["baseline_vllm_ascend_commit"]
            or identity.get("service_lifetime") != "box" or policy["profile"] != "a2-box"
            or policy["max_cached_prefix_tokens"] != 0 or "launcher_exit_code" in receipt
            or "cleanup_confirmed" in receipt or receipt.get("box_sha256") != sha_file(path)):
        raise ValueError("Box proof does not bind the candidate, checkout and service")
    routes = proof["routes"]
    if (not 1 <= len(routes) <= 2 or any(row.get("cleanup_verified") is not True for row in routes)
            or any(row["disposition"] != "absent" or row.get("audit") for row in routes[:-1])):
        raise ValueError("Box fallback repeated measurement or failed to retire")
    route = routes[-1]
    audit = route["audit"]
    if diagnostic:
        if audit.get("stage") != "profile-active":
            raise ValueError("Missing profile stage audit")
        count = 1
    else:
        samples = json.loads((output / "candidate/result.json").read_bytes())["cohorts"]
        count = sum(len(c["requests"]) + len(c["warmups"]) for c in samples)
    if (route["pid"] != proof["pid"] or route["mode"] != proof["mode"]
            or audit.get("verified") is not True or audit.get("requests_required") != count
            or not count or audit.get("completed_requests_delta") != count
            or proof["requests"] != count or not audit.get("activation_id")
            or audit.get("metrics_delta") not in (None, count)):
        raise ValueError("Box request window differs from the scored trial")
    workers = route["workers"]
    pids = {row["rank"]: row["pid"] for row in workers}
    if (len(workers) != identity["devices"] or set(pids) != set(range(len(workers)))
            or len(set(pids.values())) != len(workers)
            or any(w.get("prefix_cache_enabled") is not False for w in workers)):
        raise ValueError("Box did not verify the zero-cache worker group")
    evidence = route["evidence"]
    if diagnostic and proof["mode"] == "reference":
        if (route["disposition"] != "idle_ready" or evidence.get("patch_id")
                or evidence["activation"]["revision"] != proof["commit"]
                or evidence["activation"]["identity"]["activation_id"] != audit["activation_id"]
                or evidence["source_before"] != evidence["source_after"]
                or evidence["handoff"]["patch_stack"] != []):
            raise ValueError("Profile did not restore the verified reference")
        return
    if proof["mode"] != "hot_patch":
        warm = route["launch_route"].get("mode") == "zygote"
        if (warm != (proof["mode"] == "warm_restart") or route.get("resident_reused")
                or route["disposition"] != "absent" or evidence.get("cold_loaded") is not True):
            raise ValueError("Box restart lacks independent launch and retirement evidence")
        return
    _verify_graph_workers(evidence, pids)
    check = evidence["check"]["details"]
    witnesses = check["witnesses"]
    active = evidence["activation"]
    disabled = evidence["measurement_instrumentation"]
    if (route["disposition"] != "idle_ready" or active["revision"] != tree
            or active["loaded_revision"] != proof["commit"]
            or active["identity"]["activation_id"] != audit["activation_id"]
            or active["modules"] != evidence["install"]["details"]["source_hashes"]
            or not evidence["install"]["details"].get("graphs")
            or check["witness_policy"] != "all_ranks" or not evidence["runtime_targets"]
            or evidence["evaluation_reset"]["identity"] != active["identity"]
            or evidence["check"]["identity"] != active["identity"]
            or evidence["idle_reset"]["identity"] != evidence["handoff"]["identity"]
            or evidence["source_before"] != evidence["source_after"]
            or any(
                not _ttft_target_witness_proved(
                    f"{name}:{target}", witnesses.get(f"{name}:{target}"), evidence, pids
                )
                for name, targets in evidence["runtime_targets"].items()
                for target in targets
            )
            or len(disabled) != len(pids) or {w["rank"]: w["pid"] for w in disabled} != pids
            or any(w["enabled"] is not False or w["identity"] != active["identity"]
                   for w in disabled)
            or evidence["handoff"]["retained"] is not False
            or evidence["handoff"]["revision"] != proof["commit"]
            or evidence["handoff"]["patch_stack"] != []):
        raise ValueError("Box hot measurement lacks all-rank activation and rollback evidence")


def evaluate_measurement(
    output: Path, candidate: Path, settings: dict, *, proof=None, diagnostic=False,
) -> dict:
    prepared = Path(settings["prepared"])
    if _collect_tree_hashes(prepared) != settings["prepared_files"]:
        raise ValueError("Prepared task files changed after freeze")

    if output.is_symlink() or not output.is_dir():
        raise ValueError("Measurement directory is missing or invalid")
    _collect_tree_hashes(output)

    base_ident_path = output / "baseline-identity.json"
    cand_ident_path = output / "candidate-identity.json"
    receipt_path = output / "checkout-receipt.json"
    patch_path = output / "engine.patch"
    for required in (base_ident_path, cand_ident_path, receipt_path, patch_path):
        if not required.is_file() or required.is_symlink():
            raise ValueError(f"Missing measurement artifact: {required.name}")

    patch = _check_inputs(output, candidate, settings)
    if sha_file(cand_ident_path) == settings["reference_files"]["baseline-identity.json"]:
        raise ValueError("The baseline identity cannot be reused for a candidate evaluation")

    policy = json.loads((prepared / "policy.json").read_bytes())
    commit = policy["baseline_vllm_ascend_commit"]
    expected_tree, expected_status = _validate_patch_offline(Path(settings["repo"]), commit, patch)

    receipt = json.loads(receipt_path.read_bytes())
    base_ident = json.loads(base_ident_path.read_bytes())
    cand_ident = json.loads(cand_ident_path.read_bytes())
    cand_src = cand_ident.get("vllm_ascend_source") or {}
    base_src = base_ident.get("vllm_ascend_source") or {}

    expected_staged = _hash_gitignored_build_artifacts(Path(settings["repo"]))
    if expected_staged != settings["staged_artifacts_sha256"]:
        raise ValueError("Staged prebuilt vllm_ascend artifacts in --repo changed after freeze")

    if (
        receipt.get("schema_version") not in (1, 2)
        or receipt.get("commit") != commit
        or receipt.get("tree") != expected_tree
        or receipt.get("status") != expected_status
        or receipt.get("patch_sha256") != sha_bytes(patch)
        or receipt.get("staged_artifacts_sha256") != expected_staged
        or receipt.get("candidate_identity_sha256") != sha_file(cand_ident_path)
        or receipt.get("source_tree_sha256") != cand_src.get("source_tree_sha256")
    ):
        raise ValueError("Checkout receipt does not match candidate patch or identity")
    if receipt["schema_version"] == 2:
        _verify_box(output, proof, receipt, candidate, cand_ident, policy, expected_tree,
                    diagnostic=diagnostic)
    elif (
        cand_ident.get("service_lifetime") == "box"
        or (proof and proof.get("mode") not in {"independent_final", "cold"})
        or receipt.get("cleanup_confirmed") is not True
        or type(receipt.get("launcher_exit_code")) is not int
        or receipt.get("launcher_exit_code") != 0
    ):
        raise ValueError("Unconfirmed launcher cleanup; measurement is not promotable")

    if cand_src.get("git_head") != commit or cand_src.get("git_dirty") is not bool(patch):
        raise ValueError("Candidate vllm_ascend_source git state mismatches submitted patch")
    if bool(patch) and cand_src.get("source_tree_sha256") == base_src.get("source_tree_sha256"):
        raise ValueError("Non-empty patch did not change hashed vllm_ascend source tree")

    if diagnostic:
        sample = json.loads((output / "candidate/profile.json").read_bytes())
        if (receipt["schema_version"] != 2 or (proof["mode"] == "reference" and patch)
                or cand_ident["serve_args"] != base_ident["serve_args"]
                or sample["phase"] != "profile" or sample["success"] is not True
                or sample["usage"]["completion_tokens"] != 1 or sample["cached_tokens"] != 0
                or sample["first_token_ns"] != sample["last_token_ns"]
                or sample["finish_reason"] not in ("length", "stop")
                or abs(sample["usage"]["prompt_tokens"] - policy["target_prompt_tokens"])
                > policy["prompt_token_tolerance"]):
            raise ValueError("Invalid single-token Box diagnostic")
        return {"status": "profiled", "devices": cand_ident["devices"]}

    rc, assess_report, stderr = _run_benchmark_cli(
        [
            "assess",
            "--prepared",
            str(prepared),
            "--baseline",
            str(output / "baseline"),
            "--candidate",
            str(output / "candidate"),
            "--baseline-identity",
            str(base_ident_path),
            "--candidate-identity",
            str(cand_ident_path),
        ]
    )
    if rc not in (0, 1) or not assess_report:
        raise ValueError(f"Offline assessment failed (rc={rc}): {stderr}")

    return build_iterative_result(
        policy=policy,
        assess_report=assess_report,
        candidate=candidate,
        patch=patch,
        checkout_tree=expected_tree,
    )


def _reproduce_static_failure(candidate: Path, settings: dict) -> str | None:
    prepared = Path(settings["prepared"])
    baseline_bytes = (prepared / "baseline.py").read_bytes()
    try:
        patch = read_patch(candidate, baseline_bytes=baseline_bytes)
    except ValueError:
        return "invalid_patch_encoding"
    commit = settings["baseline_vllm_ascend_commit"]
    try:
        _validate_patch_offline(Path(settings["repo"]), commit, patch)
    except PatchScopeError:
        return "patch_scope_violation"
    except PatchApplyError:
        return "patch_apply_failed"
    except PatchSyntaxError:
        return "patch_syntax_error"
    return None


_GDN = "vllm_ascend/attention/gdn.py"
_DEVICE = "vllm_ascend/device/device_op.py"
_UNION = "vllm_ascend/models/qwen4_exp/gbsa_union.py"
_FRAME = re.compile(r'File "([^"]+)", line (\d{1,8}), in (\w+)')
_WORKER = re.compile(r"\((Worker_\w+ pid=\d+)\)")
_EXCEPTION = re.compile(r"\b(\w+(?:Error|Exception)):")
_NATIVE_ERROR = re.compile(r"\b(?:ERROR|FATAL|CRITICAL)\b", re.I)
_NATIVE_FAILURE = re.compile(
    r"\bout of memory\b|\bOOM\b|failed to allocate|allocation failed|device (?:lost|unavailable)|"
    r"no space left|permission denied|connection (?:lost|closed|refused|reset|aborted)|"
    r"\b(?:HCCL|NCCL|driver)\b.{0,80}\b(?:failed|failure|timed out|timeout occurred)\b", re.I,
)


class _OperatorSite(NamedTuple):
    path: str
    row: int
    call: str
    argument: str
    value: bool | int | None


def _operator_site(frames, message):
    """Return only a known operator contract and its caller in this worker's traceback."""
    if not frames or not frames[-1][0].endswith("/torch/_ops.py"):
        return None
    if ("aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed" in message
            and len(frames) >= 4
            and frames[-2][0].endswith("/fla_npu/ops/ascendc/_stable.py")
            and frames[-3][0].endswith("/fla_npu/ops/ascendc/__init__.py")
            and frames[-4][0].endswith("/" + _DEVICE) and frames[-4][2] == "fla_gdn_prefill"):
        if ("Invalid_Argument(EZ0026): Parameter useExp2" in message
                and "does not support useExp2" in message):
            return _OperatorSite(_DEVICE, frames[-4][1], "fused_fwd", "use_exp2", True)
        if ("Invalid_Argument(EZ0027): Parameters cuSeqlens[0],cuSeqlens[last]" in message
                and "cuSeqlens must start at 0 and end at T=" in message
                and len(frames) == 6 and frames[-5][2] == "_forward_core"
                and all(frames[i][0].endswith("/" + _GDN) for i in (-6, -5))):
            return _OperatorSite(_GDN, frames[-6][1], "_forward_core", "cuSeqlens", None)
    if ("aclnnGenericBlockSparseAttentionMetadata failed" in message
            and "AclNN_Parameter_Error(EZ1001): Union mode (maskType=3)" in message
            and "only supports softmaxPrecision=0, but got 1." in message
            and len(frames) >= 3 and frames[-2][0].endswith("/vllm_ascend/ops/gbsa.py")
            and frames[-3][0].endswith("/" + _UNION) and frames[-3][2] == "_run_union_gbsa"):
        return _OperatorSite(
            _UNION, frames[-3][1], "generic_block_sparse_attention_metadata",
            "softmax_precision", 1,
        )
    return None


def _phase_evidence(log, offset, environment_error):
    """Scan the entire failed phase. Explicit infrastructure faults take priority."""
    # Worker tracebacks may interleave. Never join callers across workers or exceptions.
    traces = {}
    site = None
    with log.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(offset)
        for line in stream:
            if _NATIVE_ERROR.search(line) and _NATIVE_FAILURE.search(line):
                return False, None
            worker = _WORKER.search(line)
            key = worker[1] if worker else ""
            if "Traceback (most recent call last):" in line:
                traces[key] = deque(maxlen=6)
            elif key in traces and (frame := _FRAME.search(line)):
                traces[key].append((frame[1], int(frame[2]), frame[3]))
            elif error := _EXCEPTION.search(line):
                frames = traces.pop(key, ())
                # A handled operator error cannot justify ignoring a device failure.
                message = line[error.start():]
                if error[1] in ("MemoryError", "OutOfMemoryError", "OSError", "TimeoutError",
                                "PermissionError") or environment_error(message):
                    return False, None
                if error[1] == "RuntimeError" and not site:
                    site = _operator_site(frames, message)
    return True, site


def _call_keywords(function, call):
    yield from call.keywords
    for kw in call.keywords:
        if kw.arg is not None or not isinstance(kw.value, ast.Name):
            continue
        # Only a local dict directly feeding this **kwargs, without an
        # intervening use or reassignment of that name, can explain the call.
        for node in reversed(function.body):
            if node.lineno >= call.lineno:
                continue
            if not any(isinstance(n, ast.Name) and n.id == kw.value.id for n in ast.walk(node)):
                continue
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id == kw.value.id
                    and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "dict"):
                yield from node.value.keywords
            break


def _operator_inputs(source, site):
    # The traceback points at the start of a multiline call, while the edit
    # may be in its keyword arguments or in the local dict passed via **common.
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, ast.FunctionDef):
            continue
        for call in ast.walk(function):
            if not isinstance(call, ast.Call):
                continue
            if getattr(call.func, "attr", getattr(call.func, "id", None)) != site.call:
                continue
            if site.value is None:
                # The GDN fast path changes the tensors passed to _forward_core.
                yield function.name, call.lineno, call
            else:
                for kw in _call_keywords(function, call):
                    if kw.arg == site.argument:
                        yield function.name, call.lineno, kw.value


def _edited_argument(engine, site, added):
    # HEAD is the pinned baseline; the candidate is applied only to the index
    # and worktree. Compare ASTs without locations, comments or whitespace.
    baseline = subprocess.check_output(
        ["git", "show", f"HEAD:{site.path}"], cwd=engine, timeout=30,
    )
    previous = {(name, ast.dump(expr)) for name, _, expr in _operator_inputs(baseline, site)}
    for name, row, expr in _operator_inputs((engine / site.path).read_bytes(), site):
        if row != site.row or (site.path, expr.lineno) not in added:
            continue
        if site.value is not None and not (
            isinstance(expr, ast.Constant) and expr.value == site.value
        ):
            continue
        if (name, ast.dump(expr)) not in previous:
            return expr.lineno
    return None


def service_failure(output, repo, commit, log_offset):
    """Use the same patch and phase checks at execution and frozen replay."""
    helper = Path(__file__).with_name("candidate_errors.py")
    if helper.is_file():
        startup_failure = runpy.run_path(str(helper))["startup_failure"]
    else:
        from inferrsi.benchmark.candidate_errors import startup_failure

    patch = (output / "engine.patch").read_bytes()

    def refine_diagnostic(log, added, diagnostic, environment_error):
        clear, site = _phase_evidence(log, log_offset, environment_error)
        if not clear:
            return None
        if diagnostic:
            return diagnostic
        if not site or not any(path == site.path for path, _ in added):
            return None
        with tempfile.TemporaryDirectory(prefix="inferrsi-ttft-error-") as tmp:
            engine = Path(tmp) / "engine"
            checkout_and_patch(Path(repo), commit, patch, engine)
            if line := _edited_argument(engine, site, added):
                return f"RuntimeError ({site.argument}) at {site.path}:{line}"
        return None

    return startup_failure(
        output, patch, ALLOWED_SCOPE, ("server.log",), log_offset=log_offset,
        refine_diagnostic=refine_diagnostic,
    )


def assess(directory: Path, settings: dict, execution: dict) -> dict:
    output = Path(directory) / "measurement"
    result_path = output / "result.json"
    if not result_path.is_file() or result_path.is_symlink():
        reason = (
            "launcher_cleanup_failed"
            if execution.get("returncode") == CLEANUP_FAILURE_EXIT_CODE
            else "missing_or_failed_evaluation"
        )
        return {
            "status": "infrastructure_failure",
            "verdict": "INCONCLUSIVE",
            "reason": reason,
            "score": None,
        }

    prepared = Path(settings["prepared"])
    if _collect_tree_hashes(prepared) != settings["prepared_files"]:
        raise ValueError("Prepared task files changed after freeze")

    candidate = Path(directory) / "candidate.py"
    recorded = json.loads(result_path.read_bytes())

    if execution.get("returncode") == 3 and execution.get("status") == "failed":
        files = _collect_tree_hashes(output, prefix="measurement/")
        offset = recorded.get("log_offset", 0)
        if ((output / "checkout-receipt.json").exists()
                or not _check_inputs(output, candidate, settings)
                or type(offset) is not int or offset < 0
                or not (output / "server.log").is_file()
                or offset >= (output / "server.log").stat().st_size):
            raise ValueError("Invalid candidate failure evidence")
        # Ignore handled startup exceptions when replaying a request failure.
        expected = service_failure(
            output, settings["repo"], settings["baseline_vllm_ascend_commit"], offset,
        )
        if not expected or recorded != expected:
            raise ValueError("Invalid candidate failure evidence")
        return {**candidate_failure_result(candidate, "candidate_code_error"),
                "diagnostic": recorded["diagnostic"], "quality_passed": None,
                "evidence_files": files}

    if (
        recorded.get("status") == "candidate_failure"
        and recorded.get("reason") in STATIC_FAILURE_REASONS
    ):
        reason = recorded["reason"]
        if (
            recorded != candidate_failure_result(candidate, reason)
            or execution.get("status") != "failed"
            or execution.get("returncode") != 2
        ):
            raise ValueError("Invalid candidate failure record or process status mismatch")
        reproduced = _reproduce_static_failure(candidate, settings)
        if reproduced != reason:
            raise ValueError(
                f"Recorded failure {reason!r} disagrees with reproduced {reproduced!r}"
            )
        return {
            **recorded,
            "quality_passed": None,
            "evidence_files": {"measurement/result.json": sha_file(result_path)},
        }

    data = evaluate_measurement(output, candidate, settings, proof=execution.get("box_execution"))
    changed = data["patch_sha256"] != sha_bytes(b"")
    raw_speedup = recorded.get("raw_speedup")
    # Only the libm aggregate may drift; its two recorded copies must agree.
    speedup = raw_speedup if changed else data["speedup"]
    if (
        execution.get("returncode") != 0
        or execution.get("status") != "completed"
        or not _positive(raw_speedup)
        or not _positive(recorded.get("speedup"))
        or math.nextafter(data["raw_speedup"], raw_speedup) != raw_speedup
        or (changed and (speedup > 1.0) != (data["speedup"] > 1.0))
        or recorded != {**data, "raw_speedup": raw_speedup, "speedup": speedup}
    ):
        raise ValueError("Evaluation result or process status mismatch")

    evidence_files = _collect_tree_hashes(output, prefix="measurement/")
    quality_ok = data["quality_passed"]
    reason = (
        "quality_or_guardrail_rejected"
        if not quality_ok
        else "target_reached"
        if data["target_met"]
        else "no_change"
        if not changed
        else "target_not_reached"
    )
    return {
        **data,
        "raw_speedup": raw_speedup,
        "speedup": speedup,
        "status": "completed" if quality_ok else "candidate_failure",
        "reason": reason,
        "eligible": bool(quality_ok and speedup > 1.0 and changed),
        "score": speedup if quality_ok else None,
        "evidence_files": evidence_files,
    }
