# SPDX-License-Identifier: Apache-2.0
"""Frozen arguments and offline evaluation for the MiniMax-H3 T2VA HTTP task.

No device libraries are imported here. The Harness runs this module in an isolated
CPU child for validate_arguments, arguments and assess.
"""

import argparse
import ast
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

SPEC = json.loads(Path(__file__).with_name("task.json").read_bytes())
TASK_DIR = Path(__file__).resolve().parent
TASK_FILES = ("task.json", "TASK.md", "baseline.py", "benchmark.py", "optimization.py",
              "LICENSE", "NOTICE.md")
PATCH_SCOPE = SPEC["scope"]
SERVE_OVERRIDE = SPEC["serve_override_file"]
DISALLOWED_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a", ".egg-info")
STATIC_FAILURE_REASONS = frozenset({
    "invalid_patch_encoding",
    "patch_apply_failed",
    "patch_scope_violation",
    "patch_syntax_error",
    "invalid_serve_override",
})
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class PatchError(ValueError):
    """A submitted patch cannot be turned into a measurable engine checkout."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class ServeOverrideError(ValueError):
    """A submitted .h3-serve.json asks for a launch flag outside the frozen whitelist."""


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scenario_ids():
    return [item["id"] for item in SPEC["scenarios"]]


def scenario(name):
    for item in SPEC["scenarios"]:
        if item["id"] == name:
            return item
    raise ValueError(f"unknown scenario '{name}'; task.json declares {scenario_ids()}")


def workload_sha256():
    """Fingerprint the measured contract; a reference is only valid for the same workload."""
    measured = {key: SPEC[key]
                for key in ("request", "scenarios", "serve_defaults") if key in SPEC}
    canonical = json.dumps(measured, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_patch(path):
    try:
        patch = ast.literal_eval(Path(path).read_text(encoding="utf-8"))
        if isinstance(patch, str) and (not patch or patch.startswith("diff --git ")):
            return patch.encode("utf-8")
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        pass
    raise ValueError("Expected a Git patch encoded as one string literal")


def invalid_patch_result(candidate):
    return {"status": "candidate_failure", "verdict": "FAIL", "reason": "invalid_patch_encoding",
            "candidate_sha256": sha_file(candidate), "eligible": False, "score": None}


def static_patch_result(candidate, reason):
    return {"status": "candidate_failure", "verdict": "FAIL", "reason": reason,
            "candidate_sha256": sha_file(candidate), "eligible": False, "score": None}


def _has_disallowed_path(rel):
    parts = Path(rel).parts
    if any(part == ".." for part in parts):
        return True
    return rel.endswith(DISALLOWED_SUFFIXES) or any(
        part.endswith(".egg-info") for part in parts)


def _allowed_patch_path(rel):
    if rel == SERVE_OVERRIDE:
        return True
    return rel.startswith(PATCH_SCOPE) and not _has_disallowed_path(rel)


def checkout_engine(repo, commit, patch, engine):
    """Clone the pinned revision and apply a cumulative patch to a clean checkout.

    Raises PatchError for a candidate's patch problem and RuntimeError when the
    repository or the pinned commit itself is unavailable.
    """
    if not _GIT_SHA_RE.fullmatch(str(commit)):
        raise ValueError("Invalid pinned baseline commit")
    clone = subprocess.run(
        ["git", "clone", "-q", "--no-local", "--no-checkout", "--", str(repo), str(engine)],
        capture_output=True, text=True, timeout=300, check=False)
    if clone.returncode != 0:
        raise RuntimeError(f"git clone failed: {clone.stderr.strip()}")

    def git(*args, data=None):
        return subprocess.run(["git", *args], cwd=engine, input=data, capture_output=True,
                              timeout=300, check=False)

    co = git("checkout", "--quiet", "--detach", str(commit))
    if co.returncode != 0:
        detail = co.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"git checkout of pinned commit {commit} failed: {detail}")
    if patch:
        applied = git("apply", "--index", "--whitespace=nowarn", "-", data=patch)
        if applied.returncode != 0:
            raise PatchError("patch_apply_failed")
        names_proc = git("diff", "--cached", "--no-renames", "--name-only", "-z")
        if names_proc.returncode != 0:
            raise RuntimeError("git diff --cached failed")
        names = [os.fsdecode(item) for item in names_proc.stdout.split(b"\0") if item]
        if not names:
            raise PatchError("patch_apply_failed")
        for rel in names:
            if not _allowed_patch_path(rel):
                raise PatchError("patch_scope_violation")
        raw = git("diff", "--cached", "--no-renames", "--raw", "-z")
        if raw.returncode != 0:
            raise RuntimeError("git diff --cached --raw failed")
        tokens = raw.stdout.split(b"\0")
        for index in range(0, len(tokens) - 1, 2):
            meta = os.fsdecode(tokens[index])
            rel = os.fsdecode(tokens[index + 1])
            if not meta.startswith(":"):
                continue
            fields = meta[1:].split()
            if len(fields) >= 2 and ("120000" in fields[:2] or "160000" in fields[:2]):
                raise PatchError("patch_scope_violation")
            target = engine / rel
            if target.is_symlink():
                raise PatchError("patch_scope_violation")
        for rel in names:
            target = engine / rel
            if rel.endswith(".py") and target.is_file():
                try:
                    ast.parse(target.read_bytes(), filename=rel)
                except (SyntaxError, ValueError):
                    raise PatchError("patch_syntax_error") from None
    return engine


def serve_overrides(engine):
    """Return the validated <.h3-serve.json> overrides; absent file means none."""
    path = Path(engine) / SERVE_OVERRIDE
    if not path.is_file():
        return {}
    if path.is_symlink():
        raise ServeOverrideError("serve override cannot be a symlink")
    try:
        requested = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ServeOverrideError("serve override is not valid JSON") from None
    if not isinstance(requested, dict):
        raise ServeOverrideError("serve override must be a JSON object")
    allowed = set(SPEC["serve_overridable"])
    for key, value in requested.items():
        if key not in allowed:
            raise ServeOverrideError(f"serve override '{key}' is not in the frozen whitelist")
        if isinstance(value, (dict, list)) or value is None:
            raise ServeOverrideError(f"serve override '{key}' must be a scalar")
    return requested


def collect_tree_hashes(root):
    root = Path(root)
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symbolic links are not permitted: {path}")
        if path.is_file():
            hashes[path.relative_to(root).as_posix()] = sha_file(path)
    return hashes


def reference_static(reference):
    """Check the frozen reference directory structure and workload binding."""
    reference = Path(reference)
    path = reference / "reference.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing reference.json in the reference directory")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError("reference.json is not valid JSON") from None
    if not isinstance(document, dict):
        raise ValueError("reference.json must be an object")
    table = document.get("e2e")
    if not isinstance(table, dict):
        raise ValueError("reference.json has no e2e table")
    declared = set(scenario_ids())
    extra = sorted(name for name in table if name not in declared)
    if extra:
        raise ValueError(
            f"reference.json carries scenarios {extra} that task.json does not declare")
    for name in scenario_ids():
        value = table.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"reference.json needs a finite positive e2e value for {name}")
    for key in ("host", "workload_sha256", "model_revision"):
        if not isinstance(document.get(key), str) or not document[key]:
            raise ValueError(f"reference.json lacks provenance field {key}")
    devices = document.get("devices")
    if (not isinstance(devices, list) or not devices
            or any(not isinstance(item, str) or not item for item in devices)):
        raise ValueError("reference.json lacks device provenance")
    if document["workload_sha256"] != workload_sha256():
        raise ValueError(
            "reference.json was produced for another workload; measure the reference again")
    build = document.get("build")
    if (not isinstance(build, dict)
            or not isinstance(build.get("commit"), str)
            or not _GIT_SHA_RE.fullmatch(build["commit"])
            or not isinstance(build.get("describe"), str)):
        raise ValueError("reference.json lacks the pinned baseline build commit")
    videos = document.get("reference_videos")
    if not isinstance(videos, dict):
        raise ValueError("reference.json has no reference_videos map")
    for name in scenario_ids():
        rel = videos.get(name)
        if (not isinstance(rel, str) or not rel or Path(rel).is_absolute()
                or ".." in Path(rel).parts):
            raise ValueError(f"reference.json needs a relative reference video for {name}")
        target = reference / rel
        if not target.is_file() or target.is_symlink():
            raise ValueError(f"missing retained reference video {target}")
    return document


def parser(*, require_reference=True):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", required=True, type=Path)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--reference", required=require_reference, type=Path,
                     help="Frozen reference directory with reference.json and retained videos")
    cli.add_argument("--tier", default=SPEC["quality"]["default_tier"],
                     choices=sorted(SPEC["quality"]["tiers"]))
    cli.add_argument("--port", type=int, default=19700)
    cli.add_argument("--health-timeout", type=int, default=1800)
    return cli


def validate_arguments(arguments):
    args = parser().parse_args(arguments)
    repo = args.repo.resolve(strict=True)
    model = args.model.resolve(strict=True)
    reference = args.reference.resolve(strict=True)
    if not repo.is_dir():
        raise ValueError("--repo must be an existing vLLM-Omni checkout directory")
    if not model.is_dir():
        raise ValueError("--model must be an existing local MiniMax-H3 model directory")
    if not reference.is_dir():
        raise ValueError("--reference must be an existing reference directory")
    if not 1 <= args.port <= 65534:
        raise ValueError("--port must be in 1..65534")
    if args.health_timeout <= 0:
        raise ValueError("--health-timeout must be positive")
    document = reference_static(reference)
    commit = document["build"]["commit"]
    rev = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", f"{commit}^{{commit}}"],
        capture_output=True, text=True, timeout=30, check=False)
    if rev.returncode != 0 or rev.stdout.strip() != commit:
        raise ValueError(f"--repo does not contain the pinned baseline commit {commit}")
    reference_files = collect_tree_hashes(reference)
    return {"repo": str(repo), "model": str(model), "reference": str(reference),
            "tier": args.tier, "port": args.port, "health_timeout": args.health_timeout,
            "reference_files": reference_files}


def arguments(candidate, output, settings):
    return ["--candidate", str(candidate), "--output-dir", str(output),
            "--repo", settings["repo"], "--model", settings["model"],
            "--reference", settings["reference"], "--tier", settings["tier"],
            "--port", str(settings["port"]),
            "--health-timeout", str(settings["health_timeout"])]


def _verify_snapshot(output, candidate):
    snapshot = output / "snapshot"
    identity_path = output / "identity.json"
    if not identity_path.is_file():
        raise ValueError("Missing evaluated source identities")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    required = {"candidate.py", *TASK_FILES}
    if not isinstance(identity, dict) or not required <= identity.keys():
        raise ValueError("Missing evaluated source identities")
    if identity.get("candidate.py") != sha_file(candidate):
        raise ValueError("Task result is bound to another candidate")
    for name, expected in identity.items():
        path = snapshot / name
        if path.parent != snapshot or not path.is_file() or sha_file(path) != expected:
            raise ValueError("Evaluated source snapshot changed")
        if name != "candidate.py" and sha_file(TASK_DIR / name) != expected:
            raise ValueError("Evaluated task differs from the frozen task")


def _scenario_measurement(output, name):
    path = output / "raw" / f"{name}_measure.json"
    if not path.is_file():
        raise ValueError(f"Missing measurement evidence for scenario {name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    measurement = SPEC["measurement"]
    warmups, runs = data.get("warmups"), data.get("runs")
    if (not isinstance(warmups, list) or not isinstance(runs, list)
            or len(warmups) != measurement["warmups"]
            or len(runs) != measurement["runs"]):
        return None
    for record in (*warmups, *runs):
        mp4 = record.get("mp4") if isinstance(record, dict) else None
        if not isinstance(mp4, dict) or mp4.get("valid_decode") is not True:
            return None
    samples = []
    for record in runs:
        value = record.get("e2e_s")
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid timing sample for {name}")
        samples.append(float(value))
    return {"median_s": statistics.median(samples), "samples_s": samples}


def _evaluate_quality(output, tier):
    path = output / "quality.json"
    if not path.is_file():
        raise ValueError("Missing quality evidence")
    document = json.loads(path.read_text(encoding="utf-8"))
    tiers = SPEC["quality"]["tiers"]
    if tier not in tiers:
        raise ValueError(f"unknown quality tier '{tier}'")
    thresholds = tiers[tier]
    if (document.get("dataset") != SPEC["quality"]["dataset"]
            or document.get("tier") != tier
            or document.get("thresholds") != thresholds):
        raise ValueError("Quality evidence does not match the frozen policy")
    scenarios = document.get("scenarios")
    if not isinstance(scenarios, dict) or set(scenarios) != set(scenario_ids()):
        raise ValueError("Quality evidence does not cover every scenario")
    result = {}
    for name in scenario_ids():
        entry = scenarios[name]
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid quality evidence for {name}")
        if entry.get("failure") == "candidate_failure":
            if entry.get("passed") is not False or entry.get("reasons") != ["invalid_output"]:
                raise ValueError(f"Quality rejection for {name} is inconsistent")
            saw_failure = False
            for index in (1, 2):
                raw = output / "raw" / f"{name}_quality{index}.json"
                if not raw.is_file():
                    continue
                record = json.loads(raw.read_text(encoding="utf-8"))
                runs = record.get("runs") if isinstance(record, dict) else None
                if (isinstance(runs, list) and len(runs) == 1
                        and runs[0].get("mp4", {}).get("valid_decode") is True):
                    raise ValueError(f"Quality rejection for {name} disagrees with run evidence")
                saw_failure = True
            if not saw_failure:
                raise ValueError(f"Quality rejection for {name} has no failed run evidence")
            result[name] = {"determinism_psnr_db": None, "psnr_db": None, "ssim": None,
                            "passed": False, "reasons": ["invalid_output"]}
            continue
        for index in (1, 2):
            raw = output / "raw" / f"{name}_quality{index}.json"
            if not raw.is_file():
                raise ValueError(f"Missing quality run {index} for {name}")
            record = json.loads(raw.read_text(encoding="utf-8"))
            runs = record.get("runs") if isinstance(record, dict) else None
            if (not isinstance(runs, list) or len(runs) != 1
                    or runs[0].get("mp4", {}).get("valid_decode") is not True):
                raise ValueError(f"Invalid quality run {index} for {name}")
        determinism = entry.get("determinism_psnr_db")
        psnr = entry.get("psnr_db")
        ssim = entry.get("ssim")
        deterministic = determinism == "inf"
        if not deterministic and (type(determinism) not in (int, float)
                                  or not math.isfinite(determinism) or determinism < 0):
            raise ValueError(f"Invalid determinism PSNR for {name}")
        if type(psnr) not in (int, float) or not math.isfinite(psnr) or psnr < 0:
            raise ValueError(f"Invalid PSNR for {name}")
        if type(ssim) not in (int, float) or not math.isfinite(ssim) or not -1 <= ssim <= 1:
            raise ValueError(f"Invalid SSIM for {name}")
        reasons = []
        if thresholds["require_deterministic"] and not deterministic:
            reasons.append("nondeterministic")
        if psnr < thresholds["psnr_db"]:
            reasons.append("psnr_below_threshold")
        if ssim < thresholds["ssim"]:
            reasons.append("ssim_below_threshold")
        passed = not reasons
        if entry.get("passed") is not passed or entry.get("reasons") != reasons:
            raise ValueError(f"Quality decision for {name} disagrees with its metrics")
        result[name] = {"determinism_psnr_db": determinism, "psnr_db": psnr, "ssim": ssim,
                        "passed": passed, "reasons": reasons}
    passed = all(entry["passed"] for entry in result.values())
    if document.get("passed") is not passed:
        raise ValueError("Overall quality decision disagrees with scenario evidence")
    return {"dataset": document["dataset"], "tier": tier, "thresholds": thresholds,
            "scenarios": result, "passed": passed}


def evaluate(output, candidate, settings):
    """Recompute the candidate result from retained measurement evidence."""
    output = Path(output)
    _verify_snapshot(output, candidate)
    patch = read_patch(candidate)
    patch_path = output / "engine.patch"
    if not patch_path.is_file() or patch_path.read_bytes() != patch:
        raise ValueError("Patch and candidate disagree")
    reference = Path(settings["reference"])
    reference_doc = reference_static(reference)
    reference_files = settings.get("reference_files")
    if not isinstance(reference_files, dict) or not reference_files:
        raise ValueError("Missing frozen reference files")
    if collect_tree_hashes(reference) != reference_files:
        raise ValueError("Frozen reference changed")
    reference_e2e = reference_doc["e2e"]
    cap = SPEC["measurement"]["cap"]
    scenarios = {}
    failed = []
    for name in scenario_ids():
        measured = _scenario_measurement(output, name)
        if measured is None:
            failed.append(name)
            scenarios[name] = {"failure": "candidate_failure"}
            continue
        ratio = measured["median_s"] / reference_e2e[name]
        scenarios[name] = {**measured, "ratio": ratio, "over_cap": ratio / cap}
    base = {"revision": reference_doc["build"]["commit"],
            "candidate_sha256": sha_file(candidate),
            "patch_sha256": sha_bytes(patch),
            "reference_sha256": reference_files["reference.json"],
            "scenarios": scenarios}
    if failed:
        return {**base, "status": "candidate_failure", "verdict": "FAIL",
                "reason": "invalid_output_" + ",".join(sorted(failed)), "score": None,
                "speedup": None, "gate_ratio": None, "eligible": False,
                "quality_passed": None, "violations": []}
    gate_ratio = max(scenarios[name]["over_cap"] for name in scenario_ids())
    violations = sorted(name for name in scenario_ids()
                        if scenarios[name]["over_cap"] > 1.0)
    speedup = 1.0 / gate_ratio
    if violations:
        return {**base, "status": "candidate_failure", "verdict": "FAIL",
                "reason": "cap_exceeded_" + ",".join(violations), "score": None,
                "speedup": speedup, "gate_ratio": gate_ratio, "eligible": False,
                "quality_passed": None, "violations": violations}
    quality = _evaluate_quality(output, settings["tier"])
    if not quality["passed"]:
        failed_quality = sorted(name for name, entry in quality["scenarios"].items()
                                if not entry["passed"])
        return {**base, "status": "candidate_failure", "verdict": "FAIL",
                "reason": "quality_rejected_" + ",".join(failed_quality), "score": None,
                "speedup": speedup, "gate_ratio": gate_ratio, "eligible": False,
                "quality_passed": False, "violations": [], "quality": quality}
    return {**base, "status": "completed", "verdict": "PASS", "reason": "completed",
            "score": speedup, "speedup": speedup, "gate_ratio": gate_ratio,
            "eligible": bool(patch) and speedup > 1.0, "quality_passed": True,
            "violations": [], "quality": quality}


def _reproduce_static_failure(candidate, settings):
    try:
        patch = read_patch(candidate)
    except ValueError:
        return "invalid_patch_encoding"
    reference_doc = reference_static(Path(settings["reference"]))
    try:
        with tempfile.TemporaryDirectory(prefix="minimax-h3-patch-") as temporary:
            engine = Path(temporary) / "engine"
            checkout_engine(Path(settings["repo"]), reference_doc["build"]["commit"],
                            patch, engine)
            serve_overrides(engine)
    except PatchError as error:
        return error.reason
    except ServeOverrideError:
        return "invalid_serve_override"
    return None


def assess(directory, settings, execution):
    output = Path(directory) / "measurement"
    result_path = output / "result.json"
    if not result_path.is_file() or result_path.is_symlink():
        return {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE",
                "reason": "missing_task_result", "score": None, "eligible": False,
                "quality_passed": None}
    try:
        recorded = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE",
                "reason": "invalid_task_result", "score": None, "eligible": False,
                "quality_passed": None}
    candidate = Path(directory) / "candidate.py"
    if (recorded.get("status") == "candidate_failure"
            and recorded.get("reason") in STATIC_FAILURE_REASONS):
        reason = recorded["reason"]
        if (recorded != static_patch_result(candidate, reason)
                or execution.get("status") != "failed" or execution.get("returncode") != 2):
            raise ValueError("Invalid candidate rejection record or process status mismatch")
        reproduced = _reproduce_static_failure(candidate, settings)
        if reproduced != reason:
            raise ValueError(
                f"Recorded failure {reason!r} disagrees with reproduced {reproduced!r}")
        return {**recorded, "quality_passed": None,
                "evidence_files": {"measurement/result.json": sha_file(result_path)}}
    rejected = recorded.get("status") == "candidate_failure"
    expected_exit = ("failed", 2) if rejected else ("completed", 0)
    if (type(execution.get("returncode")) is not int
            or (execution.get("status"), execution.get("returncode")) != expected_exit):
        return {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE",
                "reason": "incomplete_execution_or_task", "score": None, "eligible": False,
                "quality_passed": None,
                "evidence_files": {"measurement/result.json": sha_file(result_path)}}
    data = evaluate(output, candidate, settings)
    if recorded != data:
        raise ValueError("Evaluation result disagrees with retained evidence")
    evidence = {"measurement/result.json": sha_file(result_path),
                "measurement/identity.json": sha_file(output / "identity.json"),
                "measurement/engine.patch": sha_file(output / "engine.patch")}
    for path in sorted((output / "snapshot").glob("*")):
        if path.is_file():
            evidence["measurement/snapshot/" + path.name] = sha_file(path)
    for path in sorted((output / "raw").glob("*.json")):
        evidence["measurement/raw/" + path.name] = sha_file(path)
    if (output / "quality.json").is_file():
        evidence["measurement/quality.json"] = sha_file(output / "quality.json")
    return {**data, "evidence_files": evidence}
