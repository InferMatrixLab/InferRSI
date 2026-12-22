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

TASK_DIR = Path(__file__).resolve().parent
MODEL_ASSETS = "model-assets.json"
TASK_FILES = ("task.json", "TASK.md", "baseline.py", "benchmark.py", "optimization.py",
              "LICENSE", "NOTICE.md", MODEL_ASSETS)
SPEC = json.loads((TASK_DIR / "task.json").read_bytes())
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
SERVE_FLAG_KEYS = frozenset({"enforce-eager", "vae-use-tiling"})
SERVE_FIXED_KEYS = frozenset({
    "num-gpus", "usp", "ring", "text-encoder-tp-size", "vae-patch-parallel-size",
    "tensor-parallel-size",
})
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_NPU_RE = re.compile(r"^npu:[0-9]+$")
_GPU_RE = re.compile(
    r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def _validate_spec():
    assets = json.loads((TASK_DIR / MODEL_ASSETS).read_bytes())
    if not isinstance(assets, dict) or not assets:
        raise ValueError("Missing model asset digests")
    for name, digest in assets.items():
        if (not name.startswith("FL2VA/") or ".." in Path(name).parts or "\\" in name
                or not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest)):
            raise ValueError(f"Invalid model asset: {name!r}")
    for key in ("revision", "model_revision"):
        if not _GIT_SHA_RE.fullmatch(SPEC[key]):
            raise ValueError(f"Invalid {key}")
    backends = SPEC["serve_by_backend"]
    if SPEC["devices"] != 4 or set(backends) != {"cuda", "ascend"}:
        raise ValueError("Expected a four-device Ascend or CUDA task")
    defaults = [SPEC["serve_defaults"], *backends.values()]
    if any(not isinstance(v, str) for options in defaults for v in options.values()):
        raise ValueError("Serve defaults must be strings")
    if not set(SPEC["serve_overridable"]) <= set().union(*defaults) - SERVE_FIXED_KEYS:
        raise ValueError("Only non-topology serve options may be overridden")
    for tier in SPEC["quality"]["tiers"].values():
        for value in (tier["psnr_db"], tier["ssim"]):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Quality thresholds must be finite")
    return assets


SPEC["model_sha256"] = _validate_spec()
SCENARIOS = {item["id"]: item for item in SPEC["scenarios"]}


class PatchError(ValueError):
    def __init__(self, reason, message=None):
        super().__init__(message or reason)
        self.reason = reason


class ServeOverrideError(PatchError):
    def __init__(self, message):
        super().__init__("invalid_serve_override", message)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def workload_sha256():
    """Fingerprint the measured contract; a reference is only valid for the same workload."""
    measured = {key: SPEC[key]
                for key in ("request", "scenarios", "serve_defaults", "serve_by_backend")
                if key in SPEC}
    canonical = json.dumps(measured, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def serve_defaults(backend):
    """The frozen CLI defaults for one backend; topology keys can never differ."""
    table = SPEC["serve_by_backend"]
    if backend not in table:
        raise ValueError(f"unknown backend '{backend}'; task.json declares {sorted(table)}")
    defaults, overrides = SPEC["serve_defaults"], table[backend]
    if any(defaults.get(k) != overrides[k] for k in SERVE_FIXED_KEYS & overrides.keys()):
        raise ValueError(f"backend {backend} changes the frozen card topology")
    return defaults | overrides


SERVE_OVERRIDE_CHOICES = {
    "vae-parallel-mode": frozenset({
        "tile", "batch", "spatial_shard_height", "spatial_shard_width"}),
}


def _validate_override(key, value):
    if key not in SPEC["serve_overridable"] or key in SERVE_FIXED_KEYS:
        raise ServeOverrideError(f"serve override '{key}' is not in the frozen whitelist")
    if isinstance(value, (dict, list)) or value is None:
        raise ServeOverrideError(f"serve override '{key}' must be a scalar")
    if key in SERVE_OVERRIDE_CHOICES:
        if value not in SERVE_OVERRIDE_CHOICES[key]:
            raise ServeOverrideError(
                f"serve override '{key}' must be one of {sorted(SERVE_OVERRIDE_CHOICES[key])}")
        return str(value)
    if isinstance(value, bool):
        return "1" if value else "0"
    if type(value) is int and value in (0, 1):
        return str(value)
    if isinstance(value, str) and value.lower() in ("0", "1", "true", "false", "yes", "no"):
        return value
    raise ServeOverrideError(f"serve override '{key}' must be a boolean or 0/1 value")


def effective_serve_args(backend, overrides=None):
    """Merge validated .h3-serve.json overrides without ever changing the card topology."""
    args = serve_defaults(backend)
    for key, value in (overrides or {}).items():
        args[key] = _validate_override(key, value)
    return args


def validate_devices(devices):
    """Require exactly SPEC['devices'] unique same-backend identities, in order."""
    if not isinstance(devices, list) or len(devices) != SPEC["devices"]:
        raise ValueError(f"devices must list exactly {SPEC['devices']} device identities")
    if any(not isinstance(item, str) or not item for item in devices):
        raise ValueError("device identities must be non-empty strings")
    if all(_NPU_RE.fullmatch(item) for item in devices):
        backend, keys = "ascend", {int(d[4:]) for d in devices}
    elif all(_GPU_RE.fullmatch(item) for item in devices):
        backend, keys = "cuda", {d.lower() for d in devices}
    else:
        raise ValueError("devices must all be npu:<id> or all be GPU UUIDs from nvidia-smi")
    if len(keys) != len(devices):
        raise ValueError("device identities must be unique")
    return backend


def metric_value(value, *, allow_inf=False):
    """Accept finite JSON numbers; quality PSNR may also be the string 'inf'."""
    if allow_inf and value == "inf":
        return math.inf
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    expected = "a finite number" + (", or 'inf'" if allow_inf else "")
    raise ValueError(f"expected {expected}: {value!r}")


def quality_reasons(thresholds, *, determinism_psnr_db, psnr_db, ssim, audio_ok=True):
    """The single frozen quality decision shared by measurement and offline evaluation."""
    reasons = []
    if not audio_ok:
        reasons.append("audio_mismatch")
    if thresholds["require_deterministic"] and determinism_psnr_db != "inf":
        reasons.append("nondeterministic")
    if metric_value(psnr_db, allow_inf=True) < thresholds["psnr_db"]:
        reasons.append("psnr_below_threshold")
    if metric_value(ssim) < thresholds["ssim"]:
        reasons.append("ssim_below_threshold")
    return reasons


def read_patch(path):
    try:
        patch = ast.literal_eval(Path(path).read_text(encoding="utf-8"))
        if isinstance(patch, str) and (not patch or patch.startswith("diff --git ")):
            return patch.encode("utf-8")
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        pass
    raise PatchError("invalid_patch_encoding", "Expected a Git patch encoded as one string literal")


def static_patch_result(candidate, reason):
    return {"status": "candidate_failure", "verdict": "FAIL", "reason": reason,
            "candidate_sha256": sha_file(candidate), "eligible": False, "score": None}


def _allowed_patch_path(rel):
    return rel == SERVE_OVERRIDE or (
        rel.startswith(PATCH_SCOPE) and not rel.endswith(DISALLOWED_SUFFIXES)
        and not any(p == ".." or p.endswith(".egg-info") for p in Path(rel).parts))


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
        # Raw records already include both file modes and the name. Do not diff twice.
        raw = git("diff", "--cached", "--no-renames", "--raw", "-z")
        if raw.returncode:
            raise RuntimeError("git diff --cached --raw failed")
        if not raw.stdout:
            raise PatchError("patch_apply_failed")
        fields = iter(raw.stdout.rstrip(b"\0").split(b"\0"))
        for header, name in zip(fields, fields, strict=True):
            rel = os.fsdecode(name)
            target = engine / rel
            modes = header.removeprefix(b":").split()[:2]
            if (not _allowed_patch_path(rel) or target.is_symlink()
                    or not set(modes) <= {b"000000", b"100644", b"100755"}):
                raise PatchError("patch_scope_violation")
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
    for key, value in requested.items():
        _validate_override(key, value)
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
    """Validate the reference and recompute its medians without device libraries."""
    path = Path(reference) / "reference.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing reference.json in the reference directory")
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict) or doc.get("schema_version") != 1:
        raise ValueError("Invalid reference schema")
    for key in ("host", "runtime_id", "workload_sha256", "model_revision"):
        if not isinstance(doc.get(key), str) or not doc[key]:
            raise ValueError(f"reference.json lacks provenance field {key}")
    if doc["model_revision"] != SPEC["model_revision"]:
        raise ValueError("reference.json was produced for another model revision")
    if doc["workload_sha256"] != workload_sha256():
        raise ValueError("reference.json was produced for another workload")
    if doc.get("serve_args") != serve_defaults(validate_devices(doc.get("devices"))):
        raise ValueError("reference.json serve_args disagree with the frozen defaults")
    build = doc.get("build")
    if (not isinstance(build, dict) or build.get("commit") != SPEC["revision"]
            or not isinstance(build.get("describe"), str)):
        raise ValueError("reference.json lacks the pinned baseline build commit")
    for key in ("e2e", "audio_sha256", "reference_videos"):
        if not isinstance(doc.get(key), dict) or doc[key].keys() != SCENARIOS.keys():
            raise ValueError(f"reference.json needs {key} for exactly the declared scenarios")
    doc["layouts"] = {}
    for name in SCENARIOS:
        value, digest = doc["e2e"][name], doc["audio_sha256"][name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"reference.json needs a finite positive e2e value for {name}")
        if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
            raise ValueError(f"reference.json needs a decoded PCM sha256 for {name}")
        rel = doc["reference_videos"][name]
        if (not isinstance(rel, str) or Path(rel).is_absolute() or ".." in Path(rel).parts
                or (reference / rel).is_symlink() or not (reference / rel).is_file()):
            raise ValueError(f"missing retained reference video for {name}")
        measured, doc["layouts"][name] = read_measurement(reference, name, digest)
        if measured is None:
            raise ValueError(f"Incomplete or unstable reference measurement for {name}")
        if measured["median_s"] != value:
            raise ValueError(f"Recorded reference timing disagrees with samples for {name}")
    return doc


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


def check_inputs(args):
    if not 1 <= args.port <= 65534 or args.health_timeout <= 0:
        raise ValueError("--port must be in 1..65534 and --health-timeout must be positive")
    for key in ("repo", "model", "reference"):
        path = getattr(args, key)
        if path is not None and not path.is_dir():
            raise ValueError(f"--{key} must be an existing directory")
    commit = SPEC["revision"]
    rev = subprocess.run(["git", "-C", args.repo, "rev-parse", "--verify", f"{commit}^{{commit}}"],
                         capture_output=True, text=True, timeout=30)
    if rev.returncode or rev.stdout.strip() != commit:
        raise ValueError(f"--repo does not contain the pinned baseline commit {commit}")
    if args.reference:
        return reference_static(args.reference)


def validate_arguments(arguments):
    args = parser().parse_args(arguments)
    check_inputs(args)
    for name in SPEC["model_sha256"]:
        if not (args.model / name).is_file():
            raise ValueError(f"--model lacks pinned asset {name}")
    return {"repo": str(args.repo.resolve()), "model": str(args.model.resolve()),
            "reference": str(args.reference.resolve()), "tier": args.tier, "port": args.port,
            "health_timeout": args.health_timeout,
            "reference_files": collect_tree_hashes(args.reference)}


def arguments(candidate, output, settings):
    return ["--candidate", str(candidate), "--output-dir", str(output),
            "--repo", settings["repo"], "--model", settings["model"],
            "--reference", settings["reference"], "--tier", settings["tier"],
            "--port", str(settings["port"]),
            "--health-timeout", str(settings["health_timeout"])]


def _verify_snapshot(output, candidate):
    identity = json.loads((output / "identity.json").read_bytes())
    if not isinstance(identity, dict) or set(identity) != {"candidate.py", *TASK_FILES}:
        raise ValueError("Missing evaluated source identities")
    if identity["candidate.py"] != sha_file(candidate):
        raise ValueError("Task result is bound to another candidate")
    if collect_tree_hashes(output / "snapshot") != identity:
        raise ValueError("Evaluated source snapshot changed")
    if any(sha_file(TASK_DIR / name) != identity[name] for name in TASK_FILES):
        raise ValueError("Evaluated task differs from the frozen task")


def audio_digest(mp4):
    """Return the PCM digest only when the stream and decoded layout agree."""
    if not isinstance(mp4, dict) or mp4.get("valid_decode") is not True:
        return None
    digest = mp4.get("audio_sha256")
    audio = mp4.get("audio")
    if (mp4.get("has_audio") is not True
            or not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest)
            or not isinstance(audio, dict)
            or audio.get("complete") is not True
            or type(audio.get("channels")) is not int or audio["channels"] <= 0
            or type(audio.get("sample_rate")) is not int or audio["sample_rate"] <= 0
            or type(audio.get("samples")) is not int or audio["samples"] <= 0
            or not isinstance(audio.get("layout"), str) or not audio["layout"]):
        return None
    layout = mp4.get("layout")
    if (not isinstance(layout, dict) or layout.get("sample_rate") != audio["sample_rate"]
            or layout.get("channels") != audio["channels"]
            or layout.get("channel_layout") != audio["layout"]):
        return None
    return digest


def read_measurement(output, name, digest, layout=None):
    """Validate both phases against the same evidence; derive layout only for a reference."""
    path = output / "raw" / f"{name}_measure.json"
    if not path.is_file():
        raise ValueError(f"Missing measurement evidence for scenario {name}")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or data.get("scenario") != name:
        raise ValueError(f"Measurement evidence does not belong to scenario {name}")
    measurement = SPEC["measurement"]
    warmups, runs = data.get("warmups"), data.get("runs")
    if (not isinstance(warmups, list) or not isinstance(runs, list)
            or len(warmups) != measurement["warmups"]
            or len(runs) != measurement["runs"]):
        return None, layout
    if layout is None:
        first = runs[0].get("mp4") if isinstance(runs[0], dict) else None
        if audio_digest(first) != digest:
            raise ValueError(f"Invalid reference media for {name}")
        layout = first["layout"]
        request, spec = SPEC["request"], SCENARIOS[name]
        if (layout.get("width") != request["width"] or layout.get("height") != request["height"]
                or layout.get("fps") != str(spec["fps"] or 24)
                or type(layout.get("frames")) is not int or layout["frames"] <= 0
                or layout["frames"] != SPEC["quality"]["expected_frames"][name]):
            raise ValueError(f"Wrong reference video layout for {name}")
    for record in (*warmups, *runs):
        mp4 = record.get("mp4") if isinstance(record, dict) else None
        if audio_digest(mp4) != digest or mp4.get("layout") != layout:
            return None, layout
        if record.get("rc") != 0 or record.get("http_code") != 200:
            raise ValueError(f"Timing evidence for {name} has an invalid response")
    samples = [metric_value(r.get("e2e_s")) for r in runs]
    if min(samples) <= 0:
        raise ValueError(f"Invalid timing sample for {name}")
    return {"median_s": statistics.median(samples), "samples_s": samples}, layout


def quality_decision(thresholds, name, reference, records, metrics):
    """Use identical media and metric rules during measurement and offline replay."""
    layout = reference["layouts"][name]
    valid = [r["mp4"].get("valid_decode") is True and r["mp4"].get("layout") == layout
             for r in records]
    if valid in ([False], [True, False]):
        return {"failure": "candidate_failure", "determinism_psnr_db": None, "psnr_db": None,
                "ssim": None, "passed": False, "reasons": ["invalid_output"]}
    if valid != [True, True] or metrics.get("failure"):
        raise ValueError(f"Quality rejection for {name} disagrees with run evidence")
    if any(r.get("rc") != 0 or r.get("http_code") != 200 for r in records):
        raise ValueError(f"Invalid quality response for {name}")
    scores = {k: metrics.get(k) for k in ("determinism_psnr_db", "psnr_db", "ssim")}
    try:
        for key, value in scores.items():
            number = metric_value(value, allow_inf=key != "ssim")
            if not (-1 <= number <= 1 if key == "ssim" else number >= 0):
                raise ValueError(f"{key} out of range")
    except ValueError as error:
        raise ValueError(f"Invalid quality metric for {name}: {error}") from None
    audio_ok = all(audio_digest(r["mp4"]) == reference["audio_sha256"][name] for r in records)
    reasons = quality_reasons(thresholds, **scores, audio_ok=audio_ok)
    return {**scores, "passed": not reasons, "reasons": reasons}


def _evaluate_quality(output, tier, reference):
    doc = json.loads((output / "quality.json").read_bytes())
    policy = {"dataset": SPEC["quality"]["dataset"], "tier": tier,
              "thresholds": SPEC["quality"]["tiers"][tier]}
    if any(doc.get(k) != v for k, v in policy.items()):
        raise ValueError("Quality evidence does not match the frozen policy")
    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, dict) or set(scenarios) != set(SCENARIOS):
        raise ValueError("Quality evidence does not cover every scenario")
    results = {}
    for name, entry in scenarios.items():
        records = []
        for index in (1, 2):
            path = output / "raw" / f"{name}_quality{index}.json"
            if not path.exists():
                continue
            raw = json.loads(path.read_bytes())
            runs = raw.get("runs")
            if (raw.get("scenario") != name or not isinstance(runs, list) or len(runs) != 1
                    or len(records) != index - 1 or not isinstance(runs[0], dict)):
                raise ValueError(f"Invalid quality run {index} for {name}")
            records.extend(runs)
        if not isinstance(entry, dict) or type(entry.get("passed")) is not bool:
            raise ValueError(f"Invalid quality decision for {name}")
        decision = quality_decision(policy["thresholds"], name, reference, records, entry)
        if not decision.items() <= entry.items():
            raise ValueError(f"Quality decision for {name} disagrees with its metrics")
        decision.pop("failure", None)
        results[name] = decision
    passed = all(entry["passed"] for entry in results.values())
    if doc.get("passed") is not passed:
        raise ValueError("Overall quality decision disagrees with scenario evidence")
    return {**policy, "scenarios": results, "passed": passed}


def timing_gate(output, reference):
    scenarios, failed = {}, []
    for name in SCENARIOS:
        sample, _ = read_measurement(output, name, reference["audio_sha256"][name],
                                     reference["layouts"][name])
        if not sample:
            failed.append(name)
            scenarios[name] = {"failure": "candidate_failure"}
            continue
        ratio = sample["median_s"] / reference["e2e"][name]
        scenarios[name] = {**sample, "ratio": ratio, "over_cap": ratio / SPEC["measurement"]["cap"]}
    if failed:
        return {"scenarios": scenarios, "reason": "invalid_output_" + ",".join(sorted(failed)),
                "speedup": None, "gate_ratio": None, "violations": []}
    gate = max(s["over_cap"] for s in scenarios.values())
    violations = sorted(n for n, entry in scenarios.items() if entry["over_cap"] > 1)
    return {"scenarios": scenarios, "gate_ratio": gate, "speedup": 1 / gate,
            "violations": violations,
            "reason": "cap_exceeded_" + ",".join(violations) if violations else None}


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
    result = {"revision": reference_doc["build"]["commit"], "candidate_sha256": sha_file(candidate),
              "patch_sha256": hashlib.sha256(patch).hexdigest(),
              "reference_sha256": reference_files["reference.json"], "quality_passed": None,
              **timing_gate(output, reference_doc)}
    if not result["reason"]:
        quality = _evaluate_quality(output, settings["tier"], reference_doc)
        result.update(quality=quality, quality_passed=quality["passed"])
        rejected = sorted(n for n, item in quality["scenarios"].items() if not item["passed"])
        if rejected:
            result["reason"] = "quality_rejected_" + ",".join(rejected)
    if result["reason"]:
        return {**result, "status": "candidate_failure", "verdict": "FAIL",
                "score": None, "eligible": False}
    return {**result, "status": "completed", "verdict": "PASS", "reason": "completed",
            "score": result["speedup"], "eligible": bool(patch) and result["speedup"] > 1}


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
