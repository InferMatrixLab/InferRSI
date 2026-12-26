"""Pure fixed-target VBench protocol and retained-evidence assessment.

Dimension reducers run upstream on the entire selected target. In particular,
this module never averages batch scores or invents bounds for early stopping.
"""

import ast
import hashlib
import json
import math
import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

from ..artifacts import sha256
from .video import MediaContract

DIMENSIONS = (
    "subject_consistency", "background_consistency", "temporal_flickering",
    "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
    "object_class", "multiple_objects", "human_action", "color", "spatial_relationship",
    "scene", "appearance_style", "temporal_style", "overall_consistency",
)
VERSION = "vbench-fixed-target-v1"


def evaluator_identity():
    root = Path(__file__).parents[1]
    return {name: sha256(root / name) for name in (
        "validators/vbench.py", "validators/vbench_context.py", "validators/vbench_device.py",
        "validators/video.py",
        "video_quality.py",
        "confidence_sequence.py", "validators/vbench_sequential.py", "video_quality_sequential.py",
        "video_quality_qualification.py",
        "validators/video_rules.py", "validators/vbench_color.py", "video_quality_gates.py",
        "video_quality_generation.py",
    )}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_object(path):
    value = read(path)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object in quality evidence")
    return value


def files_identity(root):
    """Hash regular resources, excluding interpreter caches, never following links."""
    root = Path(root)
    paths = [p for p in root.rglob("*") if "__pycache__" not in p.parts
             and p.suffix != ".pyc"]
    if root.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError("Quality inputs must not contain symbolic links")
    result = {p.relative_to(root).as_posix(): sha256(p) for p in paths if p.is_file()}
    if not result:
        raise ValueError("Empty quality inputs")
    return result


def executable_files_identity(root):
    """Bind contents and POSIX execute bits; ignore sealing's write-bit changes."""
    root = Path(root)
    return {name: {"sha256": checksum, "execute_bits": (root / name).stat().st_mode & 0o111}
            for name, checksum in files_identity(root).items()}


def protocol_resources_identity(root):
    resources = executable_files_identity(root)
    for name in ("quality.json", "resources.json"):
        resources.pop(name, None)
    return resources


def normalization(source):
    """Read upstream scoring constants as literals without executing caller code."""
    names = {"NORMALIZE_DIC", "DIM_WEIGHT", "QUALITY_LIST", "SEMANTIC_LIST",
             "QUALITY_WEIGHT", "SEMANTIC_WEIGHT"}
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    result[target.id] = ast.literal_eval(node.value)
    if set(result) != names:
        raise ValueError("Unsupported VBench normalization constants")
    groups = result["QUALITY_LIST"] + result["SEMANTIC_LIST"]
    if (len(groups) != len(DIMENSIONS)
            or set(groups) != {name.replace("_", " ") for name in DIMENSIONS}):
        raise ValueError("Expected the classic 16-dimension VBench scoring profile")
    for name in groups:
        limits = result["NORMALIZE_DIC"][name]
        lo, hi, weight = limits["Min"], limits["Max"], result["DIM_WEIGHT"][name]
        if not all(finite(x) for x in (lo, hi, weight)) or hi <= lo or weight <= 0:
            raise ValueError("Invalid VBench normalization")
    if any(not finite(result[name]) or result[name] <= 0
           for name in ("QUALITY_WEIGHT", "SEMANTIC_WEIGHT")):
        raise ValueError("Invalid VBench group weights")
    return result


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def make_plan(metadata, scoring, *, prompt_count, seed_count=1, first_seed=0,
              selection_seed, max_loss_pct, generation, media_contract, provenance,
              allow_missing_dimensions=False):
    if (type(prompt_count) is not int or prompt_count < 1
            or type(seed_count) is not int or seed_count < 1
            or type(first_seed) is not int or first_seed < 0
            or type(selection_seed) is not int):
        raise ValueError("Positive prompt/seed counts and explicit integer seeds are required")
    if not finite(max_loss_pct) or not 0 <= max_loss_pct < 100:
        raise ValueError("An explicit quality loss percent in [0, 100) is required")
    MediaContract(**media_contract)
    if not isinstance(generation, dict) or not generation or not provenance:
        raise ValueError("Freeze generation configuration and model/scorer provenance")
    if not isinstance(metadata, list) or not metadata:
        raise ValueError("Expected VBench metadata entries")
    for entry in metadata:
        if (not isinstance(entry.get("prompt_en"), str) or not entry["prompt_en"]
                or not isinstance(entry.get("dimension"), list)
                or not entry["dimension"] or set(entry["dimension"]) - set(DIMENSIONS)):
            raise ValueError("Unsupported VBench metadata")
    prompts = sorted({entry["prompt_en"] for entry in metadata})
    if prompt_count > len(prompts):
        raise ValueError("prompt_count exceeds the source's unique prompts")
    random.Random(selection_seed).shuffle(prompts)
    prompts = prompts[:prompt_count]
    selected = [entry for entry in metadata if entry["prompt_en"] in set(prompts)]
    if (not allow_missing_dimensions
            and set().union(*(set(e["dimension"]) for e in selected)) != set(DIMENSIONS)):
        raise ValueError("Selected target does not cover all 16 dimensions; increase prompt_count")
    seeds = list(range(first_seed, first_seed + seed_count))
    requests = []
    for prompt in prompts:
        human_action = any("human_action" in e["dimension"] for e in selected
                           if e["prompt_en"] == prompt)
        for slot, seed in enumerate(seeds):
            # The upstream human-action scorer reads the action from the basename.
            name = f"{prompt}-{slot}.mp4" if human_action else "video.mp4"
            if "/" in name or "\\" in name or "\x00" in name:
                raise ValueError("Unsafe prompt for upstream human-action filenames")
            ordinal = len(requests)
            requests.append({"id": f"{ordinal:06d}", "ordinal": ordinal, "prompt": prompt,
                             "seed": seed, "slot": slot,
                             "media": f"media/{ordinal:06d}/{name}"})
    return {**({"missing_dimension_policy": "baseline_available"}
               if allow_missing_dimensions else {}),
            "schema_version": 1, "protocol": VERSION,
            "evaluator_identity": evaluator_identity(),
            "evaluation_scope": "custom_vbench_target", "official_standard": False,
            "source_metadata_sha256": digest(metadata), "metadata": selected,
            "requests": requests, "prompt_count": prompt_count, "seed_count": seed_count,
            "seeds": seeds, "selection_seed": selection_seed,
            "generation": generation, "media_contract": media_contract,
            "provenance": provenance, "scoring": scoring,
            "max_loss_pct": max_loss_pct, "threshold_source": "explicit_user",
            "assessment_basis": "full_target_measurement",
            "statistical_risk": {"status": "not_used", "spent": 0}}


def aggregate(plan, results, *, dimensions=None):
    if set(results) != set(DIMENSIONS):
        raise ValueError("Missing or extra VBench dimensions")
    scoring = plan["scoring"]
    partial = plan.get("missing_dimension_policy") == "baseline_available"
    selected = set(DIMENSIONS if dimensions is None else dimensions)
    if not selected <= set(DIMENSIONS):
        raise ValueError("Unknown comparison dimension")
    normalized = {}
    for dimension, result in results.items():
        if not isinstance(result, list) or len(result) != 2:
            raise ValueError("Invalid upstream dimension score")
        if result[0] is None and partial and dimensions is None:
            continue
        if dimension not in selected:
            continue
        if not finite(result[0]):
            raise ValueError("Unavailable comparison dimension: " + dimension)
        name = dimension.replace("_", " ")
        bounds = scoring["NORMALIZE_DIC"][name]
        normalized[name] = ((result[0] - bounds["Min"]) / (bounds["Max"] - bounds["Min"])
                            * scoring["DIM_WEIGHT"][name])
    groups = {}
    for group in ("QUALITY", "SEMANTIC"):
        dimensions = scoring[group + "_LIST"]
        available = [name for name in dimensions if name in normalized]
        groups[group.lower()] = (sum(normalized[name] for name in available)
                                 / sum(scoring["DIM_WEIGHT"][name] for name in available)
                                 if available else None)
    active = [name for name in ("QUALITY", "SEMANTIC") if groups[name.lower()] is not None]
    total = (sum(groups[name.lower()] * scoring[name + "_WEIGHT"] for name in active)
             / sum(scoring[name + "_WEIGHT"] for name in active) if active else None)
    if not all(finite(value) for value in (*groups.values(), total) if value is not None):
        raise ValueError("Nonfinite aggregate")
    return {**groups, "total": total, "dimensions": {name: value[0]
                                                     for name, value in results.items()},
            **({"available_dimensions": [d for d in DIMENSIONS
                                         if d.replace("_", " ") in normalized],
                "omitted_dimensions": [d for d in DIMENSIONS
                                       if d.replace("_", " ") not in normalized]}
               if partial else {})}


def compare_aggregates(plan, baseline, candidate):
    """Use the immutable baseline's available dimensions on BOTH sides."""
    if plan.get("missing_dimension_policy") == "baseline_available":
        mask = baseline["available_dimensions"]
        if not mask:
            return {"verdict": "INCONCLUSIVE", "quality_passed": None,
                    "reason": "no_comparable_dimensions", "comparison_dimensions": []}
        missing = [d for d in mask if not finite(candidate["dimensions"].get(d))]
        if missing:
            return {"verdict": "INCONCLUSIVE", "quality_passed": None,
                    "reason": "candidate_dimension_unavailable", "missing_dimensions": missing,
                    "comparison_dimensions": mask}
        candidate = aggregate(plan, {d: [candidate["dimensions"][d], []] for d in DIMENSIONS},
                              dimensions=mask)
    if not finite(baseline["total"]) or baseline["total"] <= 0:
        raise ValueError("Relative quality loss requires a positive baseline aggregate")
    loss = ((Decimal(str(baseline["total"])) - Decimal(str(candidate["total"])))
            / Decimal(str(baseline["total"])) * 100)
    if not loss.is_finite():
        raise ValueError("Nonfinite relative quality loss")
    passed = loss <= Decimal(str(plan["max_loss_pct"]))
    return {"verdict": "PASS" if passed else "FAIL", "quality_passed": passed,
            "reason": "relative_loss_within_gate" if passed else "relative_loss_exceeds_gate",
            "baseline": baseline, "candidate": candidate, "relative_loss_pct": float(loss),
            "max_loss_pct": plan["max_loss_pct"],
            **({"comparison_dimensions": baseline["available_dimensions"]}
               if "available_dimensions" in baseline else {})}


def expected_dimension_requests(plan, dimension):
    requests = plan["requests"]
    return Counter(r["id"]
                   for entry in plan["metadata"] if dimension in entry["dimension"]
                   for r in requests if r["prompt"] == entry["prompt_en"])


def canonical_observations(plan, directory, identity):
    """Bind raw scorer rows to frozen request IDs without relocating raw output.

    Generation requests retain their original output strings as provenance. We
    compare those strings, never open them during assessment. Only relative media
    files within the supplied evidence directory are read, so a retained copy can
    be assessed without the original execution/cache directory or its host OS.
    """
    outputs, videos_by_prompt = {}, {}
    for request in plan["requests"]:
        payload = read(directory / ("generate-" + request["id"] + ".json"))
        if not isinstance(payload, dict):
            raise ValueError("Invalid retained generation request")
        output = payload.get("output")
        expected = {**request, "generation": plan["generation"], "identity": identity,
                    "output": output}
        if (payload != expected or not isinstance(output, str) or not output
                or output in outputs):
            raise ValueError("Invalid or duplicated retained generation request")
        outputs[output] = request["id"]
        videos_by_prompt.setdefault(request["prompt"], []).append(output)
    expected_metadata = [{**entry, "video_list": videos_by_prompt[entry["prompt_en"]]}
                         for entry in plan["metadata"]]
    if read(directory / "metadata.json") != expected_metadata:
        raise ValueError("Retained scoring metadata differs from the frozen generation requests")
    raw_path = directory / "steps/score/result.json"
    scored = read(raw_path)
    if (not isinstance(scored, dict) or scored.get("identity") != identity
            or scored.get("media_contract_passed") is not True
            or scored.get("scoring_context") != plan["scoring_context"]):
        raise ValueError("Scorer identity, actual scoring context or media integrity mismatch")
    results = scored["dimensions"]
    aggregate(plan, results)
    dimensions = {}
    for dimension in DIMENSIONS:
        rows = results[dimension][1]
        if not isinstance(rows, list):
            raise ValueError("Invalid dimension observation list")
        expected = expected_dimension_requests(plan, dimension)
        if not expected and results[dimension] != [None, []]:
            raise ValueError("Score outside the selected target: " + dimension)
        if (dimension == "color" and plan.get("missing_dimension_policy")
                and "color" in scored.get("conditional_coverage", {})):
            from . import vbench_color

            values = vbench_color.validate(results[dimension], scored["conditional_coverage"][
                "color"], outputs, expected)
            dimensions[dimension] = [key for key, _, _ in values]
            continue
        if results[dimension][0] is None and expected:
            raise ValueError("Missing required observations for undefined dimension")
        try:
            ids = [outputs[row["video_path"]] for row in rows]
        except (KeyError, TypeError) as error:
            raise ValueError("Scoring observation has no matching frozen request") from error
        if Counter(ids) != expected:
            raise ValueError("Missing, duplicated or unexpected dimension observations")
        dimensions[dimension] = ids
    return {"schema_version": 1, "identity": identity, "raw_result_sha256": sha256(raw_path),
            "dimensions": dimensions}


def inspect_run(plan, directory, identity):
    """Read only; every completion must belong to this execution identity."""
    if identity.get("protocol_sha256") != digest(plan):
        raise ValueError("Quality identity belongs to another frozen target protocol")
    record = read(directory / "completed.json")
    if not isinstance(record, dict) or record.get("identity") != identity:
        raise ValueError("Quality completion belongs to another attempt, phase or source")
    expected_files = record.get("evidence", {})
    if not isinstance(expected_files, dict) or not expected_files:
        raise ValueError("Missing quality evidence")
    for relative, expected in expected_files.items():
        path = directory / relative
        if (path.is_symlink() or not path.resolve().is_relative_to(directory.resolve())
                or sha256(path) != expected):
            raise ValueError("Quality evidence changed")
    from .vbench_device import validate_generation

    for request in plan["requests"]:
        result_path = directory / "steps" / ("generate-" + request["id"]) / "result.json"
        validate_generation(plan, read_object(result_path))
        media = request["media"]
        if (media not in expected_files
                or "generate-" + request["id"] + ".json" not in expected_files):
            raise ValueError("Missing target media or generation request")
    if plan.get("generation_mode") == "per_side":
        from ..video_quality_generation import inspect

        required_generation = {"generation-session.json", "steps/generation/result.json"}
        required_generation.update("steps/generate-" + r["id"] + "/result.json"
                                   for r in plan["requests"])
        if not required_generation <= expected_files.keys():
            raise ValueError("Missing shared-generation evidence")
        inspect(plan, directory, identity, [r["id"] for r in plan["requests"]])
        stages = ["generation", "score"]
    else:
        stages = ["generate-" + r["id"] for r in plan["requests"]] + ["score"]
    for stage in stages:
        relative = "steps/" + stage + "/execution.json"
        execution = read(directory / relative)
        if (relative not in expected_files or not isinstance(execution, dict)
                or execution.get("status") != "completed"
                or execution.get("returncode") != 0
                or execution.get("cleanup_verified") is not True):
            raise ValueError("Incomplete or unconfirmed quality execution")
    results_path = "steps/score/result.json"
    required = (results_path, "metadata.json", "observations.json")
    if any(name not in expected_files for name in required):
        raise ValueError("Missing retained score, metadata or canonical observations")
    scored = read(directory / results_path)
    if (not isinstance(scored, dict) or scored.get("identity") != identity
            or scored.get("media_contract_passed") is not True):
        raise ValueError("Scorer identity or media integrity mismatch")
    if read(directory / "observations.json") != canonical_observations(plan, directory, identity):
        raise ValueError("Canonical observations disagree with retained raw scoring evidence")
    return aggregate(plan, scored["dimensions"])


def assess(plan, baseline_dir, candidate_dir, baseline_identity, candidate_identity):
    if plan.get("quality_mode") == "gates":
        from ..video_quality_gates import assess as assess_gates

        return assess_gates(plan, baseline_dir, candidate_dir,
                            baseline_identity, candidate_identity)
    try:
        if (candidate_dir / "completed.json").is_file():
            record = read(candidate_dir / "completed.json")
            if isinstance(record, dict) and record.get("mode") == "sequential":
                from ..video_quality_sequential import assess_sequential

                return assess_sequential(plan, baseline_dir, candidate_dir,
                                         baseline_identity, candidate_identity)
    except (OSError, ValueError):
        pass  # The ordinary read-only inspector below reports invalid evidence.
    base = {"verdict": "INCONCLUSIVE", "quality_passed": None,
            "assessment_basis": "full_target_measurement",
            "evaluation_scope": plan["evaluation_scope"], "target_sha256": digest(plan),
            "planned": {"videos": len(plan["requests"]), "dimensions": len(DIMENSIONS)},
            "completed": coverage(plan, candidate_dir),
            "statistical_risk": plan["statistical_risk"]}
    try:
        if plan["evaluator_identity"] != evaluator_identity():
            raise ValueError("Quality evaluator differs from the frozen implementation")
        baseline = inspect_run(plan, baseline_dir, baseline_identity)
        candidate = inspect_run(plan, candidate_dir, candidate_identity)
        comparison = compare_aggregates(plan, baseline, candidate)
        allocation = candidate_dir / "risk-allocation.json"
        risk = {"status": "not_used", "spent": 0}
        if allocation.is_file():
            from ..video_quality_sequential import allocation_check

            risk = read(allocation)
            allocation_check(plan, candidate_identity, risk)
            if "risk-allocation.json" not in read(candidate_dir / "completed.json")["evidence"]:
                raise ValueError("Missing committed risk allocation evidence")
        return {**base, **comparison,
                "statistical_risk": risk,
                "completed": base["planned"],
                "baseline_identity": baseline_identity, "candidate_identity": candidate_identity}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return {**base, "reason": "incomplete_or_invalid_quality_evidence", "detail": str(error)}


def planned_coverage(plan):
    """Count each dimension in the selected metadata once, regardless of seed count."""
    dimensions = {dim for entry in plan["metadata"] for dim in entry["dimension"]}
    return {"videos": len(plan["requests"]), "dimensions": len(dimensions)}


def coverage(plan, directory):
    """Report confirmed generation separately from dimension scoring progress."""
    if plan.get("generation_mode") == "per_side":
        from ..video_quality_generation import inspect

        try:
            binding = read_object(directory / "identity.json")
            if binding.get("protocol_sha256") != digest(plan):
                raise ValueError("Generation belongs to another protocol")
            result = read_object(directory / "steps/generation/result.json")
            ids = inspect(plan, directory, binding, result["request_ids"])
            completed = sum((directory / request["media"]).is_file()
                            for request in plan["requests"][:len(ids)])
        except (OSError, ValueError, TypeError, KeyError):
            completed = 0
        return {"videos": completed, "dimensions": 0}
    completed = 0
    for request in plan["requests"]:
        try:
            receipt = read(directory / "steps" / ("generate-" + request["id"]) / "execution.json")
            if (isinstance(receipt, dict) and receipt.get("status") == "completed"
                    and receipt.get("returncode") == 0
                    and receipt.get("cleanup_verified") is True
                    and (directory / request["media"]).is_file()):
                completed += 1
        except (OSError, ValueError, TypeError):
            pass
    return {"videos": completed, "dimensions": 0}
