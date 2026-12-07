"""Qualify scoped scoring on retained baseline media before statistical admission.

No new media are generated. Primary scopes match the online layout; a second
partition changes batch size and reverses metadata/video order. Every bounded
request count and the reconstructed original total must equal the full result.
This is empirical qualification of the frozen scorer on the baseline corpus,
not a proof of invariance on all possible future media.
"""

import os
import random
import shutil
from collections import Counter

from .artifacts import atomic_write_json, sha256
from .validators import vbench, vbench_context
from .validators import vbench_sequential as seq
from .video_quality import run_stage


def _binding(plan, baseline):
    return {"method": "retained-media-batch-equivalence-v1", "protocol_sha256": vbench.digest(plan),
            "baseline_identity": vbench.read(baseline / "identity.json"),
            "baseline_evidence_sha256": sha256(baseline / "completed.json"),
            "scoring_context_sha256": vbench.digest(plan["scoring_context"])}


def _cases(plan):
    _, _, order = seq.layout(plan)
    random.Random(plan["selection_seed"]).shuffle(order)
    cases = [{**scope, "variant": "online_layout", "reverse": False}
             for scope in seq.blocks(plan, order)]
    bounded = plan["sequential"]["bounded_dimensions"]
    ids = set().union(*(set(vbench.expected_dimension_requests(plan, d)) for d in bounded))
    reversed_ids = [r["id"] for r in reversed(plan["requests"]) if r["id"] in ids]
    size = plan["sequential"]["batch_size"] // 2 + 1
    if size == plan["sequential"]["batch_size"]:
        size += 1
    for start in range(0, len(reversed_ids), size):
        subset = reversed_ids[start:start + size]
        dimensions = [d for d in bounded
                      if set(subset) & set(vbench.expected_dimension_requests(plan, d))]
        cases.append({"request_ids": subset, "dimensions": dimensions,
                      "variant": "alternate_size_reverse_order", "reverse": True})
    return cases


def _metadata(plan, baseline, scope):
    by_prompt, outputs = {}, {}
    for request in plan["requests"]:
        if request["id"] in scope["request_ids"]:
            payload = vbench.read(baseline / ("generate-" + request["id"] + ".json"))
            output = payload["output"]
            outputs[output] = request["id"]
            by_prompt.setdefault(request["prompt"], []).append(output)
    metadata = [{**entry, "video_list": by_prompt[entry["prompt_en"]]}
                for entry in plan["metadata"] if entry["prompt_en"] in by_prompt]
    if scope["reverse"]:
        metadata.reverse()
        metadata = [{**entry, "video_list": list(reversed(entry["video_list"]))}
                    for entry in metadata]
    return metadata, outputs


def _receipt(directory, stage):
    receipt = vbench.read(directory / "steps" / stage / "execution.json")
    if (not isinstance(receipt, dict) or receipt.get("status") != "completed"
            or receipt.get("returncode") != 0
            or receipt.get("cleanup_verified") is not True):
        raise ValueError("Scorer qualification worker lacks confirmed completion/cleanup")


def _compare(plan, baseline, directory, count, *, reject_current_only=False):
    """Recompute qualification from raw retained scores; never trust a PASS flag."""
    base_raw, base_values = seq.full_values(plan, baseline)
    binding = vbench.read(baseline / "identity.json")
    exact, _, _ = seq.layout(plan)
    exact_scores, primary_values = {}, {d: {} for d in base_values}
    cases = _cases(plan)
    if type(count) is not int or not 1 <= count <= len(cases):
        raise ValueError("Invalid qualification completed-case count")
    inspected = ([(count - 1, cases[count - 1])] if reject_current_only
                 else enumerate(cases[:count]))
    for index, scope in inspected:
        path = directory / "scopes" / f"{index:06d}.json"
        expected_meta, outputs = _metadata(plan, baseline, scope)
        if (vbench.read(path) != scope
                or vbench.read(path.with_suffix(".metadata.json")) != expected_meta):
            raise ValueError("Qualification scope/metadata differs from the frozen baseline")
        stage = f"qualify-{index:06d}"
        _receipt(directory, stage)
        raw = vbench.read(directory / "steps" / stage / "result.json")
        if (not isinstance(raw, dict) or raw["identity"] != binding
                or raw["scoring_context"] != plan["scoring_context"]
                or raw["media_contract_passed"] is not True
                or not isinstance(raw["dimensions"], dict)
                or set(raw["dimensions"]) != set(scope["dimensions"])):
            raise ValueError("Qualification scorer context, media or identity mismatch")
        row_ids = {}
        for dim, result in raw["dimensions"].items():
            if not isinstance(result, list) or len(result) != 2 or not vbench.finite(result[0]):
                raise ValueError("Invalid qualification dimension score")
            row_ids[dim] = [outputs[row["video_path"]] for row in result[1]]
            expected = vbench.expected_dimension_requests(plan, dim)
            expected = Counter({key: n for key, n in expected.items()
                                if key in scope["request_ids"]})
            if Counter(row_ids[dim]) != expected:
                raise ValueError("Qualification observations lack complete scope coverage")
        try:
            values = seq.count_rows(plan, raw["dimensions"], row_ids)
        except ValueError as error:
            return {"qualified": False, "reason": "bounded_reducer_contract_mismatch",
                    "detail": str(error), "case": index}
        for dim, rows in values.items():
            if any(value != base_values[dim][key] for key, value in rows.items()):
                return {"qualified": False, "reason": "per_request_counts_depend_on_batch_or_order",
                        "case": index, "dimension": dim}
            if scope["variant"] == "online_layout":
                if set(primary_values[dim]) & set(rows):
                    raise ValueError("Duplicated primary qualification observations")
                primary_values[dim].update(rows)
        for dim in exact:
            if dim in raw["dimensions"]:
                if raw["dimensions"][dim][0] != base_raw[dim][0]:
                    return {"qualified": False, "reason": "exact_dimension_changed_under_scope",
                            "case": index, "dimension": dim}
                exact_scores[dim] = raw["dimensions"][dim]
    if reject_current_only:
        return None  # One matching case can reject a mismatch, never qualify the scorer.
    if count != len(cases):
        raise ValueError("Qualification is incomplete without a demonstrated mismatch")
    if set(exact_scores) != set(exact) or primary_values != base_values:
        raise ValueError("Qualification does not cover the complete original target")
    reconstructed = {d: exact_scores[d] if d in exact_scores else
                     [float(sum(primary_values[d].values()) / len(primary_values[d])), []]
                     for d in vbench.DIMENSIONS}
    total = vbench.aggregate(plan, reconstructed)["total"]
    if total != vbench.aggregate(plan, base_raw)["total"]:
        return {"qualified": False, "reason": "reconstructed_total_differs_from_full"}
    return {"qualified": True, "reason": "retained_baseline_batch_equivalence",
            "cases": len(cases), "reconstructed_total": total,
            "scope": "frozen_scorer_and_retained_baseline_corpus"}


def inspect(plan, baseline, directory):
    """Caller verifies full baseline evidence first. This method launches nothing."""
    completed = vbench.read(directory / "completed.json")
    if (not isinstance(completed, dict) or completed["identity"] != _binding(plan, baseline)
            or vbench.read(directory / "identity.json") != completed["identity"]):
        raise ValueError("Scorer qualification belongs to another protocol/scorer/baseline corpus")
    evidence = completed["evidence"]
    count = completed["cases_completed"]
    if (not isinstance(evidence, dict) or not evidence or type(count) is not int
            or not 1 <= count <= len(_cases(plan))):
        raise ValueError("Invalid scorer qualification evidence manifest")
    required = {"identity.json"}
    for index in range(count):
        required.update({f"scopes/{index:06d}.json", f"scopes/{index:06d}.metadata.json",
                         f"steps/qualify-{index:06d}/execution.json",
                         f"steps/qualify-{index:06d}/result.json"})
    if not required <= set(evidence):
        raise ValueError("Missing retained qualification evidence")
    for name, checksum in evidence.items():
        path = directory / name
        if (path.is_symlink() or not path.resolve().is_relative_to(directory.resolve())
                or sha256(path) != checksum):
            raise ValueError("Retained scorer qualification evidence changed")
    result = _compare(plan, baseline, directory, completed["cases_completed"])
    if result != completed["assessment"]:
        raise ValueError("Qualification flag disagrees with raw retained scoring")
    return result


def qualify(plan, protocol, source, baseline, cache, *, launch, deadline):
    """Cache baseline-media qualification; failures never authorize statistical PASS."""
    from .video_quality_sequential import _frozen

    binding = _binding(plan, baseline)
    directory = cache / ("scorer-qualification-" + vbench.digest(binding))
    directory.mkdir(parents=True, exist_ok=True)
    _frozen(directory / "identity.json", binding)
    if (directory / "completed.json").is_file():
        return directory, inspect(plan, baseline, directory)
    for index, scope in enumerate(_cases(plan)):
        path = directory / "scopes" / f"{index:06d}.json"
        metadata, outputs = _metadata(plan, baseline, scope)
        # Online execution must not open old absolute paths from a relocated cache.
        by_id = {r["id"]: r for r in plan["requests"]}
        for output, key in outputs.items():
            if os.path.realpath(output) != os.path.realpath(baseline / by_id[key]["media"]):
                raise ValueError("Requalify relocated baseline media before online scoring")
        _frozen(path, scope)
        _frozen(path.with_suffix(".metadata.json"), metadata)
        scratch = directory / f"scratch-{index:06d}"
        argv = vbench_context.scorer_command(
            protocol, ("--protocol", str(protocol), "--run", str(baseline),
                       "--scope", str(path), "--result", "{result}"),
            python=plan["scorer_python"], scratch=scratch)
        run_stage(source, vbench.read(baseline / "identity.json"), directory,
                  f"qualify-{index:06d}", argv, protocol=protocol, launch=launch, deadline=deadline,
                  environment=vbench_context.worker_environment(plan, scratch))
        result = _compare(plan, baseline, directory, index + 1, reject_current_only=True)
        if result is not None:
            break  # A demonstrated mismatch needs no more qualification scoring.
    if result is None:
        result = _compare(plan, baseline, directory, len(_cases(plan)))
    atomic_write_json(directory / "completed.json",
                      {"identity": binding, "assessment": result,
                       "cases_completed": index + 1,
                       "evidence": vbench.files_identity(directory)})
    return directory, inspect(plan, baseline, directory)


def retain(source, target):
    """Retain the immutable certificate and its raw scores inside candidate evidence."""
    record = vbench.read(source / "completed.json")
    for name, checksum in {**record["evidence"],
                           "completed.json": sha256(source / "completed.json")}.items():
        output = target / name
        output.parent.mkdir(parents=True, exist_ok=True)
        if not output.exists():
            try:
                os.link(source / name, output)
            except OSError:
                shutil.copyfile(source / name, output)
        if sha256(output) != checksum:
            raise ValueError("Retained scorer qualification changed")
