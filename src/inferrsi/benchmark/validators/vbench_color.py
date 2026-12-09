"""Audited VBench conditional-color observations; no invented score for an empty set."""

import hashlib
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

# Vchitect/VBench@fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490, normalized UTF-8/LF.
SOURCE_SHA256 = "03baffc12508fd7ce6c70a227d6794bbc7152c24ba2d2c447a816974466db3d7"


def audited(module):
    path = getattr(module, "__file__", None)
    return bool(path and hashlib.sha256(Path(path).read_text(encoding="utf-8").encode()).hexdigest()
                == SOURCE_SHA256)


def score(module, metadata, device, submodules, *, diagnostic=None):
    """Observe the original reducer. Only its proved empty final mean is handled.

    An error inside detection, decoding, or another arithmetic operation still
    propagates. Restoring the module functions is mandatory, even on failure.
    """
    entries = json.loads(Path(metadata).read_text(encoding="utf-8"))
    requested = [path for entry in entries if "color" in entry["dimension"]
                 for path in entry["video_list"]]
    original_load, original_check = module.load_video, module.check_generate
    current, observations = {}, []

    def load(path, *args, **kwargs):
        current["path"] = str(path)
        return original_load(path, *args, **kwargs)

    def check(color, target, predictions):
        eligible, correct = original_check(color, target, predictions)
        observations.append({"video_path": current["path"], "eligible_frames": eligible,
                             "correct_frames": correct, "frames": len(predictions)})
        if diagnostic is not None:
            diagnostic.parent.mkdir(parents=True, exist_ok=True)
            with diagnostic.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({**observations[-1], "color": color,
                                         "target_object": target, "predictions": predictions},
                                        ensure_ascii=False, default=str) + "\n")
        return eligible, correct

    module.load_video, module.check_generate = load, check
    try:
        try:
            result = module.compute_color(str(metadata), device, submodules)
        except ZeroDivisionError as error:
            trace = error.__traceback__
            while trace.tb_next is not None:
                trace = trace.tb_next
            if (trace.tb_frame.f_code is not module.color.__code__
                    or Counter(row["video_path"] for row in observations) != Counter(requested)
                    or not observations or any(row["eligible_frames"] for row in observations)):
                raise
            result = [None, []]
    finally:
        module.load_video, module.check_generate = original_load, original_check
    contributing = Counter(row["video_path"] for row in result[1])
    coverage = {"requested": requested,
                "excluded": list((Counter(requested) - contributing).elements()),
                "observations": observations}
    return result, coverage


def validate(result, coverage, outputs, expected):
    """Return (request id, numerator contribution, eligibility) for every request.

    An excluded request contributes zero to BOTH totals; it has no color score.
    Counts are required, so neither an empty flag nor a fabricated scalar can
    authorize a sequential result or a completed undefined metric.
    """
    if (not isinstance(coverage, dict)
            or set(coverage) != {"requested", "excluded", "observations"}
            or not isinstance(result, list) or len(result) != 2
            or not isinstance(result[1], list)):
        raise ValueError("Missing audited conditional color observations")
    observations = coverage["observations"]
    if not isinstance(observations, list) or not observations:
        raise ValueError("Empty processed color scope")
    requested = Counter(outputs[path] for path in coverage["requested"])
    if requested != expected:
        raise ValueError("Color requests differ from the frozen scope")
    values, included, excluded = [], [], []
    score_rows = list(result[1])
    for row in observations:
        if not isinstance(row, dict) or set(row) != {
                "video_path", "eligible_frames", "correct_frames", "frames"}:
            raise ValueError("Invalid color sufficient statistics")
        eligible, correct, frames = row["eligible_frames"], row["correct_frames"], row["frames"]
        if (any(type(x) is not int for x in (eligible, correct, frames))
                or frames != 16 or not 0 <= correct <= eligible <= frames):
            raise ValueError("Invalid audited 16-frame color counts")
        key = outputs[row["video_path"]]
        if eligible:
            contribution = Fraction(correct, eligible)
            matched = next((x for x in score_rows if x.get("video_path") == row["video_path"]),
                           None)
            if (matched is None or type(matched.get("video_results")) not in (int, float)
                    or matched["video_results"] != float(contribution)):
                raise ValueError("Color score row differs from its frame counts")
            score_rows.remove(matched)
            included.append(row["video_path"])
            values.append((key, contribution, Fraction(1)))
        else:
            excluded.append(row["video_path"])
            values.append((key, Fraction(0), Fraction(0)))
    if (Counter(key for key, _, _ in values) != expected or score_rows
            or Counter(excluded) != Counter(coverage["excluded"])):
        raise ValueError("Missing, duplicated or unaccounted color observations")
    if included:
        # Preserve upstream's float accumulation order, including its rounding.
        mean = sum(float(value) for _, value, flag in values if flag) / len(included)
        if (type(result[0]) not in (float, int) or not math.isfinite(result[0])
                or result[0] != mean):
            raise ValueError("Color mean differs from its observed contributions")
    elif result != [None, []]:
        raise ValueError("An empty conditional color mean must remain undefined")
    return values
