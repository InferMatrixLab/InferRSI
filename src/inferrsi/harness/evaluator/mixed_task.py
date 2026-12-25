"""Freeze and replay the optional mixed review in S4 task mode."""

from statistics import median

from ..records import service_io
from ..records.atomic_json import atomic_write_json
from . import mixed
from ._s4_matrix import GEOMEAN_RATE

_ROLES = ("baseline", "candidate", "final")
_FILE = "mixed-baseline.json"
SCORER = "mixed-top5-overlap/v1"


def quality(plan):
    """A consistency-only contract for tasks without a separate quality test."""
    return {
        "mode": "absolute",
        "dataset": plan["workload"],
        "scorer": SCORER,
        "unit": "%",
        "key": "quality",
        "samples": len(plan["reference"]),
        "direction": "maximize",
        "threshold": 100 * plan["threshold"],
    }


def _summary(plan):
    return {
        k: plan[k]
        for k in (
            "policy",
            "sampling",
            "workload",
            "accuracy_first",
            "mean_overlap",
            "threshold",
            "stable_tokens",
            "retained_tokens",
        )
    }


def configure(settings, protocol, plan):
    """Install the same plan for all roles before campaign intake."""
    mixed.validate_plan(plan)
    sampling = settings["sampling"]
    if "mixed_review" in sampling or "s4" in sampling or (protocol / _FILE).exists():
        raise ValueError("S4 task review already configured or incompatible with matrix mode")
    sampling["mixed_review"] = _summary(plan)
    for role in _ROLES:
        sampling[role] = plan["sampling"].copy()
    # Offline corpus verification belongs to the task. Service records bind the
    # retained protocol, scenario and attempt, without file fingerprints.
    payload = {k: v for k, v in plan.items() if k != "workload_sha256"}
    service_io.no_fingerprints(payload)
    validate(settings)
    atomic_write_json(protocol / _FILE, payload)
    return settings


def validate(settings):
    sampling = settings["sampling"]
    if "mixed_review" not in sampling:
        if settings["quality"].get("scorer") == SCORER:
            raise ValueError("Missing mixed calibration")
        return
    config = sampling["mixed_review"]
    try:
        policy = mixed.Policy.from_frozen(config["policy"])
        if mixed.adaptive(config):
            primary = next(o for o in settings["objectives"] if o["id"] == settings["ranking"][0])
            if (
                primary["key"] != GEOMEAN_RATE
                or primary["scenario"] != "mixed"
                or primary["aggregate"] != "median"
                or config["sampling"] != {"warmups": 1, "repetitions": policy.max_pilots}
            ):
                raise ValueError("Mixed adaptive sampling requires the median balanced rate")
        if (
            "s4" in sampling
            or settings["quality"].get("reference_path")
            or any(sampling[r] != config["sampling"] for r in _ROLES)
            or policy.frozen() != config["policy"]
            or (not mixed.adaptive(config) and config["sampling"]["repetitions"] not in (3, 5, 7))
            or type(config["accuracy_first"]) is not bool
            or not 0 < config["mean_overlap"] <= 1
            or config["threshold"] != config["mean_overlap"] * policy.top5_coefficient
            or not 0 <= config["stable_tokens"] <= config["retained_tokens"]
            or settings["scenarios"]
            != [
                {
                    "id": "mixed",
                    "workload": config["workload"],
                    "requests": 32,
                    "required_successes": 32,
                }
            ]
        ):
            raise ValueError("Incompatible frozen mixed sampling")
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete mixed calibration") from exc


def load(settings, protocol):
    plan = service_io.read(service_io.safe_path(protocol, _FILE))
    mixed.validate_plan(plan)
    if _summary(plan) != settings["sampling"]["mixed_review"]:
        raise ValueError("Frozen mixed baseline changed")
    if settings["quality"]["scorer"] == SCORER and (
        plan["accuracy_first"] or settings["quality"] != quality(plan)
    ):
        raise ValueError("Inconsistent mixed quality contract")
    return plan


def adaptive(sampling):
    return "mixed_review" in sampling and mixed.adaptive(sampling["mixed_review"])


def replay(directory, execution, receipt):
    """Read only actual measurement attempts, rejecting gaps and hidden extra waves."""
    names = [s["id"] for s in execution["steps"] if s["id"].startswith("measure-")]
    if names != [f"measure-{i + 1:03d}" for i in range(len(names))] or {
        p.name for p in (directory / "execution").glob("measure-*")
    } != set(names):
        raise ValueError("Missing or extra mixed measurements")
    return [receipt(name) for name in names]


def evaluate(settings, protocol, directory, documents):
    """Recompute the same review at execution and settlement from bound sidecars."""
    plan = load(settings, protocol)
    waves = []
    for i, doc in enumerate(documents, 1):
        path = service_io.safe_path(directory, f"execution/measure-{i:03d}/requests.json")
        evidence = service_io.read(path)
        rows = evidence["requests"]
        if (
            evidence["binding"] != doc["binding"]
            or evidence["repetition"] != i
            or doc["request_ids"] != [row["request_id"] for row in rows]
        ):
            raise ValueError("Unbound mixed request evidence")
        waves.append({**doc, "requests": rows})
    return mixed.review_window(plan, waves)


def score(report):
    return 100 * median(w["overlap"] for w in report["comparisons"])


def check(settings, report, value):
    """A business score is authoritative. Unresolved consistency alerts block promotion."""
    if settings["quality"]["scorer"] == SCORER and value != score(report):
        raise ValueError("Mixed quality score differs from the measured window")
    if report["review_required"] and not settings["sampling"]["mixed_review"]["accuracy_first"]:
        raise ValueError("Mixed output needs accuracy review")
