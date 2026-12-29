"""Derive private precision evidence from the same requests that supplied the scores."""

from collections import Counter

from ..records import service_io
from ..records.atomic_json import atomic_write_json
from . import _s4_isolated as isolated
from . import _s4_matrix as matrix
from . import mixed, s4


class TaskWindow:
    """Check the same task ledger before dispatching another wave and on offline replay."""

    def __init__(self, root, directory, profile, anchor, *, replay=False, load=None):
        self.private = s4.private_directory(root, directory)
        self.profile = profile
        self.load = load
        self.physical = set()
        self.probability_errors = Counter()
        self.incomplete_sample = False
        self.cases = matrix.matrix(profile)
        self.ids = set()
        self.waves = []
        self.excess = []
        self.anchor_ids = None
        if anchor:
            source = service_io.safe_path(root, anchor["path"]).parent
            first = service_io.read(service_io.safe_path(
                s4.private_directory(root, source), "measure-001/requests.json",
            ))
            if not service_io.same_json(first["binding"], anchor["binding"]):
                raise ValueError("Incompatible task precision reference")
            self.selected = [r["ordinal"] for r in first["requests"] if "sample" in r]
            matrix.check_selection(self.cases, self.selected)
            self.anchor_ids = self._ids(first["requests"])
        else:
            self.selected = None if replay else matrix.select(self.cases)

    @staticmethod
    def _ids(rows):
        return {
            str(r["ordinal"]): [
                [] if step[1] == "nonfinite" else [i for i, _ in step[1]] for step in r["sample"]
            ]
            for r in rows if "sample" in r
        }

    def ledger(self):
        return service_io.safe_path(
            self.private, f"measure-{len(self.waves) + 1:03d}/requests.json",
        )

    def context(self, binding):
        path = self.ledger()
        path.parent.mkdir(parents=True, exist_ok=True)
        return {
            "binding": binding, "repetition": len(self.waves) + 1, "profile": self.profile,
            "top_k": 5, "selected": self.selected, "ledger": str(path),
            "anchor_ids": self.anchor_ids,
            **({"isolated_mixed": self.load} if self.load else {}),
        }

    def append(self, doc):
        ledger = service_io.read(self.ledger())
        rows = ledger["requests"]
        if self.load:
            scope = {"binding": doc["binding"], "repetition": len(self.waves) + 1,
                     "isolated_mixed": self.load, "top_k": 5}
            expected = isolated.result(scope, ledger, self.physical)
            if not service_io.same_json(expected, doc):
                raise ValueError("Inconsistent isolated task measurements")
        if (not service_io.same_json(ledger["binding"], doc["binding"])
                or not service_io.same_json(ledger["repetition"], len(self.waves) + 1)
                or not service_io.same_json(ledger["scenarios"], doc["scenarios"])
                or doc["request_ids"] != [r["request_id"] for r in rows]
                or (not self.load and "box_requests" in doc
                    and set(doc["request_ids"]) != {r["request_id"] for r in doc["box_requests"]})):
            raise ValueError("Unbound S4 task wave")
        sample, errors = mixed.request_samples(
            self.cases, rows, self.ids, allow_extra=True, allow_nonfinite=bool(self.load),
        )
        selected = list(map(int, sample))
        if self.selected is None:
            matrix.check_selection(self.cases, selected)
            self.selected = selected
        if selected != self.selected:
            raise ValueError("S4 task selection changed")
        if self.anchor_ids is None:
            self.anchor_ids = self._ids(rows)
        if self.load:
            for steps in sample.values():
                if any(top is None for _, top, _ in steps):
                    self.incomplete_sample = True
                    self.probability_errors["nonfinite"] += 1
            physical = (r for stream in ledger["streams"] for r in stream["rows"])
            self.probability_errors.update(
                isolated.probability_errors(physical, selected, scope, binding=False)
            )
        self.waves.append(sample)
        self.excess.append(errors)


def probability_review(task, settings):
    if not task or not task.probability_errors:
        return None
    if task.probability_errors["invalid"] and matrix.builtin(settings):
        raise ValueError("Invalid task probability evidence")
    return {"probability_errors": dict(task.probability_errors)}


def _matrix_window(private, documents):
    waves = []
    for number, doc in enumerate(documents, 1):
        ledger = service_io.read(service_io.safe_path(private, f"measure-{number:03d}/s4.json"))
        if ledger["binding"] != doc["binding"] or ledger["repetition"] != number:
            raise ValueError("Unbound S4 matrix wave")
        wave = {}
        for row in ledger["rows"]:
            if "sample" not in row:
                continue
            steps = []
            for token, top in row["sample"]:
                if top in ("nonfinite", "invalid") and "streams" in ledger:
                    return None, None
                if top is not None and not isinstance(top, list):
                    raise ValueError("Missing Top-5 evidence")
                ranked = sorted(top or (), key=lambda pair: -pair[1])
                steps.append([token, [i for i, _ in ranked[:5]]])
            wave[str(row["id"])] = steps
        waves.append(wave)
    return waves, [0] * len(waves)


def _calibrate(waves, excess, settings, legacy_prefixes):
    sampling = settings["sampling"]
    task = "request_profile" in sampling
    result = {}
    if task or sampling["s4"]["top_k"]:
        result = mixed.calibrate_outputs(
            waves, mixed.Policy.top5_coefficient, kl=task, kl_limits=sampling.get("kl_limits"),
        )
        if task and matrix.builtin(settings):
            mixed.validate_kl_limits(result["kl_limits"])
        result["mass_excess_steps"] = excess
    if not legacy_prefixes:
        return result
    anchor = mixed._tokens(waves[0])
    if len(waves) == 1:
        return {"prefixes": anchor}
    evidence = mixed.review_prefixes(anchor, [mixed._tokens(w) for w in waves[1:]])
    prefixes = mixed._common_prefixes(anchor, evidence["first_difference"], len(waves) - 1)
    return {
        **result, "prefixes": prefixes, "stable_tokens": sum(map(len, prefixes.values())),
        "pilot_first_difference": evidence["first_difference"],
    }


def _review(root, anchor, waves, excess, confirmation, legacy_prefixes):
    source = service_io.safe_path(root, anchor["path"]).parent
    private = s4.private_directory(root, source)
    calibration = service_io.read(service_io.safe_path(private, "review.json"))
    if calibration["binding"] != anchor["binding"]:
        raise ValueError("Unbound S4 calibration")
    if "review_skipped" in calibration:
        return {"review_skipped": "invalid_reference"}
    if anchor.get("paired") and not confirmation:
        confirmed = service_io.read(service_io.safe_path(
            s4.private_directory(root, source / "a2"), "review.json",
        ))
        if "review_skipped" in confirmed:
            return {"review_skipped": "invalid_reference"}
        if legacy_prefixes:
            calibration["prefixes"] = confirmed["confirmed_prefixes"]
    if "reference" in calibration:
        kl = "kl_limits" in calibration
        reference = calibration["reference"]
        if kl:
            reference = mixed.kl_reference(reference)
        review = mixed.review_outputs(calibration, reference, waves, excess, kl=kl)
    else:
        review = {}
    if not legacy_prefixes:
        return review
    mixed.add_prefix_review(review, calibration["prefixes"], waves)
    if confirmation:
        review["confirmed_prefixes"] = mixed._common_prefixes(
            calibration["prefixes"], review["prefix"]["first_difference"], len(waves),
        )
    return review


def evaluate(root, directory, settings, job, documents, measured, final_baseline, task, *,
             baseline_rule=s4.BASELINE_RULE, replay):
    """Keep ordinals, reference tokens, differences and overlap details outside public records."""
    private = s4.private_directory(root, directory)
    if task:
        waves = None if task.incomplete_sample else task.waves
        excess = task.excess
    else:
        waves, excess = _matrix_window(private, documents)
    anchor = final_baseline or job.get("initial")
    legacy_prefixes = baseline_rule in s4.PREFIX_RULES
    if waves is None:
        result = {"review_skipped": "invalid_probabilities"}
    elif anchor:
        result = _review(root, anchor, waves, excess, job.get("reference_kind") == "confirmation",
                         legacy_prefixes)
    else:
        if job["role"] != "baseline":
            raise ValueError("Missing S4 calibration")
        result = _calibrate(waves, excess, settings, legacy_prefixes)
    result.update(probability_review(task, settings) or {})
    result.update(binding=documents[0]["binding"],
                  rates=measured["samples"][settings["ranking"][0]])
    path = service_io.safe_path(private, "review.json")
    if replay:
        if not service_io.same_json(service_io.read(path), result):
            raise ValueError("S4 output evidence changed")
    else:
        atomic_write_json(path, result)
    return {k: result[k] for k in (
        "rates", "threshold", "mean_overlap", "stable_tokens", "retained_tokens",
        "below_threshold", "top5_alert", "kl_limits", "kl", "review_required", "review_skipped",
        "probability_errors",
    ) if k in result}
