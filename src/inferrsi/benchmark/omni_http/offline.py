"""Read the Omni diffusion serving dialect, without grading or running a trial."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

MAX_BYTES = 8 * 1024 * 1024
_MAX_DEPTH = 32
_MAX_NODES = 100_000

# Source schema, not a campaign baseline. The file itself identifies neither side.
_REVISION = "30fd6e654bf4f0e3348c937ce5a3302e1988afd5"
_CLIENT = {"script": "diffusion_benchmark_serving.py", "revision": _REVISION}
_SERVER = {"pipeline": "Wan22I2VPipeline", "method": "diffuse", "revision": _REVISION}
_STAGE = "Wan22I2VPipeline.diffuse"
_COUNTS = ("completed_requests", "failed_requests")
_STATS = ("mean", "p50", "p99")
_STAGE_LIMITS = (
    "coverage", "independent_timing_count", "dit_only", "critical_path_share", "speedup",
)
_STAGE_GAPS = ("per_stage_count", "request_alignment", "timing_event_ids", "timing_boundary")
_ABSENT = object()


@dataclass(frozen=True)
class Observation:
    """Only literal allowlisted observations have pointers. Meaning is conditional."""

    pointer: str
    state: str
    value: int | float | None
    cannot_infer: tuple[str, ...]
    missing: tuple[str, ...]
    next_step: str
    interpretation: dict | None = None
    basis: dict | None = None


@dataclass(frozen=True)
class OmniReport:
    """A diagnostic projection, deliberately separate from managed measurement types."""

    digest: str
    observations: tuple[Observation, ...]
    containers: dict[str, str]
    uninterpreted: dict[str, int]

    def to_dict(self) -> dict:
        rows = []
        for item in self.observations:
            observed = {"state": item.state}
            if item.state != "absent":
                observed["value"] = item.value
            row = {
                "source": {
                    "format": "omni.diffusion.serving",
                    "pointer": item.pointer,
                    "digest": self.digest,
                },
                "observed": observed,
                "cannot_infer": list(item.cannot_infer),
                "missing": list(item.missing),
                "next": item.next_step,
            }
            if item.interpretation is not None:
                row.update(
                    interpretation=item.interpretation.copy(),
                    interpretation_basis=deepcopy(item.basis),
                )
            rows.append(row)
        return {
            "observations": rows,
            "containers": self.containers.copy(),
            "uninterpreted": self.uninterpreted.copy(),
        }


def _check_budget(text: str) -> None:
    # Count values before materializing arrays (including in discarded subtrees).
    # JSON syntax, escapes and matching delimiters are checked by the decoder.
    stack = []
    quoted = escaped = False
    previous = ""
    nodes = 1
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char in " \n\r\t":
            continue
        if char == ":" or (stack and stack[-1] == "[" and previous in ("[", ",") and char != "]"):
            nodes += 1
        if char == '"':
            quoted = True
        elif char in "[{":
            stack.append(char)
        elif char in "]}" and stack:
            stack.pop()
        if nodes > _MAX_NODES or len(stack) > _MAX_DEPTH:
            raise ValueError("report_budget_exceeded")
        previous = char


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate_key")
    return result


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value) or (value == 0 and Decimal(token) != 0):
        raise ValueError("invalid_number")
    return value


def _integer(token: str) -> int:
    # Bound decimal conversion even on Python builds without an integer digit limit.
    if not math.isfinite(float(token)):
        raise ValueError("invalid_number")
    return int(token)


def _decode(data: bytes) -> dict:
    if not isinstance(data, bytes) or len(data) > MAX_BYTES:
        raise ValueError("invalid_report_size")
    try:
        text = data.decode("utf-8")
        _check_budget(text)
        document = json.loads(
            text, object_pairs_hook=_unique, parse_constant=_number,
            parse_float=_number, parse_int=_integer,
        )
    except (ValueError, RecursionError, InvalidOperation):
        raise ValueError("invalid_report") from None
    if not isinstance(document, dict):
        raise ValueError("invalid_report")
    return document


def _declaration(side: str, given: dict | None, expected: dict) -> tuple[str, ...]:
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise ValueError("unsupported_source")
    for key, value in given.items():
        if key == "revision" and value == _REVISION[:8]:
            continue
        if key not in expected or value != expected[key]:
            raise ValueError("unsupported_source")
    return tuple(f"{side}.{key}" for key in expected if key not in given)


def _leaf(document: dict, key: str, *, count: bool = False):
    value = document.get(key, _ABSENT)
    if value is _ABSENT:
        return "absent", None
    if value is None:
        return "null", None
    if type(value) not in ((int,) if count else (int, float)) or value < 0:
        raise ValueError("invalid_metric")
    return ("zero" if value == 0 else "nonzero"), value


def _client_observation(
    doc: dict, key: str, source_gaps: tuple[str, ...], basis: dict
) -> Observation:
    count = key in _COUNTS
    state, value = _leaf(doc, key, count=count)
    completed = doc.get("completed_requests")
    if not count and completed == 0 and state == "nonzero":
        raise ValueError("inconsistent_metrics")

    limits = ("stage_count", "failure_reason") if count else ("kernel_time", "stage_contribution")
    gaps = source_gaps
    meaning = None
    if not source_gaps:
        if value is None:
            gaps = (key,)
        elif count:
            meaning = {"unit": "requests", "population": key}
        elif not completed:
            gaps = ("completed_requests" if completed is None else "successful_requests",)
        else:
            meaning = {
                "unit": "s", "stat": key.removeprefix("latency_"), "clock": "client",
                "population": "successful_requests", "sample_count": completed,
            }
    return Observation(
        f"/{key}", state, value, limits, gaps,
        "declare_source" if source_gaps else "inspect_request_records",
        meaning, basis if meaning else None,
    )


def _stage_observation(
    parent: dict, stat: str, completed: int | None, source_gaps: tuple[str, ...], basis: dict
) -> Observation:
    state, value = _leaf(parent, _STAGE)
    if completed == 0 and value is not None:
        raise ValueError("inconsistent_metrics")

    gaps = source_gaps
    meaning = None
    if not source_gaps:
        gaps = _STAGE_GAPS
        if value is None:
            gaps = ("stage_value", *gaps)
        elif completed is None:
            gaps = ("completed_requests", *gaps)
        else:
            meaning = {
                "unit": "s", "stat": stat, "clock": "reported_stage",
                "population": "successful_entries_reporting_K", "sample_count": None,
            }
    return Observation(
        f"/stage_durations_{stat}/{_STAGE}", state, value, _STAGE_LIMITS, gaps,
        "declare_source" if source_gaps else "inspect_matched_request_spans",
        meaning, basis if meaning else None,
    )


def interpret_omni_report(
    data: bytes, *, client: dict | None = None, server: dict | None = None
) -> OmniReport:
    """Interpret one immutable byte string. Never infer a declaration from its contents."""
    client_gaps = _declaration("client", client, _CLIENT)
    stage_gaps = client_gaps + _declaration("server", server, _SERVER)
    client_basis = {"source": "user_declared", "client": dict(client or {})}
    stage_basis = {**client_basis, "server": dict(server or {})}
    doc = _decode(data)
    client_keys = (*_COUNTS, *(f"latency_{stat}" for stat in _STATS))
    rows = [_client_observation(doc, key, client_gaps, client_basis) for key in client_keys]
    containers = {}
    uninterpreted = {}
    for stat in _STATS:
        key = f"stage_durations_{stat}"
        parent = doc.get(key)
        if parent is not None and not isinstance(parent, dict):
            raise ValueError("invalid_container")
        containers[key] = "absent" if key not in doc else "null" if parent is None else "object"
        parent = parent or {}
        uninterpreted[key] = len(parent) - int(_STAGE in parent)
        rows.append(_stage_observation(
            parent, stat, doc.get("completed_requests"), stage_gaps, stage_basis,
        ))

    uninterpreted["root"] = len(doc.keys() - client_keys - containers.keys())
    return OmniReport(hashlib.sha256(data).hexdigest(), tuple(rows), containers, uninterpreted)
