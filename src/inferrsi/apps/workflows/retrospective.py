"""Check private metric citations without reopening a session or judging the narrative."""

from functools import cache
from pathlib import Path, PurePosixPath

from ..delivery import _safe_root, retrospective
from ..delivery.projection import _metrics
from ..delivery.schema import decode, encode, number
from ..delivery.snapshot import Snapshot

_FIELDS = {"attempt_id", "phase", "metric_index", "name", "unit", "side", "value"}


def _validate(citation):
    if (
        not isinstance(citation, dict)
        or set(citation) != _FIELDS
        or any(
            not isinstance(citation[k], str) or not citation[k].strip()
            for k in ("attempt_id", "name", "unit")
        )
        or citation["phase"] not in ("search", "final")
        or citation["side"] not in ("baseline", "candidate")
        or type(citation["metric_index"]) is not int
        or citation["metric_index"] < 0
        or number(citation["value"]) is None
    ):
        raise ValueError("Invalid measurement citation")


def _pin(entries, ref, role):
    entry = entries.get(ref) if isinstance(ref, str) else None
    if (
        not entry
        or entry.get("role") != role
        or entry.get("location_kind") != "source"
        or entry.get("source_root") is not None
        or ref != "source:" + entry["location"]
        or entry.get("availability") != "available"
        or entry.get("integrity") != "verified"
        or not isinstance(entry.get("sha256"), str)
        or len(entry["sha256"]) != 64
        or entry["sha256"] != entry.get("observed_sha256")
        or entry["sha256"] != entry.get("source_revision")
        or type(entry.get("size_bytes")) is not int
        or entry["size_bytes"] < 0
    ):
        return None
    return {key: entry[key] for key in ("id", "sha256", "size_bytes")}


def _attempts(result):
    attempts = {}
    for index, record in enumerate(result["rounds"] or []):
        if not isinstance(record.get("attempt_id"), str):
            continue
        key = ("search", record.get("attempt_id"))
        # Ambiguous identities cannot be resolved by a metric's value or position.
        attempts[key] = None if key in attempts else (index, record)
    final = result["final"]
    if final and isinstance(final.get("attempt_id"), str):
        attempts["final", final.get("attempt_id")] = (None, final)
    return attempts


def _bind(citation, attempts, entries, protocol):
    """Resolve an attempt first. A cached assessment may have no metric row at all."""
    _validate(citation)
    key = citation["phase"], citation["attempt_id"]
    round_index, record = attempts.get(key) or (None, {})
    provenance = record.get("assessment_provenance")
    ref = record.get("assessment_ref")
    observation = None
    retained = {
        "kind": "retained_observation",
        "artifact_ref": ref,
        "json_pointer": "/assessment",
        "verification": "verified",
    }
    if isinstance(ref, str) and ref.endswith("/observation.json") and provenance == retained:
        observation = _pin(entries, ref, "assessment")
    return {
        "citation": citation,
        "round_index": round_index,
        "export_provenance": provenance,
        "observation": observation,
        "protocol": protocol,
    }


def _reader(campaign, observed_at):
    root = _safe_root(campaign)

    @cache
    def read(ref, digest, size):
        # Cache the parsed document per request without retaining a second copy of its bytes.
        snapshot = Snapshot(root, observed_at)
        name = ref.removeprefix("source:")
        try:
            value, identity = snapshot.object(name, "citation", digest)
        except PermissionError:
            return None, "restricted"
        except (OSError, ValueError, RecursionError):
            return None, "unreadable"
        entry = snapshot.entries[identity]
        if entry["availability"] != "available":
            return None, entry["availability"]
        if value is None or entry["size_bytes"] != size:
            return None, "mismatch"
        return value, "verified"

    def check(pin):
        if pin is None:
            return None, "not_checked"
        return read(pin["id"], pin["sha256"], pin["size_bytes"])

    return check


def _matches(item, result, observation, plan):
    """Rebuild the cited row from its original assessment using the export projection."""
    citation = item["citation"]
    ref = item["observation"]["id"]
    phase, index = citation["phase"], citation["metric_index"]
    metrics = result["metrics"] or []
    if index >= len(metrics):
        return False
    row = metrics[index]
    path = PurePosixPath(ref.removeprefix("source:")).parent
    attempt = observation.get("attempt_id", path.name)
    if (
        observation.get("path") != path.as_posix()
        or attempt != citation["attempt_id"]
        or observation.get("kind") != ("round" if phase == "search" else "final")
        or row.get("evidence_refs") != [ref]
        or row.get("phase") != phase
        or row.get("protocol_ref") != result["campaign"]["plan_ref"]
        or row.get("name") != citation["name"]
        or row.get("unit") != citation["unit"]
        or number(row.get(citation["side"])) != citation["value"]
    ):
        return False
    # iterative() assigns each search its own metric_refs and appends final metrics last.
    # A broken reference in another attempt must not shift this attempt's workload cases.
    try:
        projected = _metrics(observation["assessment"], plan, phase, ref)
        if phase == "search":
            indices = result["rounds"][item["round_index"]]["metric_refs"]
            if (
                not isinstance(indices, list)
                or not indices
                or len(indices) != len(projected)
                or any(type(i) is not int for i in indices)
                or indices != list(range(indices[0], indices[0] + len(indices)))
            ):
                return False
            position = indices.index(index)
        else:
            if result["final"].get("protocol_ref") != row["protocol_ref"]:
                return False
            position = index - (len(metrics) - len(projected))
            if position < 0:
                return False
        expected = projected[position]
        return encode({key: row[key] for key in expected}) == encode(expected)
    except (IndexError, KeyError, TypeError, AttributeError, ValueError, OverflowError):
        return False


def _check(item, result, read):
    observation, evidence = read(item["observation"])
    plan, protocol = read(item["protocol"])
    if "not_checked" in (evidence, protocol):
        status = "unverified"
    elif observation is None or plan is None:
        status = "unavailable"
    elif _matches(item, result, observation, plan):
        status = "supported"
    else:
        status = "conflict"
    return {
        "citation": item["citation"],
        "export_provenance": item["export_provenance"],
        "observation": evidence,
        "protocol": protocol,
        "status": status,
    }


def _review(campaign, bundle, text, citations, index_sha256, *, saved=None):
    result, entries, delivery = retrospective.fixed_delivery(bundle, index_sha256)
    attempts = _attempts(result)
    protocol = _pin(entries, result["campaign"]["plan_ref"], "plan")
    plans = [s for s in result["sources"] if s.get("type") == "plan"]
    if protocol and (
        len(plans) != 1
        or plans[0].get("artifact_ref") != protocol["id"]
        or plans[0].get("revision") != protocol["sha256"]
    ):
        protocol = None
    bindings = [_bind(citation, attempts, entries, protocol) for citation in citations]
    document = retrospective.manifest(text, delivery, bindings)
    if saved is not None and encode(document) != encode(saved):
        raise ValueError("Retrospective bindings disagree with the fixed delivery")
    read = _reader(campaign, result["export"]["snapshot_at"])
    checks = [_check(item, result, read) for item in bindings]
    return document, checks


def save_retrospective(
    campaign: Path,
    bundle: Path,
    output: Path,
    *,
    index_sha256: str,
    text: str,
    citations: list[dict],
    reviewed_by_caller: bool,
) -> dict:
    """Save one reviewed version. Keep the returned version separately for later reads."""
    if reviewed_by_caller is not True or not isinstance(text, str) or not text.strip():
        raise ValueError("Caller-reviewed text is required")
    if not isinstance(citations, list):
        raise ValueError("Expected a list of citations")
    document, checks = _review(campaign, bundle, text, decode(encode(citations)), index_sha256)
    receipt = retrospective.write_version(output, text, document, campaign=campaign, bundle=bundle)
    return {**receipt, "checks": checks}


def read_retrospective(campaign: Path, bundle: Path, directory: Path, *, version: str) -> dict:
    """Read the specified private version and check its sources again, without writing."""
    text, saved = retrospective.read_version(directory, version)
    try:
        citations = [item["citation"] for item in saved["citations"]]
        index_sha256 = saved["delivery"]["index_sha256"]
    except (KeyError, TypeError):
        raise ValueError("Missing retrospective binding") from None
    _, checks = _review(campaign, bundle, text, citations, index_sha256, saved=saved)
    return {"version": version, "commentary": text, "checks": checks}
