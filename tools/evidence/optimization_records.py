"""Prepare and validate public projections of one InferRSI result-delivery bundle."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
import stat
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from uuid import uuid4

if __package__:
    from .evidence_archives import EVIDENCE_ROOT, normalize_manifest
else:
    from evidence_archives import EVIDENCE_ROOT, normalize_manifest

REPOSITORY = "InferMatrixLab/InferRSI"
RECORD_ID = r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}"
SOURCE_SCHEMA = "inferrsi.campaign-delivery"
CAMPAIGN_TRACE_SCHEMA = "inferrsi.campaign-trace"
SOURCE_NAMESPACE = "inferrsi.harness.optimization"
ARTIFACTS = {
    "model_config": "model-config.json",
    "execution": "trace/01-execution.json",
    "result": "trace/02-result.json",
    "prompt": "prompt.md",
}
CAMPAIGN_TRACE_ARTIFACTS = {
    "model_config": "model-config.json",
    "execution": "trace/01-execution.json",
    "result": "trace/02-result.json",
    "optimization_log": "trace/03-optimization-log.json",
}
ALL_ARTIFACT_PATHS = tuple(
    dict.fromkeys((*ARTIFACTS.values(), *CAMPAIGN_TRACE_ARTIFACTS.values()))
)
CAMPAIGN_TRACE_MAX_BYTES = 2 * 1024 * 1024
CAMPAIGN_TRACE_PROVENANCE_MODES = {"reconstructed_multi_session"}
CAMPAIGN_TRACE_OMISSIONS = {
    "unavailable", "withheld", "redacted", "multiple_models_used", "multiple_versions_recorded",
}
CAMPAIGN_TRACE_PHASES = {"baseline", "search", "final", "round", "ablation", "prestudy"}
CAMPAIGN_TRACE_ATTEMPT_OUTCOMES = {
    "retained", "not_retained", "interrupted", "rejected", "rolled_back",
}
CAMPAIGN_TRACE_QUALITY_VERDICTS = {
    "PASS", "FAIL", "INCONCLUSIVE", "LOSSY_CAVEAT", "MARGINAL_BAND", "NOT_RUN",
}
CAMPAIGN_TRACE_REFERENCE_BINDINGS = {"bound_control", "unverified_historical_reference"}
CAMPAIGN_TRACE_RESULT_REQUIRED_FIELDS = {
    "outcome", "final_status", "assessment", "verdict", "provenance", "verification",
    "delivery_accepted", "gap_codes", "track_verdicts", "metrics",
}
CAMPAIGN_TRACE_OUTCOME_TO_ATTEMPT = {
    "adopted": "retained",
    "rejected": "rejected",
    "rolled_back": "rolled_back",
    "no_gain": "not_retained",
    "noise": "not_retained",
}
FAILING_QUALITY_SUBGATES = {"FAIL", "BELOW_GUARDRAIL", "UNVERIFIED_CARRIED_OVER"}
ALLOWED_PUBLIC_HOSTS = {"github.com", "huggingface.co", "arxiv.org", "docs.vllm.ai"}
IPV4_CANDIDATE = re.compile(r"(?<![\d.])((?:\d{1,3}\.){3}\d{1,3})(?![\d.])")
IPV6_CANDIDATE = re.compile(
    r"(?<![A-Fa-f0-9:])([A-Fa-f0-9]{0,4}(?::[A-Fa-f0-9]{0,4}){2,7})(?![A-Fa-f0-9:])"
)
URL_RE = re.compile(r"https?://[^\s\"'<>\]]+")
UUID_RE = re.compile(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
CAMPAIGN_TRACE_FORBIDDEN = (
    ("secret_token", re.compile(
        r"(?i)\b(?:gh[oprsu]_[A-Za-z0-9_]{8,}|github_pat_\w+|sk-[A-Za-z0-9_-]{12,}|"
        r"hf_[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{16})\b"
    )),
    ("bearer_or_apikey", re.compile(
        r"(?i)(?:\bBearer\s+[A-Za-z0-9._~+/=-]{12,}|"
        r"\bapi[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9._-]{8,})"
    )),
    ("private_key", re.compile(r"-----BEGIN [^\r\n-]*PRIVATE KEY-----")),
    ("windows_path", re.compile(r"(?i)(?<![A-Za-z0-9])[A-Z]:\\[^\s\"']+")),
    ("windows_unc_path", re.compile(r"\\\\[A-Za-z0-9._-]+\\[^\s\"']+")),
    ("unix_local_path", re.compile(
        r"(?<![A-Za-z0-9_])(?:/data/|/home/|/Users/|/root/|/mnt/|/opt/|/workspace/|/tmp/|~/)[^\s\"']*"
    )),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("local_uuid", UUID_RE),
)
OMISSIONS = {"unavailable", "withheld", "redacted"}
VERDICTS = {"PASS", "FAIL", "INCONCLUSIVE"}
EXECUTION_STATES = {
    "initialized", "ready", "running", "searching", "evaluating", "pending", "completed",
    "failed", "blocked", "interrupted", "rejected", "stopped", "cancelled", "timed_out",
    "timeout", "skipped", "not_run", "incomplete", "active", "prepared", "diagnosis",
    "diagnosed", "finalizing", "settled", "error", "aborted", "paused", "needs_baseline",
}
OUTCOMES = {"improved", "baseline_retained", "no_valid_candidate", "undetermined"}
STOP_CODES = {"fixed_round_budget_completed", "budget_exhausted", "early_stop"}
PHASES = {"baseline", "search", "final", "round"}
ATTEMPT_OUTCOMES = {"retained", "not_retained", "interrupted", "rejected"}
COMPLETION_STATES = {"completed", "incomplete"}
ASSESSMENT_STATES = {"assessed", "not_assessed"}
PROVENANCE_KINDS = {"retained_observation", "cached_state"}
VERIFICATION_STATES = {"verified", "unverified"}
GAP_CODES = {
    "ASSESSMENT_UNAVAILABLE", "EVIDENCE_UNVERIFIED", "GOAL_NOT_RECORDED", "NOT_RECORDED",
    "USAGE_COVERAGE", "identity_incomplete",
}
IDENTITY_FIELDS = {"agent_tool", "agent_version", "inferrsi_version", "inferrsi_commit"}
PUBLIC_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}(?:/[A-Za-z0-9][A-Za-z0-9_.+-]{0,127})?")
PUBLIC_ARCHIVE = re.compile(
    r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/download/"
    r"[A-Za-z0-9_+.-]+/[A-Za-z0-9_+.-]+"
)
SECRET = re.compile(r"(?i)(?:gh[oprsu]_[A-Za-z0-9_]{8,}|github_pat_\w+|sk-[\w-]{8,})")
PRIVATE_LINE = re.compile(
    r"(?im)^(?:.*\b(?:authorization|api[ _-]?key|password|passwd|secret|token|"
    r"cookie|bearer)\s*(?:[:=]|\s).*)$"
)
PRIVATE_ADDRESS = re.compile(
    r"(?i)(?<![\w.-])(?:[a-z0-9-]+\.)+[a-z]{2,63}\b|"
    r"(?<![\w:])(?:[a-f0-9]{0,4}:){2,}[a-f0-9:.%]*(?![\w:])"
)
PRIVATE_KEY = re.compile(r"(?s)-----BEGIN [^-\n]*PRIVATE KEY-----.*?(?:-----END [^-\n]+-----|\Z)")
NETWORK_PATH = re.compile(r"(?<![\w\\])\\\\[^\s<>\"']+")
COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON object field")
    return fields


def require_fields(value, fields, description):
    if not isinstance(value, dict) or value.keys() != fields:
        raise ValueError(f"Invalid {description} fields")


def regular(path, *, directory=False):
    info = path.lstat()
    check = stat.S_ISDIR if directory else stat.S_ISREG
    if not check(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError("Record paths must be regular files or directories without links")
    return path


def evidence_root(repo):
    """Only one published tree may exist. Never follow a link through trace/."""
    legacy = repo / "evidence"
    if legacy.is_symlink() or legacy.exists():
        raise ValueError("Retired top-level evidence path")
    root = repo
    for part in EVIDENCE_ROOT.split("/"):
        root = regular(root / part, directory=True)
    return root


def read_object(path):
    value = json.loads(regular(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def utc(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.removesuffix("Z") + (
            "+00:00" if value.endswith("Z") else ""
        ))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else None
    except (ValueError, OverflowError):
        return None


def iso(value):
    return value.isoformat().replace("+00:00", "Z") if value else None


def choice(value, options):
    return value if isinstance(value, str) and value in options else None


def valid_choice(value, options):
    return value is None or choice(value, options) is not None


def public_id(value):
    if not isinstance(value, str) or not PUBLIC_ID.fullmatch(value) or SECRET.search(value):
        return None
    # Require a public identifier, not a host, even within a namespaced model ID.
    if PRIVATE_ADDRESS.search(value) or re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", value):
        return None
    return value


def positive_int(value):
    return value if type(value) is int and value > 0 else None


def number(value):
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return value
    except OverflowError:
        pass
    return None


def sanitize_prompt(text):
    from inferrsi.harness.records.evidence import sanitized_text

    text = PRIVATE_KEY.sub("[redacted-key]", text)
    text = PRIVATE_LINE.sub("[redacted-credential-line]", text)
    text = NETWORK_PATH.sub("[redacted-path]", text)
    text = sanitized_text(text, "", None)
    text = SECRET.sub("[redacted-credential]", text)
    return PRIVATE_ADDRESS.sub("[redacted-address]", text)


def config_snapshot(facts):
    agent = facts.get("agent_model") or {}
    model = facts.get("optimized_model") or {}
    return {
        "agent_model": {
            "id": public_id(agent.get("id")),
            "reasoning": choice(agent.get("reasoning"), {
                "minimal", "none", "low", "medium", "high", "xhigh", "max", "ultra", "adaptive",
            }),
            "temperature": number(agent.get("temperature")),
            "top_p": number(agent.get("top_p")),
            "top_k": positive_int(agent.get("top_k")),
        },
        "optimized_model": {
            **{key: public_id(model.get(key)) for key in ("id", "revision", "dtype",
                                                         "quantization", "backend")},
            **{key: positive_int(model.get(key)) for key in ("tp", "pp", "max_model_len")},
        },
    }


OMISSION_FIELDS = IDENTITY_FIELDS | {"raw_evidence", "metrics", "run_start"} | {
    f"{group}.{key}" for group, fields in config_snapshot({}).items() for key in fields
}


def execution_trace(result):
    execution = result["execution"]
    attempts = []
    for row in result["rounds"] or []:
        attempts.append({
            "ordinal": len(attempts) + 1,
            "phase": choice(row.get("phase"), PHASES)
            or ("search" if row.get("round") is not None else None),
            "status": choice(row.get("execution_state", row.get("status")), EXECUTION_STATES),
            "outcome": choice(row.get("selection_decision"), ATTEMPT_OUTCOMES),
            "verdict": choice(row.get("verdict"), VERDICTS),
        })
    # Native exports can retain prior final attempts separately from search rounds.
    for row in result.get("final_attempts", []):
        attempts.append({
            "ordinal": len(attempts) + 1,
            "phase": "final",
            "status": choice(row.get("execution_state", row.get("status")), EXECUTION_STATES),
            "outcome": None,
            "verdict": choice(row.get("verdict"), VERDICTS),
        })
    return {
        "namespace": execution["namespace"],
        "status": choice(execution.get("state"), EXECUTION_STATES),
        "started_at": iso(utc(execution.get("started_at"))),
        "ended_at": iso(utc(execution.get("ended_at"))),
        "completion": choice(result["completion"].get("status"), COMPLETION_STATES),
        "stop_code": choice(execution.get("stop_reason"), STOP_CODES),
        "attempts": attempts if result["rounds"] is not None or attempts else None,
    }


def metric_projection(metric):
    counts = metric.get("sample_counts") or {}
    comparison = metric.get("comparability") or {}
    return {
        **{key: public_id(metric.get(key)) for key in ("name", "unit", "statistic", "scope")},
        "phase": choice(metric.get("phase"), PHASES),
        "baseline": number(metric.get("baseline")),
        "candidate": number(metric.get("candidate")),
        "sample_counts": {
            key: counts[key] if type(counts.get(key)) is int and counts[key] >= 0 else None
            for key in ("baseline", "candidate")
        },
        "comparable": comparison.get("comparable")
        if type(comparison.get("comparable")) is bool else None,
    }


def result_trace(result, share_metrics):
    assessment = result["acceptance"]
    provenance = assessment.get("assessment_provenance") or {}
    final = result["final"] or {}
    execution = final.get("execution") or {}
    return {
        "outcome": choice(result["outcome"].get("kind"), OUTCOMES),
        "final_status": choice(execution.get("status", final.get("status")), EXECUTION_STATES),
        "assessment": choice(assessment.get("status"), ASSESSMENT_STATES),
        "verdict": choice(assessment.get("verdict"), VERDICTS),
        "provenance": choice(provenance.get("kind"), PROVENANCE_KINDS),
        "verification": choice(provenance.get("verification"), VERIFICATION_STATES),
        "delivery_accepted": assessment.get("delivery_accepted") is True,
        "gap_codes": sorted({choice(gap.get("code"), GAP_CODES) or "OTHER_SOURCE_GAP"
                             for gap in result["gaps"]}),
        "metrics": ([metric_projection(metric) for metric in result["metrics"]]
                    if share_metrics and result["metrics"] is not None else None),
    }


def archive_reference(delivery_dir, path):
    index = read_object(delivery_dir / "artifacts.json")
    matches = [item for item in index["artifacts"] if (
        item["id"] == index.get("archive_authority_ref")
        and item["location_kind"] == "source"
        and item["location"] == "results/artifacts.json"
        and item.get("integrity") == "verified"
    )]
    raw = regular(path).read_bytes()
    if len(matches) != 1 or sha256(raw) != matches[0]["sha256"]:
        raise ValueError("Archive manifest must match the verified source authority")
    archive = normalize_manifest(json.loads(raw))["archive"]
    if not PUBLIC_ARCHIVE.fullmatch(archive["url"]):
        raise ValueError("An approved public GitHub Release asset is required")
    return {key: archive[key] for key in ("id", "url", "sha256")}


def publish_files(parent, name, files):
    """Atomically expose the complete directory and preserve a colliding destination."""
    from inferrsi.apps.storage.archive import publish_directory

    regular(parent, directory=True)
    destination = parent / name
    with TemporaryDirectory(prefix=".record-", dir=parent) as temporary:
        staging = Path(temporary)
        for relative, content in files.items():
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        publish_directory(staging, destination)
    return destination


def prepare_record(delivery_dir, output_root, *, facts, prompt=None, omit_prompt=False,
                   acceptance_issue=None, archive_manifest=None):
    from inferrsi.apps.delivery import read_bundle

    result = read_bundle(delivery_dir)
    if result["execution"].get("namespace") != SOURCE_NAMESPACE:
        raise ValueError("Select a v1 result-delivery bundle from a native campaign")
    if acceptance_issue is not None and positive_int(acceptance_issue) is None:
        raise ValueError("Expected a public InferRSI acceptance issue number")
    if omit_prompt and prompt is not None:
        raise ValueError("Choose a prompt file or withhold the prompt")
    revision = facts.get("inferrsi_commit")
    if not isinstance(revision, str) or not COMMIT.fullmatch(revision):
        revision = None
    identity = {
        "agent_tool": public_id(facts.get("agent_tool")),
        "agent_version": public_id(facts.get("agent_version")),
        "inferrsi_version": public_id(facts.get("inferrsi_version")),
        "inferrsi_commit": revision,
    }
    archive = archive_reference(delivery_dir, archive_manifest) if archive_manifest else None
    config = config_snapshot(facts)
    execution = execution_trace(result)
    outcome = result_trace(result, acceptance_issue is not None)
    files = {
        ARTIFACTS["model_config"]: json_bytes(config),
        ARTIFACTS["execution"]: json_bytes(execution),
        ARTIFACTS["result"]: json_bytes(outcome),
    }
    if prompt and (content := sanitize_prompt(prompt)).strip():
        files[ARTIFACTS["prompt"]] = content.encode("utf-8")
    unavailable = {key: "unavailable" for key, value in identity.items() if value is None}
    for group, fields in config.items():
        unavailable.update({f"{group}.{key}": "unavailable" for key, value in fields.items()
                            if value is None})
    if not archive:
        unavailable["raw_evidence"] = "unavailable"
    if outcome["metrics"] is None:
        unavailable["metrics"] = "withheld" if result["metrics"] is not None else "unavailable"
    captured = datetime.now(timezone.utc)
    started = utc(result["execution"].get("started_at"))
    if started is None:
        unavailable["run_start"] = "unavailable"
    artifacts = [
        {"role": role, "path": name, "sha256": sha256(files[name]), "availability": "included"}
        if name in files else {
            "role": role, "path": None, "sha256": None,
            "availability": "withheld" if omit_prompt else "unavailable",
        }
        for role, name in ARTIFACTS.items()
    ]
    stamp = (started or captured).strftime("%Y%m%dT%H%M%SZ")
    for _ in range(8):
        record_id = f"{stamp}-{uuid4().hex[:12]}"
        manifest = {
            "schema_version": 1, "record_id": record_id, "captured_at": iso(captured),
            "run_started_at": iso(started), "timestamp_basis": "run_start" if started
            else "first_capture",
            **identity, "run_facts_provenance": "user_reported",
            "execution_status": execution["status"], "assessment_verdict": outcome["verdict"],
            "source_format": SOURCE_SCHEMA, "source_version": 1,
            "acceptance_issue": acceptance_issue, "archive": archive, "artifacts": artifacts,
            "omissions": unavailable,
        }
        if (output_root / record_id).exists():
            continue
        try:
            return publish_files(
                output_root, record_id, {**files, "record.json": json_bytes(manifest)}
            )
        except FileExistsError:
            continue
    raise ValueError("Unable to allocate an unused record ID")


def validate_config(config):
    require_fields(config, {"agent_model", "optimized_model"}, "model config")
    if any(not isinstance(group, dict) for group in config.values()):
        raise ValueError("Invalid model config group")
    if config != config_snapshot(config):
        raise ValueError("Invalid model config fields or values")


def validate_execution(execution):
    require_fields(execution, {
        "namespace", "status", "started_at", "ended_at", "completion", "stop_code", "attempts",
    }, "execution trace")
    if (execution["namespace"] != SOURCE_NAMESPACE
            or not valid_choice(execution["status"], EXECUTION_STATES)
            or not valid_choice(execution["completion"], COMPLETION_STATES)
            or not valid_choice(execution["stop_code"], STOP_CODES)
            or any(execution[key] is not None and utc(execution[key]) is None
                   for key in ("started_at", "ended_at"))):
        raise ValueError("Invalid execution trace values")
    attempts = execution["attempts"]
    if attempts is None:
        return
    if not isinstance(attempts, list):
        raise ValueError("Invalid execution attempts")
    for ordinal, attempt in enumerate(attempts, 1):
        require_fields(attempt, {"ordinal", "phase", "status", "outcome", "verdict"}, "attempt")
        if (positive_int(attempt["ordinal"]) != ordinal
                or not valid_choice(attempt["phase"], PHASES)
                or not valid_choice(attempt["status"], EXECUTION_STATES)
                or not valid_choice(attempt["outcome"], ATTEMPT_OUTCOMES)
                or not valid_choice(attempt["verdict"], VERDICTS)):
            raise ValueError("Invalid execution attempt values")


def validate_result(result):
    require_fields(result, {
        "outcome", "final_status", "assessment", "verdict", "provenance", "verification",
        "delivery_accepted", "gap_codes", "metrics",
    }, "result trace")
    if (not valid_choice(result["outcome"], OUTCOMES)
            or not valid_choice(result["final_status"], EXECUTION_STATES)
            or not valid_choice(result["assessment"], ASSESSMENT_STATES)
            or not valid_choice(result["verdict"], VERDICTS)
            or not valid_choice(result["provenance"], PROVENANCE_KINDS)
            or not valid_choice(result["verification"], VERIFICATION_STATES)
            or type(result["delivery_accepted"]) is not bool):
        raise ValueError("Invalid result trace values")
    gap_codes = result["gap_codes"]
    if not isinstance(gap_codes, list) or any(
        choice(value, GAP_CODES | {"OTHER_SOURCE_GAP"}) is None for value in gap_codes
    ):
        raise ValueError("Invalid result gap codes")
    metrics = result["metrics"]
    if metrics is None:
        return
    if not isinstance(metrics, list):
        raise ValueError("Invalid result metrics")
    for metric in metrics:
        if not isinstance(metric, dict) or not isinstance(metric.get("sample_counts"), dict):
            raise ValueError("Invalid result metric")
        projected = metric_projection({
            **metric, "comparability": {"comparable": metric.get("comparable")},
        })
        if metric != projected:
            raise ValueError("Invalid result metric fields or values")


PROJECTION_VALIDATORS = {
    "model_config": validate_config,
    "execution": validate_execution,
    "result": validate_result,
}


def _reject_nonfinite(token):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _load_json_strict(raw):
    data = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique_fields,
        parse_constant=_reject_nonfinite,
    )
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def _is_ip(candidate, *, version):
    try:
        return ipaddress.ip_address(candidate).version == version
    except ValueError:
        return False


def _parse_optimization_log_bytes(raw):
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from inferrsi.harness.records.optimization_log import parse_optimization_log

    try:
        return parse_optimization_log(raw)
    except ValueError:
        raise ValueError("Invalid campaign-trace optimization_log v2 artifact") from None


def _scan_campaign_trace_privacy(files):
    for rel, raw in sorted(files.items()):
        text = raw.decode("utf-8")
        for label, pattern in CAMPAIGN_TRACE_FORBIDDEN:
            if pattern.search(text):
                raise ValueError(f"Privacy check failed ({label}) in {rel}")
        if any(_is_ip(ip, version=4) for ip in IPV4_CANDIDATE.findall(text)):
            raise ValueError(f"Privacy check failed (ipv4) in {rel}")
        for ip in IPV6_CANDIDATE.findall(text):
            if ("::" in ip or ip.count(":") >= 3) and _is_ip(ip, version=6):
                raise ValueError(f"Privacy check failed (ipv6) in {rel}")
        for url in URL_RE.findall(text):
            host = (urlparse(url).hostname or "").lower()
            if host not in ALLOWED_PUBLIC_HOSTS:
                raise ValueError(f"Privacy check failed (url host) in {rel}")


def _norm_scenario(value):
    return re.sub(r"[-_]", "", value.lower())


def _control_scenario_mean(control, scenario):
    target = _norm_scenario(scenario)
    metrics = control.get("metrics")
    if not isinstance(metrics, list):
        return None
    matches = []
    for entry in metrics:
        if not isinstance(entry, dict):
            continue
        entry_scen = entry.get("scenario")
        entry_id = entry.get("id")
        matched = (isinstance(entry_scen, str) and entry_scen == scenario) or (
            isinstance(entry_id, str)
            and _norm_scenario(entry_id.removeprefix("e2e-")) == target
        )
        if matched:
            val = number(entry.get("mean_s"))
            if val is not None and val > 0:
                matches.append(val)
    if len(matches) != 1:
        return None
    return matches[0]


def _nonneg_int(value, message):
    if type(value) is not int or value < 0:
        raise ValueError(message)
    return value


def _validate_campaign_trace_metrics(res_doc, known_cids, controls_by_id):
    for metric in res_doc["metrics"]:
        if not isinstance(metric, dict):
            raise ValueError("Invalid campaign-trace metric entry")
        cid = metric.get("candidate_id")
        if not isinstance(cid, str) or cid not in known_cids:
            raise ValueError("Metric candidate_id is not declared in execution trace")
        scenario = metric.get("scenario")
        if not isinstance(scenario, str) or not scenario.strip():
            raise ValueError("Invalid campaign-trace metric scenario")
        samples = metric.get("samples_s")
        if (not isinstance(samples, list) or not samples
                or any(number(x) is None for x in samples)
                or metric.get("sample_count") != len(samples)):
            raise ValueError("Invalid campaign-trace metric samples")
        exp_mean = round(sum(samples) / len(samples), 4)
        exp_med = round(statistics.median(samples), 4)
        if (number(metric.get("mean_s")) is None or abs(metric["mean_s"] - exp_mean) > 0.0002
                or number(metric.get("median_s")) is None
                or abs(metric["median_s"] - exp_med) > 0.0002):
            raise ValueError("Campaign-trace metric mean or median mismatch")
        s0 = number(metric.get("same_lease_s0_s"))
        if s0 is None or s0 <= 0:
            raise ValueError("Invalid campaign-trace reference latency")
        ref_binding = metric.get("reference_binding")
        ref_ids = metric.get("reference_control_ids")
        if (choice(ref_binding, CAMPAIGN_TRACE_REFERENCE_BINDINGS) is None
                or not isinstance(ref_ids, list)
                or not all(isinstance(x, str) and x.strip() for x in ref_ids)
                or len(set(ref_ids)) != len(ref_ids)):
            raise ValueError("Invalid campaign-trace reference control binding")
        if ref_binding == "bound_control":
            if not ref_ids:
                raise ValueError("bound_control metric requires reference_control_ids")
            ref_means = []
            for ref_id in ref_ids:
                ctrl = controls_by_id.get(ref_id)
                if ctrl is None:
                    raise ValueError(
                        "Reference control is not declared in baseline_and_control_runs"
                    )
                ctrl_mean = _control_scenario_mean(ctrl, scenario)
                if ctrl_mean is None:
                    raise ValueError("Reference control does not match metric scenario")
                ref_means.append(ctrl_mean)
            exp_s0 = sum(ref_means) / len(ref_means)
            if abs(s0 - exp_s0) > 0.0002:
                raise ValueError("Reference control mean_s disagrees with same_lease_s0_s")
        else:
            if ref_ids or metric.get("clears_minus_5pct_gate") is not None:
                raise ValueError(
                    "unverified_historical_reference must have empty reference_control_ids "
                    "and null clears_minus_5pct_gate"
                )
        exp_target = round(s0 * 0.95, 4)
        exp_delta = round((metric["mean_s"] - s0) / s0 * 100.0, 2)
        exp_margin = round((metric["mean_s"] - exp_target) * 1000.0, 1)
        if (number(metric.get("target_minus_5pct_s")) is None
                or abs(metric["target_minus_5pct_s"] - exp_target) > 0.0002
                or number(metric.get("delta_pct_vs_s0")) is None
                or abs(metric["delta_pct_vs_s0"] - exp_delta) > 0.01
                or number(metric.get("margin_to_gate_ms")) is None
                or abs(metric["margin_to_gate_ms"] - exp_margin) > 0.2):
            raise ValueError("Campaign-trace metric derived gate values mismatch")
        if (ref_binding == "bound_control"
                and metric.get("clears_minus_5pct_gate") is not (metric["mean_s"] <= exp_target)):
            raise ValueError("Campaign-trace metric derived gate values mismatch")
        quality = metric.get("quality")
        if quality is None:
            quality = {}
        if not isinstance(quality, dict):
            raise ValueError("Invalid campaign-trace metric quality")
        for sub in ("determinism", "t2va_parity_vs_b0", "t2va_parity_vs_bf16", "ref2va_gate"):
            sub_val = quality.get(sub)
            if sub_val is None:
                continue
            if not isinstance(sub_val, dict):
                raise ValueError("Invalid campaign-trace quality sub-gate")
            if (quality.get("verdict") == "PASS"
                    and sub_val.get("verdict") in FAILING_QUALITY_SUBGATES):
                raise ValueError("Failing quality sub-gate cannot be masked as PASS")


def _validate_campaign_trace_sessions(model_cfg, exec_doc):
    sessions = exec_doc.get("sessions")
    totals = exec_doc.get("session_totals")
    if (not isinstance(sessions, list)
            or not all(isinstance(s, dict) for s in sessions)
            or not isinstance(totals, dict)):
        raise ValueError("Invalid campaign-trace sessions")
    if (totals.get("session_count") != len(sessions)
            or totals.get("execution_sessions") != sum(
                1 for s in sessions if s.get("plane") == "execution"
            )
            or totals.get("control_plane_sessions") != sum(
                1 for s in sessions if s.get("plane") == "control_plane"
            )
            or totals.get("user_turns") != sum(
                _nonneg_int(s.get("user_turns", 0), "Invalid session user_turns")
                for s in sessions
            )
            or totals.get("assistant_turns") != sum(
                _nonneg_int(s.get("assistant_turns", 0), "Invalid session assistant_turns")
                for s in sessions
            )
            or totals.get("unattributed_assistant_turns") != sum(
                _nonneg_int(
                    s.get("unattributed_assistant_turns", 0),
                    "Invalid session unattributed_assistant_turns",
                )
                for s in sessions
            )
            or totals.get("tool_calls_total") != sum(
                _nonneg_int(s.get("tool_calls_total", 0), "Invalid session tool_calls_total")
                for s in sessions
            )):
        raise ValueError("Campaign-trace session_totals mismatch")
    provider_totals = {}
    session_model_turns = {}
    for sess in sessions:
        plane = sess.get("plane")
        if plane not in ("execution", "control_plane"):
            raise ValueError("Invalid campaign-trace session plane")
        sess_models = sess.get("models")
        if not isinstance(sess_models, dict):
            raise ValueError("Invalid campaign-trace session models map")
        sess_model_sum = 0
        for mid, count in sess_models.items():
            if (public_id(mid) is None or type(count) is not int or count < 0):
                raise ValueError("Invalid campaign-trace session model turn count")
            sess_model_sum += count
            bucket = session_model_turns.setdefault(mid, {"execution": 0, "control_plane": 0})
            bucket[plane] += count
        sess_unattr = _nonneg_int(
            sess.get("unattributed_assistant_turns", 0),
            "Invalid session unattributed_assistant_turns",
        )
        sess_asst = _nonneg_int(sess.get("assistant_turns", 0), "Invalid session assistant_turns")
        if sess_model_sum + sess_unattr != sess_asst:
            raise ValueError("Session model turns do not reconcile with assistant_turns")
        sess_tokens = sess.get("tokens_by_provider")
        if sess_tokens is None:
            sess_tokens = {}
        if not isinstance(sess_tokens, dict):
            raise ValueError("Invalid campaign-trace session tokens_by_provider")
        for prov, tok in sess_tokens.items():
            if not isinstance(prov, str) or not isinstance(tok, dict):
                raise ValueError("Invalid campaign-trace provider token counts")
            bucket = provider_totals.setdefault(
                prov,
                {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            )
            for key in bucket:
                bucket[key] += _nonneg_int(
                    tok.get(key, 0), "Invalid campaign-trace provider token counts"
                )
    totals_tokens = totals.get("tokens_by_provider")
    if totals_tokens is None:
        totals_tokens = {}
    if not isinstance(totals_tokens, dict) or totals_tokens != provider_totals:
        raise ValueError("Campaign-trace tokens_by_provider rollup mismatch")
    relay_models = model_cfg.get("relay_agent_models")
    if relay_models is None:
        relay_models = []
    if not isinstance(relay_models, list) or not all(
        isinstance(item, dict) for item in relay_models
    ):
        raise ValueError("Invalid campaign-trace relay_agent_models")
    agent_model = model_cfg.get("agent_model")
    if not isinstance(agent_model, dict):
        raise ValueError("Invalid campaign-trace agent_model")
    if len(relay_models) > 1 and agent_model.get("id") is not None:
        raise ValueError("Multi-model campaign-trace must leave agent_model.id as null")
    relay_sum = 0
    relay_by_id = {}
    for item in relay_models:
        if public_id(item.get("id")) is None:
            raise ValueError("Invalid relay model public identifier")
        exec_turns = _nonneg_int(item.get("execution_turns", 0), "Invalid relay model turns")
        ctrl_turns = _nonneg_int(item.get("control_plane_turns", 0), "Invalid relay model turns")
        expected = exec_turns + ctrl_turns
        if item.get("total_turns") != expected:
            raise ValueError("Relay model total_turns mismatch")
        relay_by_id[item["id"]] = {"execution": exec_turns, "control_plane": ctrl_turns}
        relay_sum += expected
    if relay_by_id != session_model_turns:
        raise ValueError("Per-session model turns do not reconcile with relay_agent_models")
    unattr = _nonneg_int(
        model_cfg.get("unattributed_assistant_turns", 0), "Invalid unattributed_assistant_turns"
    )
    if relay_sum + unattr != totals.get("assistant_turns"):
        raise ValueError("Model turn totals do not reconcile with session_totals.assistant_turns")


def _load_campaign_trace_record(directory, record_id, manifest_bytes, manifest):
    required_manifest = IDENTITY_FIELDS | {
        "schema_version", "bundle_kind", "source_format", "source_version", "record_id",
        "campaign_id", "provenance_mode", "captured_at", "run_started_at", "run_ended_at",
        "timestamp_basis", "agent_versions", "run_facts_provenance", "execution_status",
        "assessment_verdict", "acceptance_issue", "related_issue", "archive", "artifacts",
        "omissions", "privacy_audit",
    }
    require_fields(manifest, required_manifest, "campaign-trace manifest")
    if (type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["bundle_kind"] != "campaign-trace"
            or manifest["source_format"] != CAMPAIGN_TRACE_SCHEMA
            or type(manifest["source_version"]) is not int or manifest["source_version"] != 1
            or manifest["record_id"] != record_id
            or public_id(manifest["campaign_id"]) is None
            or manifest["run_facts_provenance"] != "user_reported"):
        raise ValueError("Invalid campaign-trace manifest identity or version")
    if choice(manifest["provenance_mode"], CAMPAIGN_TRACE_PROVENANCE_MODES) is None:
        raise ValueError("Invalid campaign-trace provenance_mode")
    captured = utc(manifest["captured_at"])
    started = utc(manifest["run_started_at"])
    ended = utc(manifest["run_ended_at"])
    if (captured is None or started is None or ended is None or ended < started
            or manifest["timestamp_basis"] != "run_start"
            or not record_id.startswith(started.strftime("%Y%m%dT%H%M%SZ") + "-")):
        raise ValueError("Invalid campaign-trace timestamps")
    omissions = manifest["omissions"]
    if not isinstance(omissions, dict) or not all(
        isinstance(k, str) and k.strip() and choice(v, CAMPAIGN_TRACE_OMISSIONS) is not None
        for k, v in omissions.items()
    ):
        raise ValueError("Invalid campaign-trace omissions")
    privacy_audit = manifest["privacy_audit"]
    if (not isinstance(privacy_audit, dict)
            or privacy_audit.get("redacted") is not True
            or any(type(v) is not bool or v is not True for v in privacy_audit.values())):
        raise ValueError("Invalid campaign-trace privacy_audit")
    for key in IDENTITY_FIELDS:
        value = manifest[key]
        if value is None:
            if key not in omissions:
                raise ValueError("Undocumented null identity field in campaign-trace")
        elif key == "inferrsi_commit":
            if not isinstance(value, str) or not COMMIT.fullmatch(value):
                raise ValueError("Invalid InferRSI commit")
        elif public_id(value) is None:
            raise ValueError("Invalid public identifier in campaign-trace manifest")
    for opt_issue in ("acceptance_issue", "related_issue"):
        if manifest[opt_issue] is not None and positive_int(manifest[opt_issue]) is None:
            raise ValueError(f"Invalid {opt_issue} reference")
    if not valid_choice(manifest["execution_status"], EXECUTION_STATES):
        raise ValueError("Invalid execution status")
    if not valid_choice(manifest["assessment_verdict"], VERDICTS):
        raise ValueError("Invalid recorded verdict")
    entries = manifest["artifacts"]
    if not isinstance(entries, list):
        raise ValueError("Invalid campaign-trace artifacts")
    for row in entries:
        require_fields(row, {"role", "path", "sha256", "bytes", "availability"}, "artifact")
    if [row["role"] for row in entries] != list(CAMPAIGN_TRACE_ARTIFACTS):
        raise ValueError("Campaign-trace artifact roles are missing, out of order, or duplicated")
    regular(directory / "trace", directory=True)
    files = {"record.json": manifest_bytes}
    docs = {}
    for row in entries:
        role, relative = row["role"], row["path"]
        if relative != CAMPAIGN_TRACE_ARTIFACTS[role] or row["availability"] != "included":
            raise ValueError("Unexpected campaign-trace artifact path or availability")
        raw = regular(directory / relative).read_bytes()
        if sha256(raw) != row["sha256"] or row["bytes"] != len(raw):
            raise ValueError("Campaign-trace artifact SHA-256 or byte count mismatch")
        files[relative] = raw
        docs[role] = _load_json_strict(raw)
    if sum(len(raw) for raw in files.values()) > CAMPAIGN_TRACE_MAX_BYTES:
        raise ValueError("Campaign-trace record exceeds 2 MiB budget")
    children = {child.name for child in directory.iterdir()}
    trace_files = {f"trace/{child.name}" for child in (directory / "trace").iterdir()}
    if (children - {"trace"}) | trace_files != set(files):
        raise ValueError("The record contains unlisted files or directories")
    _parse_optimization_log_bytes(files[CAMPAIGN_TRACE_ARTIFACTS["optimization_log"]])
    model_cfg, exec_doc = docs["model_config"], docs["execution"]
    res_doc, opt_log = docs["result"], docs["optimization_log"]
    for group in ("agent_model", "optimized_model"):
        grp = model_cfg.get(group)
        if not isinstance(grp, dict):
            raise ValueError(f"Invalid campaign-trace {group}")
        for key, value in grp.items():
            if value is None and f"{group}.{key}" not in omissions:
                raise ValueError(f"Undocumented null {group}.{key}")
            if isinstance(value, str) and key in ("id", "revision", "dtype", "quantization",
                                                  "backend") and public_id(value) is None:
                raise ValueError(f"Invalid public_id for {group}.{key}")
    if (exec_doc.get("namespace") != f"{CAMPAIGN_TRACE_SCHEMA}.{manifest['provenance_mode']}"
            or choice(exec_doc.get("status"), EXECUTION_STATES) is None
            or choice(exec_doc.get("completion"), COMPLETION_STATES) is None
            or choice(exec_doc.get("stop_code"), STOP_CODES) is None):
        raise ValueError("Invalid campaign-trace execution trace metadata")
    if not CAMPAIGN_TRACE_RESULT_REQUIRED_FIELDS <= res_doc.keys():
        raise ValueError("Invalid campaign-trace result fields")
    if (choice(res_doc["outcome"], OUTCOMES) is None
            or choice(res_doc["final_status"], EXECUTION_STATES) is None
            or choice(res_doc["assessment"], ASSESSMENT_STATES) is None
            or choice(res_doc["verdict"], VERDICTS) is None
            or res_doc["provenance"] != manifest["provenance_mode"]
            or choice(res_doc["verification"], VERIFICATION_STATES) is None
            or type(res_doc["delivery_accepted"]) is not bool
            or not isinstance(res_doc["gap_codes"], list)
            or not all(isinstance(g, str) and g.strip() for g in res_doc["gap_codes"])
            or not isinstance(res_doc["track_verdicts"], dict)
            or not isinstance(res_doc["metrics"], list)):
        raise ValueError("Invalid campaign-trace result values")
    if (manifest["execution_status"] != exec_doc.get("status")
            or manifest["assessment_verdict"] != res_doc["verdict"]):
        raise ValueError("Manifest status or verdict disagrees with trace files")
    _validate_campaign_trace_sessions(model_cfg, exec_doc)
    attempts = exec_doc.get("attempts")
    controls = exec_doc.get("baseline_and_control_runs")
    iterations = opt_log.get("iterations")
    if (not isinstance(attempts, list)
            or not all(isinstance(a, dict) for a in attempts)
            or not isinstance(controls, list)
            or not all(isinstance(c, dict) for c in controls)
            or not isinstance(iterations, list)
            or not all(isinstance(it, dict) for it in iterations)):
        raise ValueError("Invalid campaign-trace attempts, controls, or iterations")
    if len(controls) + len(attempts) != exec_doc.get("total_candidates"):
        raise ValueError("baseline_and_control_runs + attempts != total_candidates")
    if len(attempts) != len(iterations):
        raise ValueError("Execution attempts count differs from optimization_log iterations")
    for ordinal, (att, it) in enumerate(zip(attempts, iterations), 1):
        dec = it.get("decision")
        if not isinstance(dec, dict):
            raise ValueError("Invalid campaign-trace optimization_log decision")
        if (choice(att.get("phase"), CAMPAIGN_TRACE_PHASES) is None
                or choice(att.get("status"), EXECUTION_STATES) is None
                or choice(att.get("outcome"), CAMPAIGN_TRACE_ATTEMPT_OUTCOMES) is None
                or choice(att.get("performance_verdict"), VERDICTS) is None
                or choice(att.get("quality_verdict"), CAMPAIGN_TRACE_QUALITY_VERDICTS) is None):
            raise ValueError("Invalid campaign-trace execution attempt values")
        if (att.get("ordinal") != ordinal
                or att.get("campaign_round") != it.get("round")
                or att.get("candidate_id") != dec.get("candidate_id")
                or att.get("round_decision") != dec.get("outcome")
                or CAMPAIGN_TRACE_OUTCOME_TO_ATTEMPT.get(dec.get("outcome")) != att.get("outcome")):
            raise ValueError("Execution attempt disagrees with optimization_log iteration")
        rationale = it.get("rationale")
        reason = dec.get("reason")
        if ((rationale if isinstance(rationale, str) else "").strip()
                == (reason if isinstance(reason, str) else "").strip()):
            raise ValueError("Duplicate pre-run rationale and post-run decision.reason")
    controls_by_id = {
        c["candidate_id"]: c
        for c in controls
        if isinstance(c.get("candidate_id"), str)
    }
    known_cids = {
        a["candidate_id"] for a in attempts if isinstance(a.get("candidate_id"), str)
    } | set(controls_by_id)
    _validate_campaign_trace_metrics(res_doc, known_cids, controls_by_id)
    if manifest["provenance_mode"] in CAMPAIGN_TRACE_PROVENANCE_MODES:
        if (res_doc["verification"] != "unverified"
                or res_doc["delivery_accepted"] is not False
                or "EVIDENCE_UNVERIFIED" not in res_doc["gap_codes"]):
            raise ValueError("Reconstructed multi-session record must remain unverified")
    if res_doc["verification"] == "unverified" and (
        res_doc["verdict"] == "PASS" or manifest["assessment_verdict"] == "PASS"
    ):
        raise ValueError("Unverified campaign-trace record cannot claim verdict='PASS'")
    for track in res_doc["track_verdicts"].values():
        if not isinstance(track, dict):
            raise ValueError("Invalid campaign-trace track_verdicts entry")
        if track.get("lossy") is True and track.get("quality_verdict") == "PASS":
            raise ValueError("Lossy track cannot claim quality_verdict='PASS'")
        if track.get("goal_cleared") is False and track.get("verdict") == "PASS":
            raise ValueError("Track with goal_cleared=False cannot claim verdict='PASS'")
    _scan_campaign_trace_privacy(files)
    return manifest, files


def load_record(directory):
    """Return the exact validated public bytes for staging, or fail without copying anything."""
    regular(directory, directory=True)
    record_id = directory.name
    if not re.fullmatch(RECORD_ID, record_id):
        raise ValueError("Invalid record directory name")
    manifest_bytes = regular(directory / "record.json").read_bytes()
    manifest = json.loads(manifest_bytes, object_pairs_hook=unique_fields)
    if isinstance(manifest, dict) and manifest.get("source_format") == CAMPAIGN_TRACE_SCHEMA:
        manifest = _load_json_strict(manifest_bytes)
        return _load_campaign_trace_record(directory, record_id, manifest_bytes, manifest)
    require_fields(manifest, IDENTITY_FIELDS | {
        "schema_version", "record_id", "captured_at", "run_started_at", "timestamp_basis",
        "run_facts_provenance", "execution_status", "assessment_verdict", "source_format",
        "source_version", "acceptance_issue", "archive", "artifacts", "omissions",
    }, "record manifest")
    if (type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["record_id"] != record_id or manifest["source_format"] != SOURCE_SCHEMA
            or type(manifest["source_version"]) is not int or manifest["source_version"] != 1):
        raise ValueError("Invalid record manifest identity or version")
    captured, started = utc(manifest["captured_at"]), utc(manifest["run_started_at"])
    purpose = "run_start" if started else "first_capture"
    if (captured is None or (manifest["run_started_at"] is not None and started is None)
            or manifest["timestamp_basis"] != purpose
            or not record_id.startswith((started or captured).strftime("%Y%m%dT%H%M%SZ") + "-")):
        raise ValueError("Invalid record timestamp basis")
    omissions = manifest["omissions"]
    if (not isinstance(omissions, dict) or not omissions.keys() <= OMISSION_FIELDS
            or any(choice(value, OMISSIONS) is None for value in omissions.values())):
        raise ValueError("Invalid record omissions")
    for key in IDENTITY_FIELDS:
        value = manifest[key]
        if ((value is None and key not in omissions)
                or (value is not None and public_id(value) is None)):
            raise ValueError("Invalid or undocumented run provenance")
    revision = manifest["inferrsi_commit"]
    if revision is not None and not COMMIT.fullmatch(revision):
        raise ValueError("Invalid InferRSI commit")
    if manifest["run_facts_provenance"] != "user_reported":
        raise ValueError("Invalid run facts provenance")
    issue = manifest["acceptance_issue"]
    if issue is not None and positive_int(issue) is None:
        raise ValueError("Invalid acceptance issue reference")
    if (archive := manifest["archive"]) is not None:
        if (not isinstance(archive, dict)
                or set(archive) != {"id", "url", "sha256"}
                or public_id(archive["id"]) is None
                or not isinstance(archive["url"], str)
                or not PUBLIC_ARCHIVE.fullmatch(archive["url"])
                or not isinstance(archive["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", archive["sha256"])):
            raise ValueError("Invalid public archive reference")
    if not valid_choice(manifest["execution_status"], EXECUTION_STATES):
        raise ValueError("Invalid execution status")
    if not valid_choice(manifest["assessment_verdict"], VERDICTS):
        raise ValueError("Invalid recorded verdict")
    entries = manifest["artifacts"]
    if not isinstance(entries, list):
        raise ValueError("Invalid record artifacts")
    for row in entries:
        require_fields(row, {"role", "path", "sha256", "availability"}, "artifact")
    if [row["role"] for row in entries] != list(ARTIFACTS):
        raise ValueError("Artifact roles are missing, out of order, or duplicated")
    regular(directory / "trace", directory=True)
    files = {"record.json": manifest_bytes}
    for row in entries:
        role, relative = row["role"], row["path"]
        if role == "prompt" and relative is None:
            if choice(row["availability"], OMISSIONS) is None or row["sha256"] is not None:
                raise ValueError("A missing prompt requires an explicit gap")
            continue
        if relative != ARTIFACTS[role] or row["availability"] != "included":
            raise ValueError("Unexpected artifact path or availability")
        raw = regular(directory / relative).read_bytes()
        if sha256(raw) != row["sha256"]:
            raise ValueError("Record artifact SHA-256 mismatch")
        if role == "prompt":
            raw.decode("utf-8")
        else:
            projection = json.loads(raw, object_pairs_hook=unique_fields)
            PROJECTION_VALIDATORS[role](projection)
            if role == "result" and projection["metrics"] is not None and issue is None:
                raise ValueError("Result metrics require a public acceptance issue")
        files[relative] = raw
    children = {child.name for child in directory.iterdir()}
    trace_files = {f"trace/{child.name}" for child in (directory / "trace").iterdir()}
    if (children - {"trace"}) | trace_files != set(files):
        raise ValueError("The record contains unlisted files or directories")
    return manifest, files
