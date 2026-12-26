"""Export a local review of selected evidence. No execution, upload or training."""
import argparse
import json
import math
import re
import subprocess
from pathlib import Path
from statistics import median

from . import case_catalog
from . import evidence_archives as archive
from . import optimization_records as records
from .search_path import from_campaign, from_log
from .task_profile import read_profile
from .validate_evidence import safe_path, validate_inventory

# isort: split
# Load the checkout readers first to support an uninstalled source tree.
from inferrsi.apps.views import case_trace as ct  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OMISSION_FIELDS = records.OMISSION_FIELDS | {
    "prompt", "raw_transcripts", "profiler_traces", "knowledge_captures",
}


def _pick(row, *fields):
    if not isinstance(row, dict) or not all(key in row for key in fields):
        raise ValueError("Incomplete trace entry")
    return {key: row[key] for key in fields}


def _view(kind, name, root, reasons, **values):
    return {"kind": kind, "name": name, "root": root, "split": None,
            "eligible_for_evolver": False, "exclusion_reasons": reasons,
            "attempts": [], "controls": [], "verdict": None, **values}


def _execution_row(raw, *, control):
    # A verified file digest covers every field, including producer extensions.
    # Only project the fields reviewed for this view, also inside nested metrics.
    row = _pick(raw, "candidate_id", "campaign_round")
    if (records.public_id(row["candidate_id"]) is None
            or type(row["campaign_round"]) is not int or row["campaign_round"] < 0):
        raise ValueError("Invalid campaign measurement identity")
    if control:
        row.update(_pick(raw, "role"))
        for key in ("state", "purpose"):
            if key in raw:
                row[key] = raw[key]
        if not all(isinstance(row.get(k, ""), str) for k in ("role", "state", "purpose")):
            raise ValueError("Invalid control metadata")
        if "metrics" in raw:
            if not isinstance(raw["metrics"], list):
                raise ValueError("Invalid control metrics")
            row["execution_metrics"] = []
            for metric in raw["metrics"]:
                values = _pick(metric, "id", "mean_s")
                if (not isinstance(values["id"], str) or records.number(values["mean_s"]) is None
                        or (metric.get("peak_vram_gib") is not None
                            and records.number(metric["peak_vram_gib"]) is None)):
                    raise ValueError("Invalid control measurement")
                if "peak_vram_gib" in metric:
                    values["peak_vram_gib"] = metric["peak_vram_gib"]
                row["execution_metrics"].append(values)
    else:
        row.update(_pick(raw, "ordinal", "phase", "status", "outcome", "round_decision",
                         "performance_verdict", "quality_verdict"))
        if type(row["ordinal"]) is not int:
            raise ValueError("Invalid attempt ordinal")
        if "upstream_prs" in raw:
            prs = raw["upstream_prs"]
            if not isinstance(prs, list) or not all(records.positive_int(n) for n in prs):
                raise ValueError("Invalid upstream pull request references")
            row["upstream_prs"] = prs
    if "session_alias" in raw:
        if records.public_id(raw["session_alias"]) is None:
            raise ValueError("Invalid session alias")
        row["session_alias"] = raw["session_alias"]
    return row


def campaign(directory):
    try:
        meta, files = records.load_record(directory)
    except (KeyError, TypeError, RecursionError, OSError) as exc:
        raise ValueError("Invalid campaign record") from exc
    if meta["source_format"] != records.CAMPAIGN_TRACE_SCHEMA:
        raise ValueError("Select a reconstructed campaign-trace v1 record")
    paths = records.CAMPAIGN_TRACE_ARTIFACTS
    execution, result, log, config = (
        json.loads(files[paths[k]]) for k in ("execution", "result", "optimization_log",
                                              "model_config")
    )
    if log["campaign_id"] != meta["campaign_id"]:
        raise ValueError("Campaign and search path identity mismatch")
    search = from_log(log)
    # The owner loader validates positional binding only for this record format.
    attempts = [_execution_row(r, control=False) for r in execution["attempts"]]
    controls = [_execution_row(r, control=True) for r in execution["baseline_and_control_runs"]]
    rows = {}
    for group, items in (("attempts", attempts), ("baseline_and_control_runs", controls)):
        for i, item in enumerate(items):
            key = item["candidate_id"], item["campaign_round"]
            if key in rows:
                raise ValueError("Ambiguous campaign measurement identity")
            rows[key] = item
            item.update(ref=f"{paths['execution']}#/{group}/{i}", metrics=[])
    for i, metric in enumerate(result["metrics"]):
        number = metric.get("campaign_round")
        row = rows.get((metric["candidate_id"], number)) if type(number) is int else None
        if row is None:
            raise ValueError("Measurement has no matching attempt or control")
        row["metrics"].append({
            **_pick(metric, "scenario", "reference_binding", "reference_control_ids",
                    "sample_count", "mean_s"), "ref": f"{paths['result']}#/metrics/{i}",
        })
    for i, (item, step) in enumerate(zip(attempts, log["iterations"], strict=True)):
        item.update(**_pick(step, "hypothesis", "rationale", "knowledge_refs"),
                    next_step=step.get("next_step"),
                    reason=step["decision"]["reason"],
                    log_ref=f"{paths['optimization_log']}#/iterations/{i}")
    model = config["optimized_model"].get("id")
    sessions = [_pick(s, "plane", "alias") for s in execution["sessions"]]
    if records.public_id(model) is None or any(records.public_id(s["alias"]) is None
                                               for s in sessions):
        raise ValueError("Invalid public model or session identity")
    return _view(
        "campaign-trace", model, f"{archive.EVIDENCE_ROOT}/records/{directory.name}",
        ["unverified_reconstruction", "no_split", "no_delivery_proof"],
        **_pick(meta, "campaign_id", "record_id", "provenance_mode"),
        omissions={k: v for k, v in meta["omissions"].items() if k in OMISSION_FIELDS},
        **_pick(result, "verification", "verdict", "delivery_accepted", "gap_codes"),
        refs={a["path"]: a["sha256"] for a in meta["artifacts"]},
        attempts=attempts, controls=controls, sessions=sessions, search_path=search,
    )


def vats(repo, bundle):
    """Read the VATS diagnostic's hash-bound index, retaining every physical evaluation."""
    root = safe_path(records.evidence_root(repo), bundle)
    pins = archive.read_json(safe_path(root, "plan/retained-sha256.json"))

    def checked(name):
        raw = records.regular(safe_path(root, name)).read_bytes()
        if records.sha256(raw) != pins[name]:
            raise ValueError(f"Changed evidence: {name}")
        return raw

    index, summary = "results/trials.jsonl", "results/summary.json"
    rows = []
    for n, line in enumerate(checked(index).splitlines(), 1):
        item = archive.parse_json(line)
        rows.append({**_pick(item, "phase", "owner", "selection", "verdict", "score",
                             "calls", "candidate_sha256", "result_sha256"),
                     "status": item["attempt"], "ref": f"{index}#L{n}"})
    data = archive.parse_json(checked(summary))
    return _view("vats", bundle, f"{archive.EVIDENCE_ROOT}/{bundle}",
                 ["diagnostic_only", "no_split", "no_transfer_test"],
                 verification="index_hash_checked", attempts=rows, refs=_pick(pins, index, summary),
                 costs={**_pick(data, "root_seconds", "training_seconds"),
                        "online": [_pick(b, "arm", "seed", "online_seconds")
                                   for b in data["blocks"]]})


def _valid_ms(x):
    return type(x) in (float, int) and 0 < x < 1e12 and math.isfinite(x)


def _quality_counts(doc):
    passed, total = doc.get("quality_passed"), doc.get("quality_total")
    failed = doc.get("failed_seeds")
    if (type(total) is not int or total != 6 or type(passed) is not int
            or not 0 <= passed <= total or not isinstance(failed, list)
            or len(failed) != total - passed or not all(type(seed) is int for seed in failed)
            or len(set(failed)) != len(failed) or (failed and doc["verdict"] != "FAIL")):
        return None
    return {"passed": passed, "total": total}


def qwen(path=None):
    """Read a user-selected summary. Never follow paths inside the private document."""
    view = _view("qwen-a2", "Qwen-Image 2.1 Turbo", "trace/qwen_image",
                 ["protocol_only"] if path is None else ["summary_only", "no_split"],
                 verification="not_run" if path is None else "unverified", stage=None)
    if path is None:
        return view
    try:
        with records.regular(path).open("rb") as stream:
            raw = stream.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("Qwen summary exceeds 2 MiB")
        doc = archive.parse_json(raw.decode("utf-8"))
    except (OSError, RecursionError) as exc:
        raise ValueError("Unreadable Qwen summary") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("verdict"), str):
        raise ValueError("Invalid Qwen summary")
    stage = doc.get("stage")
    if stage not in ("preflight", "codex", "reconstruct", "round_retest",
                     "independent_retest", "finished") or doc["verdict"] not in records.VERDICTS:
        raise ValueError("Invalid Qwen summary")
    view.update(stage=stage, reported_verdict=doc["verdict"])
    seen = set()
    last = None
    loops = doc.get("optimization_loops", [])
    if not isinstance(loops, list):
        raise ValueError("Expected an array of Qwen loop receipts")
    for pos, loop in enumerate(loops, 1):
        if not isinstance(loop, dict):
            view["exclusion_reasons"].append("broken_chain")
            return view
        start, end = loop.get("starting_source_sha256"), loop.get("candidate_sha256")
        if (pos > 3 or type(loop.get("number")) is not int or loop["number"] != pos
                or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h)
                           for h in (start, end))
                or (last is not None and start != last) or end in seen or end == start
                or not all(_valid_ms(loop.get(k)) for k in ("starting_ms", "candidate_ms"))):
            view["exclusion_reasons"].append("broken_chain")
            return view
        seen.update((start, end))
        last = end
        view["attempts"].append({
            **_pick(loop, "number", "starting_source_sha256", "candidate_sha256",
                    "starting_ms", "candidate_ms"),
            "ref": f"result.json#/optimization_loops/{pos - 1}",
        })
    if stage != "finished":
        view["exclusion_reasons"].append("interrupted")
        return view
    groups = doc.get("group_medians_ms", {})
    retests = doc.get("round_retests", [])
    quality = _quality_counts(doc)
    if (len(view["attempts"]) != 3 or last != doc.get("candidate_source_sha256")
            or not isinstance(retests, list) or len(retests) != 3
            or not isinstance(groups, dict)
            or any(not isinstance(r, dict)
                   or r.get("receipt") != f"round-retest/loop-{n:02d}/verified.json"
                   or not isinstance(r.get("sha256"), str)
                   or not re.fullmatch("[0-9a-f]{64}", r["sha256"])
                   for n, r in enumerate(retests, 1))
            or type(doc.get("completed_optimization_rounds")) is not int
            or doc["completed_optimization_rounds"] != 3 or quality is None
            or any(not _valid_ms(doc.get(side + "_ms"))
                   or not isinstance(groups.get(side), list) or len(groups[side]) != 3
                   or not all(map(_valid_ms, groups[side]))
                   or median(groups[side]) != doc.get(side + "_ms")
                   for side in ("baseline", "candidate"))):
        view["exclusion_reasons"].append("incomplete_retest")
        return view
    view["group_medians_ms"] = _pick(groups, "baseline", "candidate")
    view["retest_refs"] = [_pick(r, "receipt", "sha256") for r in retests]
    view["reported_quality"] = quality
    view["reported_final"] = _pick(doc, "baseline_ms", "candidate_ms")
    return view


def _search_path(root):
    # A managed search can exist before any human-authored optimization log.
    from inferrsi.apps.views.managed_search_path import managed_path
    from inferrsi.harness.records.evidence import bounded_record_bytes

    raw, _ = bounded_record_bytes(root, "campaign.json", 2 * 1024 * 1024)
    manifest = archive.parse_json(raw) if raw else None
    if not isinstance(manifest, dict):
        raise ValueError("Invalid campaign manifest")
    if manifest.get("managed_optimization") is True:
        return managed_path(root)
    return from_campaign(root)


def _normalize_row(item, *, control=False):
    fields = dict(item)
    reference = fields["ref"]
    fields["round"] = fields.pop("campaign_round", fields.get("round"))
    if "number" in fields:
        fields["round"] = fields.pop("number")
        fields["phase"] = "loop"
    fields["decision"] = fields.pop("round_decision", None)
    if control:
        fields["phase"] = "control"
        fields["status"] = fields.pop("state", None)
    metrics = []
    for entry in fields.pop("metrics", []):
        if "mean_s" in entry:
            metrics.append(ct.metric("latency_mean", entry["mean_s"], "s", **{
                k: v for k, v in entry.items() if k != "mean_s"
            }))
        else:
            metrics.append(ct.metric(**entry))
    for k, label, unit in (("score", "task_score", None), ("starting_ms", "baseline", "ms"),
                           ("candidate_ms", "candidate", "ms")):
        value = fields.pop(k, None)
        if value is not None:
            metrics.append(ct.metric(label, value, unit, ref=reference))
    return ct.attempt(reference, metrics=metrics, **fields)


def _record_case(raw, case_id):
    fields = dict(raw)
    source = fields.pop("kind")
    path = fields.get("search_path")
    attempts = [_normalize_row(r) for r in fields.pop("attempts")]
    controls = [_normalize_row(r, control=True) for r in fields.pop("controls")]
    if path:
        # Resolve by the log's own identifiers, never by container position.
        links = {(s["round"], c["candidate_id"]): c for s in path["iterations"]
                 for c in s["candidates"]}
        for row in attempts:
            link = links.get((row["round"], row["candidate_id"]))
            if link:
                row["option_ids"] = link["option_ids"]
                row["extensions"]["why"] = link["why"]
    return ct.make_case(case_id, fields.pop("name"), source,
                        attempts=attempts, controls=controls, **fields)


def _session_case(directory):
    from inferrsi.apps.views.trace_review import managed_case

    path = _search_path(directory)
    if path["source"] == "managed":
        return managed_case(directory, path)
    return ct.from_search(path)


def build(repo, *, record=None, trials=None, result=None, profiles=(), searches=(),
          qwen_http=None, http_profile=None):
    audit = validate_inventory(repo)
    if audit["errors"]:
        raise ValueError("Inventory failed. Run tools/evidence/validate_evidence.py")
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "trace"], cwd=repo,
    ).decode().split("\0")
    entries = case_catalog.catalog(repo, tracked)
    sources = list(entries)
    for entry in audit["bundles"]:
        prefix = f"{archive.EVIDENCE_ROOT}/{entry['name']}"
        sources.append({"path": prefix, "kind": entry["kind"],
                        "files": sum(p.startswith(prefix + "/") for p in tracked),
                        "artifacts": [f for f in ("results/summary.json", "results/trials.jsonl",
                                                  "results/artifacts.json")
                                      if prefix + "/" + f in tracked]})
    cases = [_session_case(path) for path in searches]
    if record:
        if not re.fullmatch(records.RECORD_ID, record):
            raise ValueError("Expected one public record ID")
        raw = campaign(safe_path(repo / archive.EVIDENCE_ROOT / "records", record))
        cases.append(_record_case(raw, "record:" + record))
    if trials:
        if not any(b["name"] == trials and b["kind"] == "campaign" for b in audit["bundles"]):
            raise ValueError("Select a registered campaign")
        cases.append(_record_case(vats(repo, trials), "campaign:" + trials))
    if http_profile is not None and qwen_http is None:
        raise ValueError("An HTTP clock requires --qwen-http for the same run")
    if qwen_http is not None:
        from inferrsi.apps.views.qwen_http_trace import baseline_case

        clock = None
        if http_profile is not None:
            with records.regular(http_profile).open("rb") as stream:
                raw = stream.read(4 * 1024 * 1024 + 1)
            if len(raw) > 4 * 1024 * 1024:
                raise ValueError("Profile exceeds 4 MiB")
            clock = archive.parse_json(raw)
            if not isinstance(clock, dict):
                raise ValueError("Expected an HTTP profile object")
        cases.append(baseline_case(qwen_http, profile=clock))
    profile_cases = [ct.from_profile(read_profile(p)) for p in profiles]
    for entry in entries:
        key = entry["case_id"]
        if key == "qwen_image":
            case = _record_case(qwen(result), key)
        elif key == "qwen_image_http":
            if qwen_http is not None:
                continue
            case = case_catalog.http_snapshot(repo, entry)
        elif key == "inkling2_mini_mlx":
            case = _record_case(case_catalog.inkling(repo, entry), key)
        elif key in case_catalog.REVIEWED_SNAPSHOTS:
            case = case_catalog.reviewed_snapshot(repo, entry)
        else:
            case = ct.make_case(key, entry["name"], entry["kind"], root=entry["path"],
                                verification="not_run", exclusion_reasons=["protocol_only"])
        case["extensions"]["entrypoint"] = entry["entrypoint"]
        cases.append(case)
    cases.extend(profile_cases)
    prefer_search = bool(searches or (record and not profiles and qwen_http is None))
    return ct.review(cases, sources=sources, prefer_search=prefer_search,
                     checkout_head=subprocess.check_output(
                         ["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                     audit={"evidence_bundles": len(audit["bundles"]),
                            "checked_hashes": audit["checked_hashes"],
                            "unavailable_messages": len(audit["unavailable"])})


def export(data, output, *, repo=None):
    root = (repo or ROOT).resolve()
    target = output.resolve()
    if any(target.is_relative_to((root / p).resolve()) for p in ("evidence", "trace")):
        raise ValueError("Keep generated views outside source directories")
    from inferrsi.apps.views.trace_review import render_trace

    payload, html = render_trace(data)
    target.mkdir(parents=True, exist_ok=False)
    (target / "trace.json").write_text(payload + "\n", encoding="utf-8")
    (target / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", help="Reviewed multi-session record ID")
    parser.add_argument("--vats", help="Registered VATS diagnostic bundle name")
    parser.add_argument("--qwen-result", type=Path, help="Optional local A2 result.json")
    parser.add_argument("--qwen-http", type=Path, help="Clean Qwen HTTP baseline CI directory")
    parser.add_argument("--qwen-http-profile", type=Path, help="Measured clock with receipt_sha256")
    parser.add_argument("--search-campaign", action="append", type=Path, default=[],
                        help="Local managed session or reviewed optimization log (repeatable)")
    parser.add_argument("--task-profile", action="append", type=Path, default=[],
                        help="Attach a reviewed task-relative profile (repeatable)")
    parser.add_argument("--output", type=Path, required=True, help="New local directory")
    args = parser.parse_args()
    try:
        data = build(ROOT, record=args.record, trials=args.vats, result=args.qwen_result,
                     profiles=args.task_profile, searches=args.search_campaign,
                     qwen_http=args.qwen_http, http_profile=args.qwen_http_profile)
        export(data, args.output, repo=ROOT)
    except ValueError as exc:
        parser.error(str(exc))
