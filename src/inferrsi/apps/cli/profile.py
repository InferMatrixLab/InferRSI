"""Read-only offline profiling operations."""

import argparse
from pathlib import Path


class _SingleExpectedRanksAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "may only be specified once")
        setattr(namespace, self.dest, values)


def _parse_expected_ranks(raw: str) -> list[int]:
    from ...harness.profiler.summary import MAX_EXPECTED_RANKS

    if not isinstance(raw, str):
        raise ValueError("--expected-ranks must be a comma-separated list of rank IDs")
    tokens = raw.split(",")
    if len(tokens) > MAX_EXPECTED_RANKS:
        raise ValueError(f"--expected-ranks accepts at most {MAX_EXPECTED_RANKS} entries")
    ranks: list[int] = []
    seen: set[int] = set()
    for part in tokens:
        token = part.strip(" ")
        if not token or not (token.isascii() and token.isdigit()):
            raise ValueError(
                f"invalid --expected-ranks entry {part!r}: expected non-negative ASCII integer"
            )
        value = int(token, 10)
        if value in seen:
            raise ValueError(f"duplicate expected rank {value} in --expected-ranks")
        seen.add(value)
        ranks.append(value)
    return ranks


def add_parser(commands):
    profile = commands.add_parser("profile", help="Replay and compare offline diagnostic evidence")
    actions = profile.add_subparsers(dest="profile_action", required=True)
    summarize = actions.add_parser("summarize", help="Replay a retained capture")
    source = summarize.add_mutually_exclusive_group(required=True)
    source.add_argument("--directory", type=Path, help="Campaign containing a verified receipt")
    source.add_argument(
        "--source", type=Path, help="Existing raw capture from an external campaign"
    )
    summarize.add_argument("--decoder-version", help="Wire version for external raw evidence")
    summarize.add_argument("--capture-id", required=True)
    summarize.add_argument("--session-id", help="Session in an Omni duplex benchmark ledger")
    summarize.add_argument("--ledger", type=Path, help="vLLM-Omni session.stats snapshot")
    summarize.add_argument(
        "--diagnosis-draft",
        action="store_true",
        help="Print a compact evidence draft for session diagnose --evidence",
    )
    summarize.add_argument(
        "--cross-rank",
        action="store_true",
        help="Include clock-safe cross-rank summary for multi-trace archive captures",
    )
    summarize.add_argument(
        "--expected-ranks",
        action=_SingleExpectedRanksAction,
        default=None,
        help=(
            "Comma-separated expected rank IDs for --cross-rank using the exact IDs recorded "
            "in the traces (no global/subgroup rank conversion; e.g. 0,1)"
        ),
    )
    compare = actions.add_parser("compare", help="Compare two planned sets of retained repeats")
    compare.add_argument("--directory", type=Path, required=True)
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument(
        "--bindings-sha256",
        help="Expected SHA-256 of the capture bindings from an independent workload record",
    )
    compare.add_argument(
        "--analysis-report", action="store_true", help="Include Analyzer's diagnostic report"
    )
    compare_policy = compare.add_mutually_exclusive_group()
    compare_policy.add_argument(
        "--analysis-policy",
        help="Named Analyzer ranking policy (e.g. default)",
    )
    compare_policy.add_argument(
        "--analysis-policy-file",
        type=Path,
        help="Path to a frozen candidate Analyzer ranking policy JSON",
    )


def _resolve_cli_analysis_policy(args):
    from ...harness.analyzer.analysis_policy import (
        load_analysis_policy_file,
        managed_analysis_policy,
    )

    policy_file = getattr(args, "analysis_policy_file", None)
    policy_name = getattr(args, "analysis_policy", None)
    if policy_file is not None:
        return load_analysis_policy_file(policy_file)
    if policy_name is not None:
        return managed_analysis_policy(policy_name)
    return None


def _frozen_plan_analysis_policy(root: Path):
    from ...harness.analyzer.analysis_policy import resolve_frozen_analysis_policy
    from ...harness.analyzer.attribution import bounded_json
    from ...harness.records import service_io

    plan_path = Path(root) / "plan.json"
    campaign_path = Path(root) / "campaign.json"

    campaign_doc = None
    if campaign_path.is_symlink() or campaign_path.exists():
        loaded_campaign, _ = bounded_json(campaign_path, service_io.JSON_SIZE_LIMIT)
        if not isinstance(loaded_campaign, dict):
            raise ValueError("Campaign record must be a JSON object")
        campaign_doc = loaded_campaign

    if not plan_path.is_symlink() and not plan_path.exists():
        if (
            campaign_doc is not None
            and service_io.is_service_record(campaign_doc)
            and any(
                key in campaign_doc for key in ("analysis_policy", "analysis_policy_source")
            )
        ):
            raise ValueError(
                "Managed service campaign declares a frozen analysis policy in campaign.json "
                "but plan.json is missing"
            )
        return None

    plan_doc, _ = bounded_json(plan_path, service_io.JSON_SIZE_LIMIT)
    if not isinstance(plan_doc, dict):
        raise ValueError("Plan record must be a JSON object")

    service_mode = service_io.is_service_record(plan_doc) or (
        campaign_doc is not None and service_io.is_service_record(campaign_doc)
    )
    if service_mode and campaign_doc is not None:
        if any(
            key in campaign_doc or key in plan_doc
            for key in ("analysis_policy", "analysis_policy_source")
        ):
            if (
                campaign_doc.get("analysis_policy") != plan_doc.get("analysis_policy")
                or campaign_doc.get("analysis_policy_source")
                != plan_doc.get("analysis_policy_source")
            ):
                raise ValueError("Frozen analysis policy differs between campaign records")
            return resolve_frozen_analysis_policy(plan_doc, service_mode=True)
        return None

    if "analysis_policy" not in plan_doc and "analysis_policy_source" not in plan_doc:
        return None
    return resolve_frozen_analysis_policy(plan_doc, service_mode=service_mode)


def comparison(
    root, manifest, *, bindings_sha256=None, include_analysis=False, analysis_policy=None
):
    from ...harness.analyzer.attribution import bounded_json
    from ...harness.analyzer.profile_diagnostics import compare_manifest

    doc, _ = bounded_json(manifest, 65536)
    effective_policy = analysis_policy
    if include_analysis and effective_policy is None:
        effective_policy = _frozen_plan_analysis_policy(Path(root))
    return compare_manifest(
        root,
        doc,
        bindings_sha256=bindings_sha256,
        include_analysis=include_analysis,
        analysis_policy=effective_policy,
    )


def _planned_projection(directory: Path, version, summary: dict) -> list[dict] | None:
    """Use optional scope metadata only after the retained capture has been verified."""
    from ...harness.profiler.summary import project
    from ...harness.records import service_io
    from ...harness.records.profile_evidence import DecoderVersion

    try:
        spec = service_io.read(directory / "plan.json").get("profiler")
    except (OSError, ValueError):
        # A missing or unreadable plan supplies no projection metadata.
        return None
    if not isinstance(spec, dict) or spec.get("decoder_version") != version:
        return None
    if version in (DecoderVersion.CHROME_JSON, DecoderVersion.CHROME_GZIP):
        return [{"member": None, "unavailable": "Chrome overviews do not provide scope durations"}]

    scopes = spec.get("scopes")
    projections = []
    for trace in summary.get("traces", [{"member": None, "summary": summary}]):
        try:
            if not isinstance(scopes, list):
                raise ValueError("Invalid planned profile scopes")
            facts = project(trace["summary"], scopes)
        except ValueError as error:
            facts = {"unavailable": str(error)}
        projections.append({"member": trace["member"], **facts})
    return projections


def report(args):
    if args.profile_action == "compare":
        return comparison(
            args.directory,
            args.manifest,
            bindings_sha256=args.bindings_sha256,
            include_analysis=args.analysis_report,
            analysis_policy=_resolve_cli_analysis_policy(args),
        )
    from ...harness.analyzer.attribution import bounded_json, suggestions
    from ...harness.analyzer.profile import replay_profile
    from ...harness.records import load_profile_receipt
    from ...harness.records.profile_evidence import DecoderVersion, raw_limit

    cross_rank = bool(getattr(args, "cross_rank", False))
    raw_expected_ranks = getattr(args, "expected_ranks", None)
    if raw_expected_ranks is not None and args.diagnosis_draft:
        raise ValueError("--expected-ranks cannot be combined with --diagnosis-draft")
    if cross_rank and args.diagnosis_draft:
        raise ValueError("--cross-rank cannot be combined with --diagnosis-draft")
    if raw_expected_ranks is not None and not cross_rank:
        raise ValueError("--expected-ranks requires --cross-rank")
    expected_ranks = (
        _parse_expected_ranks(raw_expected_ranks) if raw_expected_ranks is not None else None
    )

    if args.source:
        import hashlib

        from ...harness.profiler.decoders import decode_bytes
        from ...harness.records.optimization_log import read_regular

        version = DecoderVersion(args.decoder_version)
        raw = read_regular(args.source, raw_limit(version))
        summary = decode_bytes(raw, version)
        digest = hashlib.sha256(raw).hexdigest()
    else:
        if args.decoder_version is not None:
            raise ValueError("retained captures pin the decoder in their receipt")
        receipt = load_profile_receipt(args.directory, args.capture_id)
        summary = replay_profile(args.directory, receipt)
        digest = receipt.raw_sha256
        version = receipt.decoder_version
    cross_rank_summary = None
    if cross_rank:
        from ...harness.profiler.summary import summarize_archive

        cross_rank_summary = summarize_archive(summary, expected_ranks=expected_ranks)
    ledger = bounded_json(args.ledger, 16 << 20) if args.ledger else None
    # Legacy Chrome overviews omit the decoder version. Add it only for attribution.
    attribution_summary = summary
    if version in (DecoderVersion.CHROME_JSON, DecoderVersion.CHROME_GZIP):
        attribution_summary = {**summary, "decoder_version": version}
    candidates = suggestions(attribution_summary, args.capture_id, digest, ledger, args.session_id)
    report = {
        "capture_id": args.capture_id,
        "decoder_version": version,
        "raw_sha256": digest,
        "source": "external" if args.source else "retained",
        "suggestions": candidates[:8] if args.diagnosis_draft else candidates,
        "timeline": "independent_session_clock" if ledger else "profiler_only",
    }
    if not args.diagnosis_draft:
        report["summary"] = summary
        if args.directory:
            projection = _planned_projection(args.directory, version, summary)
            if projection is not None:
                report["projection"] = projection
        if cross_rank_summary is not None:
            report["cross_rank_summary"] = cross_rank_summary
    return report
