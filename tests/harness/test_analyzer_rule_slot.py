"""Tests for the paired Analyzer ranking rule slot (AnalysisPolicy / AnalysisSpace)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest

from inferrsi.apps.cli import main as cli_main
from inferrsi.harness.analyzer import (
    ANALYSIS_VERSION,
    DEFAULT_ANALYSIS_POLICY,
    DEFAULT_ANALYSIS_WEIGHTS,
    AnalysisPolicy,
    AnalysisSpace,
    load_analysis_policy_file,
    managed_analysis_policy,
    resolve_frozen_analysis_policy,
)
from inferrsi.harness.analyzer.profile_diagnostics import (
    DEFAULT_PAIRED_METHOD,
    POLICY_PAIRED_METHOD,
    DiagnosticCapture,
    _analysis_report,
    _Comparison,
    compare_manifest,
    rank_paired_regions,
)
from inferrsi.harness.evaluator import profile_evidence, service_trial_gate
from inferrsi.harness.profiler import decode_profile
from inferrsi.harness.records import retain_profile
from tests.fixtures.service_reuse import settings
from tests.harness.test_profiler import MIN_PAIRS, _captures, _frozen_plan, _receipt

_EXPECTED_REPORT_KEYS = {
    "schema_version",
    "source",
    "formal_evidence",
    "required_formal_evidence",
    "status",
    "method",
    "conditions",
    "evidence_references",
    "hotspots",
    "coverage_gaps",
    "retest_request",
}

_EXPECTED_HOTSPOT_KEYS = {
    "scope",
    "path",
    "clock_domain",
    "baseline_median_us",
    "candidate_median_us",
}


# ---------------------------------------------------------------------------
# 1. Rule-slot contract: identity, editable space, four-mode freeze/resume
# ---------------------------------------------------------------------------


def test_analysis_policy_identity_receipt_and_strict_reconstruction():
    default_cfg = DEFAULT_ANALYSIS_POLICY.configuration()
    assert default_cfg == {
        "id": "default",
        "version": ANALYSIS_VERSION,
        "weights": dict(DEFAULT_ANALYSIS_WEIGHTS),
    }
    assert set(DEFAULT_ANALYSIS_WEIGHTS) == {
        "paired_candidate_share",
        "paired_confirmed_regression",
        "paired_uncertain_share",
        "min_share",
    }
    assert "config_sha256" not in default_cfg

    receipt = DEFAULT_ANALYSIS_POLICY.receipt()
    assert len(receipt["config_sha256"]) == 64
    assert AnalysisPolicy.from_configuration(receipt) == DEFAULT_ANALYSIS_POLICY
    assert AnalysisPolicy.from_configuration(default_cfg) == DEFAULT_ANALYSIS_POLICY

    candidate = AnalysisPolicy(
        "cand-reg-focus",
        {"paired_confirmed_regression": 2.5, "min_share": 0.1},
    )
    cand_receipt = candidate.receipt()
    assert AnalysisPolicy.from_configuration(cand_receipt) == candidate
    assert managed_analysis_policy(cand_receipt) == candidate
    assert managed_analysis_policy("default") == DEFAULT_ANALYSIS_POLICY


@pytest.mark.parametrize(
    "bad_config,match",
    [
        ("not-a-mapping", "mapping"),
        ({"id": "c1", "version": ANALYSIS_VERSION}, "id, version and weights only"),
        (
            {
                **DEFAULT_ANALYSIS_POLICY.configuration(),
                "id": "c1",
                "scorer_hook": "custom",
            },
            "id, version and weights only",
        ),
        (
            {**DEFAULT_ANALYSIS_POLICY.configuration(), "id": "c1", "version": 999},
            "version",
        ),
        (
            {**DEFAULT_ANALYSIS_POLICY.configuration(), "id": "c1", "version": True},
            "version",
        ),
        (
            {
                "id": "c1",
                "version": ANALYSIS_VERSION,
                "weights": {"paired_candidate_share": 1.0},
            },
            "every parameter",
        ),
        (
            {
                "id": "c1",
                "version": ANALYSIS_VERSION,
                "weights": {**DEFAULT_ANALYSIS_WEIGHTS, "unknown_field": 1.0},
            },
            "every parameter",
        ),
        (
            {
                "id": "c1",
                "version": ANALYSIS_VERSION,
                "weights": {**DEFAULT_ANALYSIS_WEIGHTS, "paired_candidate_share": -1.0},
            },
            "finite and nonnegative",
        ),
        (
            {
                "id": "c1",
                "version": ANALYSIS_VERSION,
                "weights": {**DEFAULT_ANALYSIS_WEIGHTS, "paired_candidate_share": True},
            },
            "finite and nonnegative",
        ),
        (
            {
                "id": "c1",
                "version": ANALYSIS_VERSION,
                "weights": {**DEFAULT_ANALYSIS_WEIGHTS, "paired_candidate_share": math.nan},
            },
            "finite and nonnegative",
        ),
        (
            {
                "id": "c1",
                "version": ANALYSIS_VERSION,
                "weights": {**DEFAULT_ANALYSIS_WEIGHTS, "paired_candidate_share": math.inf},
            },
            "finite and nonnegative",
        ),
        (
            {
                "id": "c1",
                "version": ANALYSIS_VERSION,
                "weights": {**DEFAULT_ANALYSIS_WEIGHTS, "paired_candidate_share": -0.0},
            },
            "canonical",
        ),
        (
            {
                "id": "c1",
                "version": ANALYSIS_VERSION,
                "weights": {**DEFAULT_ANALYSIS_WEIGHTS, "min_share": 1.5},
            },
            r"\[0\.0, 1\.0\]",
        ),
        (
            {
                **AnalysisPolicy("c1", {"paired_confirmed_regression": 1.0}).receipt(),
                "config_sha256": "0" * 64,
            },
            "digest",
        ),
    ],
)
def test_analysis_policy_from_configuration_rejects_invalid_inputs(bad_config, match):
    with pytest.raises(ValueError, match=match):
        AnalysisPolicy.from_configuration(bad_config)


def test_candidate_cannot_reuse_registered_policy_name():
    with pytest.raises(ValueError, match="cannot reuse the registered name"):
        managed_analysis_policy(DEFAULT_ANALYSIS_POLICY.receipt())


def test_analysis_space_exact_rational_steps_and_fixed_fields():
    base = AnalysisPolicy("base-custom", {"paired_confirmed_regression": 0.5})
    space = AnalysisSpace(
        bounds={
            "paired_confirmed_regression": (0.0, 2.0, 0.1),
            "min_share": (0.0, 0.3, 0.05),
        },
        base=base,
    )
    # 0.3 on a 0.1 grid must pass despite binary floating-point representation.
    cand = space.apply("cand-03", {"paired_confirmed_regression": 0.3, "min_share": 0.15})
    assert cand.weights["paired_confirmed_regression"] == 0.3
    assert cand.weights["min_share"] == 0.15
    assert cand.weights["paired_candidate_share"] == base.weights["paired_candidate_share"]

    doc = space.document()
    rebuilt = AnalysisSpace.from_document(doc)
    assert rebuilt == space
    assert rebuilt.digest() == space.digest()

    with pytest.raises(ValueError, match="steps of 0.1"):
        space.apply("cand-offgrid", {"paired_confirmed_regression": 0.25})
    with pytest.raises(ValueError, match=r"\[0\.0, 2\.0\]"):
        space.apply("cand-oob", {"paired_confirmed_regression": 2.5})
    with pytest.raises(ValueError, match="fixed at"):
        space.apply("cand-fixed", {"paired_candidate_share": 2.0})
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        AnalysisSpace(bounds={"min_share": (0.0, 1.5, 0.1)})


def test_resolve_frozen_analysis_policy_four_modes_and_negative_cases(tmp_path):
    assert resolve_frozen_analysis_policy({}) == DEFAULT_ANALYSIS_POLICY
    assert resolve_frozen_analysis_policy({}, service_mode=True) == DEFAULT_ANALYSIS_POLICY

    cand = AnalysisPolicy("cand-v1", {"paired_confirmed_regression": 2.0})

    # Ordinary named & candidate
    ord_named = {"analysis_policy": DEFAULT_ANALYSIS_POLICY.receipt()}
    assert resolve_frozen_analysis_policy(ord_named) == DEFAULT_ANALYSIS_POLICY

    ord_cand = {
        "analysis_policy": cand.receipt(),
        "analysis_policy_source": "configuration",
    }
    assert resolve_frozen_analysis_policy(ord_cand) == cand

    # Service-reuse named & candidate (no fingerprints allowed)
    svc_named = {"analysis_policy": DEFAULT_ANALYSIS_POLICY.configuration()}
    assert (
        resolve_frozen_analysis_policy(svc_named, service_mode=True)
        == DEFAULT_ANALYSIS_POLICY
    )

    svc_cand = {
        "analysis_policy": cand.configuration(),
        "analysis_policy_source": "configuration",
    }
    assert resolve_frozen_analysis_policy(svc_cand, service_mode=True) == cand

    with pytest.raises(ValueError, match="fingerprints"):
        resolve_frozen_analysis_policy(ord_cand, service_mode=True)
    with pytest.raises(ValueError, match="config_sha256"):
        resolve_frozen_analysis_policy(svc_cand, service_mode=False)
    with pytest.raises(ValueError, match="without analysis_policy"):
        resolve_frozen_analysis_policy({"analysis_policy_source": "configuration"})

    tampered_named = {
        "analysis_policy": {
            **DEFAULT_ANALYSIS_POLICY.receipt(),
            "weights": {**DEFAULT_ANALYSIS_WEIGHTS, "paired_confirmed_regression": 1.0},
        }
    }
    with pytest.raises(ValueError, match="does not match"):
        resolve_frozen_analysis_policy(tampered_named)

    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(cand.receipt()), encoding="utf-8")
    assert load_analysis_policy_file(policy_path) == cand

    bad_link = tmp_path / "link.json"
    bad_link.symlink_to(policy_path)
    with pytest.raises(ValueError):
        load_analysis_policy_file(bad_link)


# ---------------------------------------------------------------------------
# 2. Paired AnalysisReport: H0 equivalence, unequal totals, undefined, gaps
# ---------------------------------------------------------------------------


def _retain_per_rep_captures(
    root: Path,
    revision: str,
    per_rep_scopes: list[list[tuple[str, int]]],
) -> list[DiagnosticCapture]:
    captures = []
    for rep, scopes in enumerate(per_rep_scopes):
        events = []
        ts = 100 * rep
        for name, dur in scopes:
            events.append({
                "ph": "X",
                "cat": "user_annotation",
                "name": name,
                "pid": 1,
                "tid": 1,
                "ts": ts,
                "dur": dur,
            })
            ts += max(dur, 1) + 5
        raw = json.dumps({"traceEvents": events, "distributedInfo": {"rank": 0}}).encode()
        receipt = _receipt(raw, "kineto-summary-v1", revision, rep)
        source = root / f"source-{revision}-{rep}"
        source.write_bytes(raw)
        retain_profile(root, source, receipt, decode=decode_profile)
        captures.append(
            DiagnosticCapture(
                receipt.capture_id,
                rep,
                "comparison",
                "load",
                "0",
                "single_trace_us",
                "one request",
                None,
            )
        )
    return captures


def _write_frozen_bindings(
    root: Path,
    base: list[DiagnosticCapture],
    cand: list[DiagnosticCapture],
    scopes: list[str],
) -> tuple[dict, str]:
    bindings = {}
    for rev, arm in (("base", base), ("candidate", cand)):
        for c in arm:
            attempt_id = f"attempt-{rev}-{c.repetition}"
            bindings[attempt_id] = {
                "capture_id": c.capture_id,
                "revision": rev,
                "repetition": c.repetition,
                "comparison": c.comparison,
                "workload": c.workload,
                "rank": c.rank,
                "clock": c.clock,
                "window": c.window,
            }
    raw = json.dumps(bindings, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    (root / "profile-evidence/diagnostic-bindings.json").write_bytes(raw)
    (root / "plan.json").write_text(
        json.dumps({"profiler": {"workload": "load", "scopes": scopes}})
    )
    doc = {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in cand],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(len(base))),
        "scopes": scopes,
    }
    return doc, digest


def test_h0_matches_candidate_median_when_per_repetition_totals_vary(tmp_path):
    """Verify H0 uses one fixed denominator sum(candidate_medians), not median(v/t).

    With unequal per-repetition totals:
      reps 0..2: stage-a=30, stage-b=55, stage-c=15   (total=100)
      reps 3..5: stage-a=120, stage-b=60, stage-c=1000 (total=1180)
    candidate_median orders stage-c (507.5) > stage-a (75.0) > stage-b (57.5),
    while measurement.py's median-of-shares orders stage-c (0.499) > stage-b (0.300) > stage-a.
    H0 must strictly reproduce the #1098 (-candidate_median, name) order.
    """
    base_reps = [[("stage-a", 50), ("stage-b", 50), ("stage-c", 50)] for _ in range(MIN_PAIRS)]
    cand_reps = [
        [("stage-a", 30), ("stage-b", 55), ("stage-c", 15)],
        [("stage-a", 30), ("stage-b", 55), ("stage-c", 15)],
        [("stage-a", 30), ("stage-b", 55), ("stage-c", 15)],
        [("stage-a", 120), ("stage-b", 60), ("stage-c", 1000)],
        [("stage-a", 120), ("stage-b", 60), ("stage-c", 1000)],
        [("stage-a", 120), ("stage-b", 60), ("stage-c", 1000)],
    ]
    scopes = ["stage-a", "stage-b", "stage-c"]
    base = _retain_per_rep_captures(tmp_path, "base", base_reps)
    cand = _retain_per_rep_captures(tmp_path, "candidate", cand_reps)
    doc, digest = _write_frozen_bindings(tmp_path, base, cand, scopes)

    res = compare_manifest(tmp_path, doc, bindings_sha256=digest, include_analysis=True)
    regions = res["evidence"]["regions"]
    # Confirm measurement.py's per-rep median share actually disagrees with candidate_median.
    by_median_of_shares = sorted(regions, key=lambda n: (-regions[n]["candidate_share"], n))
    by_candidate_median = sorted(regions, key=lambda n: (-regions[n]["candidate_median"], n))
    assert by_median_of_shares == ["stage-c", "stage-b", "stage-a"]
    assert by_candidate_median == ["stage-c", "stage-a", "stage-b"]

    report = res["analysis_report"]
    assert report["status"] == "available"
    assert report["method"] == DEFAULT_PAIRED_METHOD
    assert [row["scope"] for row in report["hotspots"]] == by_candidate_median


def test_paired_analysis_report_h0_vs_h1_h2_min_share_replay_and_isolation(tmp_path, capsys):
    base_other = [("stage-reg", 20), ("stage-flat", 25)]
    cand_other = [("stage-reg", 35), ("stage-flat", 25)]
    base = _captures(tmp_path, "base", 100, other_scopes=base_other)
    cand = _captures(tmp_path, "candidate", 40, other_scopes=cand_other)
    scopes = ["stage", "stage-reg", "stage-flat"]
    doc = {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in cand],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(len(base))),
        "scopes": scopes,
    }
    plan = _frozen_plan(tmp_path)
    plan["manifest"].rename(tmp_path / "profile-evidence/diagnostic-bindings.json")
    digest = plan["manifest_sha256"]
    (tmp_path / "plan.json").write_text(
        json.dumps({"profiler": {"workload": "load", "scopes": scopes}})
    )

    # H0 preserves the exact #1098 AnalysisReport and hotspot schemas + ordering.
    h0 = compare_manifest(tmp_path, doc, bindings_sha256=digest, include_analysis=True)
    rep_h0 = h0["analysis_report"]
    assert set(rep_h0) == _EXPECTED_REPORT_KEYS
    assert rep_h0["schema_version"] == 1
    assert rep_h0["source"] == "retained_profile_replay"
    assert rep_h0["formal_evidence"] is False
    assert rep_h0["status"] == "available"
    assert rep_h0["method"] == DEFAULT_PAIRED_METHOD
    assert rep_h0["conditions"]["analysis_policy"] == DEFAULT_ANALYSIS_POLICY.receipt()
    assert rep_h0["coverage_gaps"] == [] and rep_h0["retest_request"] is None
    assert [row["scope"] for row in rep_h0["hotspots"]] == ["stage", "stage-reg", "stage-flat"]
    assert all(set(row) == _EXPECTED_HOTSPOT_KEYS for row in rep_h0["hotspots"])
    # rank_score is a policy score, never written into profile_evidence() region entries.
    assert all("rank_score" not in region for region in h0["evidence"]["regions"].values())

    # H1 (regression boost): stage-reg (0.35 + 1.0 * 0.15 = 0.50) outranks stage (0.40).
    h1_policy = AnalysisPolicy("cand-reg-boost", {"paired_confirmed_regression": 1.0})
    h1 = compare_manifest(
        tmp_path,
        doc,
        bindings_sha256=digest,
        include_analysis=True,
        analysis_policy=h1_policy,
    )
    rep_h1 = h1["analysis_report"]
    assert h1["evidence"] == h0["evidence"]
    assert set(rep_h1) == _EXPECTED_REPORT_KEYS
    assert rep_h1["method"] == POLICY_PAIRED_METHOD
    assert rep_h1["conditions"]["analysis_policy"] == h1_policy.receipt()
    assert [row["scope"] for row in rep_h1["hotspots"]] == ["stage-reg", "stage", "stage-flat"]
    ranked_h1, scores_h1 = rank_paired_regions(h1["evidence"]["regions"], h1_policy)
    assert ranked_h1 == ["stage-reg", "stage", "stage-flat"]
    assert scores_h1["stage-reg"] == pytest.approx(0.5)
    assert scores_h1["stage"] == pytest.approx(0.4)

    # H2 (uncertainty boost): stage-flat (no_clear_change: 0.25 + 0.25 = 0.50) outranks stage.
    h2_policy = AnalysisPolicy("cand-unc-boost", {"paired_uncertain_share": 1.0})
    h2 = compare_manifest(
        tmp_path,
        doc,
        bindings_sha256=digest,
        include_analysis=True,
        analysis_policy=h2_policy,
    )
    assert h2["analysis_report"]["method"] == POLICY_PAIRED_METHOD
    assert [row["scope"] for row in h2["analysis_report"]["hotspots"]] == [
        "stage-flat",
        "stage",
        "stage-reg",
    ]

    # min_share filters stage-flat (0.25 < 0.30) without breaking status or formal evidence.
    h3_policy = AnalysisPolicy("cand-min-share", {"min_share": 0.30})
    h3 = compare_manifest(
        tmp_path,
        doc,
        bindings_sha256=digest,
        include_analysis=True,
        analysis_policy=h3_policy,
    )
    assert h3["analysis_report"]["status"] == "available"
    assert [row["scope"] for row in h3["analysis_report"]["hotspots"]] == ["stage", "stage-reg"]

    # Deterministic CLI replay under reversed manifest entries with --analysis-policy-file.
    policy_file = tmp_path / "h1.json"
    policy_file.write_text(json.dumps(h1_policy.receipt()), encoding="utf-8")
    manifest_file = tmp_path / "profile-evidence/comparison.json"
    reversed_doc = {
        **doc,
        "baseline": list(reversed(doc["baseline"])),
        "candidate": list(reversed(doc["candidate"])),
    }
    manifest_file.write_text(json.dumps(reversed_doc), encoding="utf-8")
    rc = cli_main([
        "profile",
        "compare",
        "--directory",
        str(tmp_path),
        "--manifest",
        str(manifest_file),
        "--bindings-sha256",
        digest,
        "--analysis-report",
        "--analysis-policy-file",
        str(policy_file),
    ])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["analysis_report"] == rep_h1

    # Named policy CLI option resolves H0 identically.
    rc_named = cli_main([
        "profile",
        "compare",
        "--directory",
        str(tmp_path),
        "--manifest",
        str(manifest_file),
        "--bindings-sha256",
        digest,
        "--analysis-report",
        "--analysis-policy",
        "default",
    ])
    assert rc_named == 0
    assert json.loads(capsys.readouterr().out)["analysis_report"] == rep_h0

    # Formal Evaluator gate remains isolated from AnalysisReport.
    formal_plan = {"evaluation_settings": settings()}
    ref = {"measurements": {"values": {"a": 100, "b": 100}}}
    req = {"role": "candidate", "parent": ref, "initial": ref}
    meas = {"values": {"a": 120, "b": 100}}
    assert service_trial_gate(formal_plan, req, {**meas, "analysis_report": rep_h1}) == (
        service_trial_gate(formal_plan, req, meas)
    )


def test_undefined_observed_enters_uncertain_bucket():
    """A zero-baseline stage returns observed=='undefined' and belongs in uncertain bucket."""
    base_profiles = [{"breakdown": {"stage-dec": 100, "stage-zero": 0}} for _ in range(MIN_PAIRS)]
    cand_profiles = [{"breakdown": {"stage-dec": 60, "stage-zero": 40}} for _ in range(MIN_PAIRS)]
    evidence = profile_evidence(base_profiles, cand_profiles)
    assert evidence["status"] == "available"
    assert evidence["regions"]["stage-dec"]["observed"] == "decrease"
    assert evidence["regions"]["stage-zero"]["observed"] == "undefined"

    comparison = _Comparison(
        evidence=evidence,
        references=[],
        scopes={
            "stage-dec": ("host", ("stage-dec",)),
            "stage-zero": ("host", ("stage-zero",)),
        },
    )
    options = {
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "scopes": ["stage-dec", "stage-zero"],
        "repetitions": list(range(MIN_PAIRS)),
    }
    rep_h0 = _analysis_report(comparison, [], options, None)
    assert rep_h0["method"] == DEFAULT_PAIRED_METHOD
    assert [row["scope"] for row in rep_h0["hotspots"]] == ["stage-dec", "stage-zero"]

    # Under paired_uncertain_share=1.0, stage-zero gets 0.4 + 1.0 * 0.4 = 0.8 > stage-dec (0.6).
    h_unc = AnalysisPolicy("cand-undefined-uncertain", {"paired_uncertain_share": 1.0})
    rep_unc = _analysis_report(comparison, [], options, None, policy=h_unc)
    assert rep_unc["method"] == POLICY_PAIRED_METHOD
    assert [row["scope"] for row in rep_unc["hotspots"]] == ["stage-zero", "stage-dec"]
    ranked, scores = rank_paired_regions(evidence["regions"], h_unc)
    assert ranked == ["stage-zero", "stage-dec"]
    assert scores["stage-zero"] == pytest.approx(0.8)
    assert scores["stage-dec"] == pytest.approx(0.6)


def test_non_available_evidence_absent_and_unavailable_bypass_ranking(tmp_path):
    """Both status=='absent' and status=='unavailable' bypass ranking and request retest."""
    base = _captures(tmp_path, "base", 30)
    cand = _captures(tmp_path, "candidate", 20)
    plan = _frozen_plan(tmp_path)
    plan["manifest"].rename(tmp_path / "profile-evidence/diagnostic-bindings.json")
    digest = plan["manifest_sha256"]
    cand_policy = AnalysisPolicy("cand-reg", {"paired_confirmed_regression": 2.0})

    # 1. evidence["status"] == "absent" (empty scopes projection, no counters)
    absent_doc = {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in cand],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(len(base))),
        "scopes": [],
    }
    for policy, expected_method in (
        (None, DEFAULT_PAIRED_METHOD),
        (cand_policy, POLICY_PAIRED_METHOD),
    ):
        res_absent = compare_manifest(
            tmp_path,
            absent_doc,
            bindings_sha256=digest,
            include_analysis=True,
            analysis_policy=policy,
        )
        assert res_absent["evidence"]["status"] == "absent"
        rep = res_absent["analysis_report"]
        assert rep["status"] == "unavailable"
        assert rep["method"] == expected_method
        assert rep["hotspots"] == []
        assert rep["coverage_gaps"] == [res_absent["evidence"]["reason"]]
        assert rep["retest_request"] == {
            "action": "replay_with_matching_retained_profiles",
            "reason": res_absent["evidence"]["reason"],
        }

    # 2. evidence["status"] == "unavailable" (missing repetition)
    unavail_doc = {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in cand[:-1]],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(len(base))),
        "scopes": ["stage"],
    }
    res_unavail = compare_manifest(
        tmp_path,
        unavail_doc,
        bindings_sha256=digest,
        include_analysis=True,
        analysis_policy=cand_policy,
    )
    assert res_unavail["evidence"]["status"] == "unavailable"
    rep_u = res_unavail["analysis_report"]
    assert rep_u["status"] == "unavailable"
    assert rep_u["method"] == POLICY_PAIRED_METHOD
    assert rep_u["hotspots"] == []
    assert rep_u["retest_request"]["action"] == "replay_with_matching_retained_profiles"
    assert rep_u["conditions"]["analysis_policy"] == cand_policy.receipt()
    assert rep_u["conditions"]["filtered_scope_count"] == 0


def test_min_share_emptying_available_report_keeps_available_and_records_filtered_count(tmp_path):
    """Over-filtering via min_share keeps status=='available' and surfaces filtered_scope_count."""
    base_other = [("stage-reg", 20), ("stage-flat", 25)]
    cand_other = [("stage-reg", 35), ("stage-flat", 25)]
    base = _captures(tmp_path, "base", 100, other_scopes=base_other)
    cand = _captures(tmp_path, "candidate", 40, other_scopes=cand_other)
    scopes = ["stage", "stage-reg", "stage-flat"]
    doc = {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in cand],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(len(base))),
        "scopes": scopes,
    }
    plan = _frozen_plan(tmp_path)
    plan["manifest"].rename(tmp_path / "profile-evidence/diagnostic-bindings.json")
    digest = plan["manifest_sha256"]
    (tmp_path / "plan.json").write_text(
        json.dumps({"profiler": {"workload": "load", "scopes": scopes}})
    )

    # Projected shares are 0.40, 0.35, 0.25 -> min_share=0.90 filters all 3 scopes.
    over_filter = AnalysisPolicy("cand-overfilter", {"min_share": 0.90})
    res = compare_manifest(
        tmp_path,
        doc,
        bindings_sha256=digest,
        include_analysis=True,
        analysis_policy=over_filter,
    )
    report = res["analysis_report"]
    assert set(report) == _EXPECTED_REPORT_KEYS
    assert report["status"] == "available"
    assert report["hotspots"] == []
    assert report["coverage_gaps"] == []
    assert report["retest_request"] is None
    assert report["conditions"]["filtered_scope_count"] == 3


def test_increase_with_nonpositive_median_delta_contributes_zero_regression_weight():
    """Pin semantics when paired ratios confirm increase yet candidate_median <= baseline_median."""
    # n=9 pairs: interval_rank(9, 0.95) == 1 (2nd smallest ratio sets lower CI bound).
    # Paired ratios for stage-skew: [0.05, 1.01, 1.01, 1.01, 1.01, 2.0, 2.0, 2.0, 2.0]
    # -> lower bound 1.01 > 1.0 => observed == "increase", yet median(c)=50 < median(b)=100.
    base_skew = [1000, 100, 100, 100, 100, 10, 10, 10, 10]
    cand_skew = [50, 101, 101, 101, 101, 20, 20, 20, 20]
    base_profiles = [{"breakdown": {"stage-skew": b, "stage-ref": 100}} for b in base_skew]
    cand_profiles = [{"breakdown": {"stage-skew": c, "stage-ref": 100}} for c in cand_skew]
    evidence = profile_evidence(base_profiles, cand_profiles)
    assert evidence["status"] == "available"
    skew = evidence["regions"]["stage-skew"]
    assert skew["observed"] == "increase"
    assert skew["baseline_median"] == 100
    assert skew["candidate_median"] == 50

    policy = AnalysisPolicy("cand-reg-heavy", {"paired_confirmed_regression": 10.0})
    ranked, scores = rank_paired_regions(evidence["regions"], policy)
    # stage-skew median delta is negative -> max(0, 50 - 100) == 0 -> contributes 0.0 to score.
    assert scores["stage-skew"] == pytest.approx(50.0 / 150.0)
    assert scores["stage-ref"] == pytest.approx(100.0 / 150.0)
    assert ranked == ["stage-ref", "stage-skew"]
