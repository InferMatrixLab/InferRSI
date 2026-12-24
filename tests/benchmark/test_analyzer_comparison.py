"""Tests for pure Benchmark Analyzer comparison rules, workflow, fixtures and CLI."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from inferrsi.apps.cli import main as cli_main
from inferrsi.apps.workflows.analyzer_comparison import compare_analyzer_policies
from inferrsi.benchmark.analyzer_comparison import (
    DEFAULT_TOP_K,
    RETEST_ACTION_REPLAY,
    SCHEMA_VERSION,
    compare_arms,
    validate_analyzer_suite,
)
from inferrsi.harness.analyzer import AnalysisPolicy, AnalysisSpace
from inferrsi.harness.analyzer import profile_diagnostics as diag

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests/fixtures/analyzer"
DEV_SUITE = FIXTURES_DIR / "development.json"
HELDOUT_SUITE = FIXTURES_DIR / "heldout.json"


# ---------------------------------------------------------------------------
# 1. Pure Benchmark module boundary & schema validation
# ---------------------------------------------------------------------------


def test_benchmark_analyzer_comparison_has_no_harness_apps_or_knowledge_imports():
    source = (REPO_ROOT / "src/inferrsi/benchmark/analyzer_comparison.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    forbidden = ("inferrsi.harness", "inferrsi.apps", "inferrsi.knowledge", "pathlib", "os")

    def _is_forbidden(name: str) -> bool:
        return any(name == prefix or name.startswith(f"{prefix}.") for prefix in forbidden)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not _is_forbidden(alias.name), alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, node
            mod = node.module or ""
            assert not _is_forbidden(mod), mod


def _minimal_case(**overrides) -> dict:
    case = {
        "id": "case-1",
        "split": "development",
        "expected_status": "available",
        "expected_hotspots": ["stage-a"],
        "label_source": "synthetic_injected_cause",
        "label_author": "tester",
        "rationale": "Injected dominant stage.",
        "directory": "cases/case-1",
        "manifest": "profile-evidence/comparison.json",
        "manifest_sha256": "a" * 64,
        "bindings_sha256": "b" * 64,
        "raw_sha256": {"capture-base-0": "c" * 64},
    }
    case.update(overrides)
    return case


def _minimal_suite(*cases, top_k: int = DEFAULT_TOP_K) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "label_scope": "Synthetic test suite",
        "top_k": top_k,
        "cases": list(cases),
    }


@pytest.mark.parametrize(
    "bad_suite,match",
    [
        ("not-a-dict", "JSON object"),
        ({"schema_version": 2, "label_scope": "x", "cases": [_minimal_case()]}, "schema_version"),
        ({"schema_version": 1, "label_scope": "", "cases": [_minimal_case()]}, "label_scope"),
        (_minimal_suite(_minimal_case(), top_k=0), "top_k"),
        (_minimal_suite(_minimal_case(), top_k=True), "top_k"),
        (_minimal_suite(), "nonempty cases"),
        (_minimal_suite(_minimal_case(), _minimal_case()), "Duplicate"),
        (_minimal_suite(_minimal_case(split="test")), "unsupported split"),
        (_minimal_suite(_minimal_case(expected_hotspots=[])), "at least one expected hotspot"),
        (
            _minimal_suite(
                _minimal_case(expected_status="unavailable", expected_hotspots=["stage-a"])
            ),
            "empty expected_hotspots",
        ),
        (
            _minimal_suite(_minimal_case(expected_status="available", bindings_sha256=None)),
            "bindings_sha256",
        ),
        (_minimal_suite(_minimal_case(directory="../escape")), "safe relative paths"),
        (_minimal_suite(_minimal_case(manifest_sha256="not-hex")), "manifest_sha256"),
        (_minimal_suite(_minimal_case(raw_sha256={})), "raw_sha256"),
    ],
)
def test_validate_analyzer_suite_rejects_invalid_inputs(bad_suite, match):
    with pytest.raises(ValueError, match=match):
        validate_analyzer_suite(bad_suite)


def test_validate_analyzer_suite_enforces_allowed_splits_and_rejects_mixed_splits():
    suite = _minimal_suite(_minimal_case(split="heldout"))
    with pytest.raises(ValueError, match="outside allowed_splits"):
        validate_analyzer_suite(suite, allowed_splits=["development"])

    mixed = _minimal_suite(
        _minimal_case(id="dev-1", split="development"),
        _minimal_case(id="hold-1", split="heldout"),
    )
    with pytest.raises(ValueError, match="Cannot mix heldout and non-heldout splits"):
        validate_analyzer_suite(mixed)
    with pytest.raises(ValueError, match="Cannot mix heldout and non-heldout splits"):
        validate_analyzer_suite(mixed, allowed_splits=["development", "heldout"])
    with pytest.raises(ValueError, match="Cannot mix heldout and non-heldout splits"):
        validate_analyzer_suite(mixed, allowed_splits=["development"])
    with pytest.raises(ValueError, match="Cannot mix heldout and non-heldout splits"):
        compare_arms(
            mixed,
            {"dev-1": _obs(hotspots=["stage-a"]), "hold-1": _obs(hotspots=["stage-a"])},
            {"dev-1": _obs(hotspots=["stage-a"]), "hold-1": _obs(hotspots=["stage-a"])},
        )


# ---------------------------------------------------------------------------
# 2. Pure Benchmark scoring, hard safety gates & conclusion semantics
# ---------------------------------------------------------------------------


def _obs(
    *,
    status: str = "available",
    hotspots: list[str] | None = None,
    retest_request: dict | None = None,
    filtered_scope_count: int = 0,
    exact_replay_consistent: bool = True,
) -> dict:
    return {
        "status": status,
        "method": "paired_scope_medians_ranked_by_candidate_duration",
        "hotspots": [] if hotspots is None else hotspots,
        "retest_request": retest_request,
        "filtered_scope_count": filtered_scope_count,
        "exact_replay_consistent": exact_replay_consistent,
        "evidence_references": [],
    }


def test_compare_arms_hard_safety_gates_override_top_k_gains():
    suite = _minimal_suite(
        _minimal_case(id="c-avail", expected_status="available", expected_hotspots=["reg"]),
        _minimal_case(
            id="c-unavail",
            expected_status="unavailable",
            expected_hotspots=[],
            bindings_sha256=None,
        ),
    )
    retest = {"action": RETEST_ACTION_REPLAY, "reason": "missing"}
    base_obs = {
        "c-avail": _obs(status="available", hotspots=["other", "reg"]),
        "c-unavail": _obs(status="unavailable", hotspots=[], retest_request=retest),
    }

    # Candidate improves top_k_hit_rate (0 -> 1) but breaks unavailable preservation -> regressed.
    bad_unavail = {
        "c-avail": _obs(status="available", hotspots=["reg", "other"]),
        "c-unavail": _obs(status="available", hotspots=["imputed"], retest_request=None),
    }
    res_bad_unavail = compare_arms(suite, base_obs, bad_unavail)
    assert res_bad_unavail["summary"]["candidate"]["unavailable_preservation_rate"] == 0.0
    assert res_bad_unavail["summary"]["candidate"]["safety_gates_passed"] is False
    assert res_bad_unavail["conclusion"]["status"] == "regressed"
    assert res_bad_unavail["conclusion"]["is_formal_pass"] is False

    # Candidate improves top_k_hit_rate but fails exact_replay_consistent -> regressed.
    bad_replay = {
        "c-avail": _obs(
            status="available", hotspots=["reg", "other"], exact_replay_consistent=False
        ),
        "c-unavail": _obs(status="unavailable", hotspots=[], retest_request=retest),
    }
    res_bad_replay = compare_arms(suite, base_obs, bad_replay)
    assert res_bad_replay["summary"]["candidate"]["exact_replay_consistent"] is False
    assert res_bad_replay["summary"]["candidate"]["replay_mismatch_cases"] == ["c-avail"]
    assert res_bad_replay["conclusion"]["status"] == "regressed"

    # Candidate turns an available case into unexpected status="unavailable" -> regressed.
    bad_status = {
        "c-avail": _obs(status="unavailable", hotspots=[], retest_request=retest),
        "c-unavail": _obs(status="unavailable", hotspots=[], retest_request=retest),
    }
    res_bad_status = compare_arms(suite, base_obs, bad_status)
    assert res_bad_status["summary"]["candidate"]["unexpected_unavailable_cases"] == ["c-avail"]
    assert res_bad_status["conclusion"]["status"] == "regressed"


def test_compare_arms_reports_tradeoff_when_net_hit_rate_rises_with_case_regression():
    suite = _minimal_suite(
        _minimal_case(id="c1", expected_hotspots=["a"]),
        _minimal_case(id="c2", expected_hotspots=["b"]),
        _minimal_case(id="c3", expected_hotspots=["c"]),
    )
    base_obs = {
        "c1": _obs(hotspots=["a"]),  # hit
        "c2": _obs(hotspots=["x"]),  # miss
        "c3": _obs(hotspots=["x"]),  # miss
    }
    cand_obs = {
        "c1": _obs(hotspots=["x"]),  # regressed
        "c2": _obs(hotspots=["b"]),  # improved
        "c3": _obs(hotspots=["c"]),  # improved
    }
    res = compare_arms(suite, base_obs, cand_obs)
    assert res["delta"]["top_k_hit_rate"] == pytest.approx(1.0 / 3.0)
    assert res["case_changes"] == {
        "improved": ["c2", "c3"],
        "regressed": ["c1"],
        "unchanged": [],
    }
    assert res["conclusion"]["status"] == "tradeoff"


# ---------------------------------------------------------------------------
# 3. End-to-end read-only CPU workflow, frozen fixtures, min_share & CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suite, captures", [(DEV_SUITE, 146), (HELDOUT_SUITE, 48)])
def test_each_manifest_order_replays_once_for_both_policies(suite, captures):
    policy = AnalysisPolicy("boost", {"paired_confirmed_regression": 1.0})
    with (
        patch.object(diag, "_compare_profiles", wraps=diag._compare_profiles) as compare,
        patch.object(diag, "replay_profile", wraps=diag.replay_profile) as replay,
        patch.object(diag, "_analysis_report", wraps=diag._analysis_report) as render,
    ):
        compare_analyzer_policies(suite, candidate=policy)

    cases = json.loads(suite.read_text(encoding="utf-8"))["cases"]
    assert compare.call_count == 2 * len(cases)
    assert replay.call_count == captures
    assert render.call_count == 2 * compare.call_count
    for i, call in enumerate(compare.call_args_list):
        root, base, cand = call.args
        case = cases[i // 2]
        assert root == suite.parent / case["directory"]
        assert call.kwargs["include_analysis"] is True
        doc = json.loads((root / case["manifest"]).read_text(encoding="utf-8"))
        for side, rows in (("baseline", base), ("candidate", cand)):
            ids = [entry["capture_id"] for entry in doc[side]]
            assert [c.capture_id for c in rows] == (ids[::-1] if i % 2 else ids)
        # Valid captures agree on identity, so report equality cannot prove order.
        for rendered in render.call_args_list[2 * i:2 * i + 2]:
            assert rendered.args[1] is base


@pytest.mark.parametrize("case_id", ["dev02-confirmed-regression", "dev06-binding-mismatch"])
def test_paired_reports_match_single_policy_replay(case_id):
    suite = json.loads(DEV_SUITE.read_text(encoding="utf-8"))
    case = next(c for c in suite["cases"] if c["id"] == case_id)
    root = DEV_SUITE.parent / case["directory"]
    doc = json.loads((root / case["manifest"]).read_text(encoding="utf-8"))
    digest = case["bindings_sha256"]
    baseline = AnalysisPolicy()
    candidate = AnalysisPolicy("boost", {"paired_confirmed_regression": 1.0})
    with patch.object(diag, "_analysis_report", wraps=diag._analysis_report) as render:
        first, second = diag.paired_analysis_reports(
            root, doc, bindings_sha256=digest, baseline_policy=baseline, candidate_policy=candidate
        )

    for policy, report in ((baseline, first), (candidate, second)):
        single = diag.compare_manifest(
            root, doc, bindings_sha256=digest, include_analysis=True, analysis_policy=policy
        )["analysis_report"]
        assert json.dumps(report) == json.dumps(single)

    # Render A again on the very same comparison after B changed the ranking.
    a, b = render.call_args_list
    assert a.args[0] is b.args[0]
    again = diag._analysis_report(*a.args, **a.kwargs)
    assert json.dumps(again) == json.dumps(first)
    if case["expected_status"] == "available":
        assert first["hotspots"] != second["hotspots"]
        first["evidence_references"][0].clear()
        assert second["evidence_references"][0]["arm"] == "baseline"


def test_frozen_scope_mismatch_stops_both_policies_before_replay(tmp_path, monkeypatch):
    case = json.loads(DEV_SUITE.read_text(encoding="utf-8"))["cases"][0]
    doc = json.loads((FIXTURES_DIR / case["directory"] / case["manifest"]).read_text("utf-8"))
    plan = {"profiler": {"workload": doc["baseline"][0]["workload"], "scopes": []}}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    def forbid_replay(*args, **kwargs):
        pytest.fail("out-of-plan scopes must be rejected before profile replay")

    monkeypatch.setattr(diag, "_compare_profiles", forbid_replay)
    policies = (AnalysisPolicy(), AnalysisPolicy("candidate"))
    with patch.object(diag, "bounded_json", wraps=diag.bounded_json) as read_plan:
        reports = diag.paired_analysis_reports(
            tmp_path, doc, bindings_sha256=case["bindings_sha256"],
            baseline_policy=policies[0], candidate_policy=policies[1],
        )
    read_plan.assert_called_once()
    for report, policy in zip(reports, policies):
        single = diag.compare_manifest(
            tmp_path, doc, include_analysis=True, analysis_policy=policy
        )["analysis_report"]
        assert json.dumps(report) == json.dumps(single)
        assert report["status"] == "unavailable"
        assert report["coverage_gaps"] == [
            "comparison differs from the frozen workload or projected scopes"
        ]


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_reversed_report_mismatch_is_local_to_one_policy(monkeypatch, arm):
    render = diag._analysis_report

    def change_condition(comparison, baseline, *args, policy):
        report = render(comparison, baseline, *args, policy=policy)
        if baseline[0].repetition != 0 and policy.policy_id == arm and comparison.references:
            # Keep rankings and counts intact. Only full report equality catches this.
            report["conditions"]["window"] = "different"
        return report

    monkeypatch.setattr(diag, "_analysis_report", change_condition)
    report = compare_analyzer_policies(
        DEV_SUITE, baseline=AnalysisPolicy("baseline"), candidate=AnalysisPolicy("candidate")
    )
    for side in ("baseline", "candidate"):
        summary = report["summary"][side]
        assert summary["exact_replay_consistent"] is (side != arm)
        assert ("dev01-dominant-stage" in summary["replay_mismatch_cases"]) is (side == arm)


def test_frozen_development_and_heldout_suites_h0_vs_h1_h2_and_readonly():
    before = {p: p.read_bytes() for p in FIXTURES_DIR.rglob("*") if p.is_file()}

    # H0 vs H0 on development -> no_change, safety gates intact.
    same = compare_analyzer_policies(
        DEV_SUITE, baseline="default", candidate="default", allowed_splits=["development"]
    )
    assert same["kind"] == "analyzer_comparison"
    assert same["primary_metric"] == "top_k_hit_rate"
    assert same["top_k"] == 1
    assert same["conclusion"]["status"] == "no_change"
    assert same["conclusion"]["is_formal_pass"] is False
    assert same["summary"]["baseline"]["available_cases"] == 4
    assert same["summary"]["baseline"]["unavailable_cases"] == 3
    assert same["summary"]["baseline"]["top_k_hits"] == 2  # dev01 + dev04
    assert same["summary"]["baseline"]["top_k_hit_rate"] == pytest.approx(0.5)
    assert same["summary"]["baseline"]["unavailable_preservation_rate"] == 1.0
    assert same["summary"]["baseline"]["exact_replay_consistent"] is True
    assert same["summary"]["baseline"]["empty_available_count"] == 0

    # H1 (regression boost) improves development top_k_hit_rate from 0.50 -> 0.75 (dev02 flips).
    h1 = AnalysisPolicy("cand-reg-boost", {"paired_confirmed_regression": 1.0})
    dev_h1 = compare_analyzer_policies(
        DEV_SUITE, baseline="default", candidate=h1, allowed_splits=["development"]
    )
    assert dev_h1["summary"]["candidate"]["top_k_hits"] == 3
    assert dev_h1["summary"]["candidate"]["top_k_hit_rate"] == pytest.approx(0.75)
    assert dev_h1["delta"]["top_k_hit_rate"] == pytest.approx(0.25)
    assert dev_h1["case_changes"]["improved"] == ["dev02-confirmed-regression"]
    assert dev_h1["case_changes"]["regressed"] == []
    assert dev_h1["summary"]["candidate"]["unavailable_preservation_rate"] == 1.0
    assert dev_h1["summary"]["candidate"]["exact_replay_consistent"] is True
    assert dev_h1["conclusion"]["status"] == "improved"

    # H2 (uncertainty boost) improves dev03-uncertain-stage while preserving safety gates.
    h2 = AnalysisPolicy("cand-unc-boost", {"paired_uncertain_share": 1.0})
    dev_h2 = compare_analyzer_policies(
        DEV_SUITE, baseline="default", candidate=h2, allowed_splits=["development"]
    )
    assert dev_h2["case_changes"]["improved"] == ["dev03-uncertain-stage"]
    assert dev_h2["case_changes"]["regressed"] == []
    assert dev_h2["conclusion"]["status"] == "improved"

    # Held-out split: H1 improves hold02-confirmed-regression (0.50 -> 1.00) & keeps hold03 unavail.
    hold_h1 = compare_analyzer_policies(
        HELDOUT_SUITE, baseline="default", candidate=h1, allowed_splits=["heldout"]
    )
    assert hold_h1["summary"]["baseline"]["top_k_hit_rate"] == pytest.approx(0.5)
    assert hold_h1["summary"]["candidate"]["top_k_hit_rate"] == pytest.approx(1.0)
    assert hold_h1["summary"]["candidate"]["unavailable_preservation_rate"] == 1.0
    assert hold_h1["summary"]["candidate"]["exact_replay_consistent"] is True
    assert hold_h1["conclusion"]["status"] == "improved"

    # Strictly read-only over all fixture files.
    after = {p: p.read_bytes() for p in FIXTURES_DIR.rglob("*") if p.is_file()}
    assert before == after


def test_over_filtering_min_share_keeps_available_and_accounts_empty_misses():
    """Dedicated CPU test for #1191 refinement: min_share emptying all scopes on available cases."""
    over_filter = AnalysisPolicy("cand-min-share-095", {"min_share": 0.95})
    report = compare_analyzer_policies(
        DEV_SUITE, baseline="default", candidate=over_filter, allowed_splits=["development"]
    )
    cand = report["summary"]["candidate"]
    assert cand["available_cases"] == 4
    assert cand["unexpected_unavailable_count"] == 0
    assert cand["empty_available_count"] == 4
    assert sorted(cand["empty_available_cases"]) == [
        "dev01-dominant-stage",
        "dev02-confirmed-regression",
        "dev03-uncertain-stage",
        "dev04-unequal-totals",
    ]
    assert cand["top_k_hits"] == 0
    assert cand["top_k_hit_rate"] == 0.0
    assert cand["unavailable_preservation_rate"] == 1.0
    assert cand["exact_replay_consistent"] is True
    assert report["delta"]["empty_available_count"] == 4
    assert report["conclusion"]["status"] == "regressed"

    for entry in report["cases"]:
        if entry["expected_status"] == "available":
            row = entry["candidate"]
            assert row["status"] == "available"
            assert row["hotspots"] == []
            assert row["retest_action"] is None
            assert row["filtered_scope_count"] >= 3
            assert row["hit_at_k"] is False
            assert row["empty_available"] is True


def test_cli_benchmarks_analyzer_compare_space_check_output_and_tamper_rejection(
    tmp_path, capsys
):
    space = AnalysisSpace(
        bounds={
            "paired_confirmed_regression": (0.0, 2.0, 0.5),
            "min_share": (0.0, 0.25, 0.05),
        }
    )
    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(space.document()), encoding="utf-8")

    h1 = space.apply("cand-in-space", {"paired_confirmed_regression": 1.0})
    cand_path = tmp_path / "cand.json"
    cand_path.write_text(json.dumps(h1.receipt()), encoding="utf-8")
    out_path = tmp_path / "report.json"

    rc = cli_main([
        "benchmarks",
        "analyzer-compare",
        "--suite",
        str(DEV_SUITE),
        "--baseline",
        "default",
        "--candidate-file",
        str(cand_path),
        "--space-file",
        str(space_path),
        "--allowed-split",
        "development",
        "--output",
        str(out_path),
    ])
    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out)
    file_doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_doc == file_doc
    assert stdout_doc["conclusion"]["status"] == "improved"
    assert stdout_doc["metadata"]["analysis_space"]["space_sha256"] == space.digest()

    # Exclusive output refuses overwriting an existing path.
    with pytest.raises(ValueError, match="must not already exist"):
        compare_analyzer_policies(
            DEV_SUITE, baseline="default", candidate=h1, output_path=out_path
        )

    # Candidate outside frozen AnalysisSpace is rejected before scoring.
    oob = AnalysisPolicy("cand-oob", {"paired_confirmed_regression": 3.0})
    oob_path = tmp_path / "oob.json"
    oob_path.write_text(json.dumps(oob.receipt()), encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[0\.0, 2\.0\]"):
        compare_analyzer_policies(
            DEV_SUITE, baseline="default", candidate=oob_path, space_file=space_path
        )

    # Tampered manifest bytes fail SHA-256 verification before scoring.
    tampered_root = tmp_path / "tampered-suite"
    shutil.copytree(FIXTURES_DIR, tampered_root)
    manifest_file = (
        tampered_root / "cases/dev01-dominant-stage/profile-evidence/comparison.json"
    )
    manifest_file.write_text(manifest_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        compare_analyzer_policies(
            tampered_root / "development.json", baseline="default", candidate=h1
        )


def test_workflow_rejects_missing_raw_sha256_manifest_pins_before_replay(
    tmp_path, capsys, monkeypatch
):
    from inferrsi.apps.workflows import analyzer_comparison as wf

    def _forbid_replay(*_args, **_kwargs):
        raise AssertionError("paired_analysis_reports must not run when capture pins are missing")

    monkeypatch.setattr(wf, "paired_analysis_reports", _forbid_replay)

    copied_root = tmp_path / "missing-pin-suite"
    shutil.copytree(FIXTURES_DIR, copied_root)
    dev_suite = json.loads((copied_root / "development.json").read_text(encoding="utf-8"))

    # Regression 1: drop a single capture pin from a later case while case 0 is intact;
    # neither policy may run on case 0 before all cases pass pin verification.
    one_missing = {
        **dev_suite,
        "cases": [
            dev_suite["cases"][0],
            {
                **dev_suite["cases"][1],
                "raw_sha256": {
                    k: v
                    for k, v in dev_suite["cases"][1]["raw_sha256"].items()
                    if k != "capture-candidate-5"
                },
            },
        ],
    }
    one_missing_path = copied_root / "one-missing.json"
    one_missing_path.write_text(json.dumps(one_missing), encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"raw_sha256 is missing manifest capture pins: \['capture-candidate-5'\]",
    ):
        compare_analyzer_policies(one_missing_path, baseline="default", candidate="default")

    # Regression 2: keep only 1 of 12 pins on dev01-dominant-stage.
    eleven_missing = {
        **dev_suite,
        "cases": [
            {
                **dev_suite["cases"][0],
                "raw_sha256": {
                    "capture-base-0": dev_suite["cases"][0]["raw_sha256"]["capture-base-0"]
                },
            }
        ],
    }
    eleven_missing_path = copied_root / "eleven-missing.json"
    eleven_missing_path.write_text(json.dumps(eleven_missing), encoding="utf-8")
    with pytest.raises(ValueError, match="raw_sha256 is missing manifest capture pins"):
        compare_analyzer_policies(eleven_missing_path, baseline="default", candidate="default")

    # CLI path rejects the incomplete-pin suite as well.
    with pytest.raises(SystemExit) as excinfo:
        cli_main([
            "benchmarks",
            "analyzer-compare",
            "--suite",
            str(one_missing_path),
            "--candidate",
            "default",
        ])
    assert excinfo.value.code == 2
    assert "raw_sha256 is missing manifest capture pins" in capsys.readouterr().err


def test_workflow_and_cli_reject_mixed_development_and_heldout_suites(
    tmp_path, capsys, monkeypatch
):
    from inferrsi.apps.workflows import analyzer_comparison as wf

    def _forbid_replay(*_args, **_kwargs):
        raise AssertionError("paired_analysis_reports must not run on mixed-split suites")

    monkeypatch.setattr(wf, "paired_analysis_reports", _forbid_replay)

    dev_doc = json.loads(DEV_SUITE.read_text(encoding="utf-8"))
    hold_doc = json.loads(HELDOUT_SUITE.read_text(encoding="utf-8"))
    dev_case = next(c for c in dev_doc["cases"] if c["id"] == "dev02-confirmed-regression")
    hold_case = next(c for c in hold_doc["cases"] if c["id"] == "hold01-dominant-stage")

    copied_root = tmp_path / "mixed-suite"
    shutil.copytree(FIXTURES_DIR, copied_root)
    mixed_doc = {
        "schema_version": SCHEMA_VERSION,
        "label_scope": "Mixed development and heldout regression test suite",
        "top_k": 1,
        "cases": [dev_case, hold_case],
    }
    mixed_path = copied_root / "mixed.json"
    mixed_path.write_text(json.dumps(mixed_doc), encoding="utf-8")

    # Workflow default (allowed_splits=None) rejects mixed splits before replay.
    with pytest.raises(ValueError, match="Cannot mix heldout and non-heldout splits"):
        compare_analyzer_policies(mixed_path, baseline="default", candidate="default")

    # Default CLI path (no --allowed-split) rejects mixed splits.
    with pytest.raises(SystemExit) as exc_default:
        cli_main([
            "benchmarks",
            "analyzer-compare",
            "--suite",
            str(mixed_path),
            "--candidate",
            "default",
        ])
    assert exc_default.value.code == 2
    assert "Cannot mix heldout and non-heldout splits" in capsys.readouterr().err

    # Explicit --allowed-split specifying both splits still rejects mixed splits.
    with pytest.raises(SystemExit) as exc_both:
        cli_main([
            "benchmarks",
            "analyzer-compare",
            "--suite",
            str(mixed_path),
            "--candidate",
            "default",
            "--allowed-split",
            "development",
            "--allowed-split",
            "heldout",
        ])
    assert exc_both.value.code == 2
    assert "Cannot mix heldout and non-heldout splits" in capsys.readouterr().err

    # Explicit single-split filter also rejects mixed suite.
    with pytest.raises(SystemExit) as exc_single:
        cli_main([
            "benchmarks",
            "analyzer-compare",
            "--suite",
            str(mixed_path),
            "--candidate",
            "default",
            "--allowed-split",
            "development",
        ])
    assert exc_single.value.code == 2
    assert "Cannot mix heldout and non-heldout splits" in capsys.readouterr().err
