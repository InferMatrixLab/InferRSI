"""Tests for paired Indexer ranking-policy comparisons (benchmarks compare --focus indexer)."""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from importlib.resources import files
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows import benchmark_compare as compare
from inferrsi.benchmark import registry
from inferrsi.harness.manager import session_runtime_identity
from inferrsi.knowledge.ranking_policy import DEFAULT_RANKING_POLICY, RankingPolicy
from tests.fixtures.legacy_catalog import legacy_records as legacy_records
from tests.fixtures.legacy_catalog import released_records

pytestmark = pytest.mark.usefixtures("legacy_records")

CANDIDATE = RankingPolicy("p1-app-6", {"applicability": 6.0})


def _setup_synthetic_compare(
    tmp_path,
    monkeypatch,
    capsys,
    *,
    extra_prepare_args=(),
    evolution_report=None,
    baseline_args=("--baseline-ranking-policy", "default"),
    include_knowledge_delivery=True,
    expect_exit=None,
):
    source = tmp_path / "source/inferrsi"
    source.mkdir(parents=True)
    actual = Path(str(files("inferrsi")))
    for name in session_runtime_identity():
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual / name, target)
    corpus = source / "knowledge/data"
    corpus.mkdir(parents=True)
    (corpus / "synthetic.txt").write_text("Test knowledge", encoding="utf-8")
    task = source / "benchmark/tasks/test-work"
    task.mkdir(parents=True)
    manifest: dict = {"devices": 1}
    if include_knowledge_delivery:
        qwen = actual / "benchmark/tasks/qwen21-denoise-npu/task.json"
        requirement = json.loads(qwen.read_text(encoding="utf-8"))["knowledge_delivery"]
        requirement.pop("decision")  # The fixture replays the archived v1 catalog.
        manifest["knowledge_delivery"] = requirement
        card = "skill_library/records/" + requirement["ref"].split(":", 1)[1] + ".json"
        (corpus / card).parent.mkdir(parents=True, exist_ok=True)
        with released_records() as records:
            (corpus / card).write_bytes((records / Path(card).name).read_bytes())
    (task / "task.json").write_text(json.dumps(manifest), encoding="utf-8")
    (task / "TASK.md").write_text("Synthetic task", encoding="utf-8")
    (task / "baseline.py").write_text("FACTOR = 1\n", encoding="utf-8")
    (task / "optimization.py").write_text(
        "import json\n"
        "def validate_arguments(arguments):\n    assert not arguments\n    return {}\n"
        "def arguments(candidate, output, settings):\n"
        "    return [str(candidate), str(output)]\n"
        "def assess(directory, settings, execution):\n"
        "    return json.loads((directory/'measurement/result.json').read_text())\n",
        encoding="utf-8",
    )
    (task / "benchmark.py").write_text(
        "import json,runpy,sys\nfrom pathlib import Path\n"
        "value=runpy.run_path(sys.argv[1])['FACTOR']\n"
        "out=Path(sys.argv[2]);out.mkdir()\n"
        "(out/'result.json').write_text(json.dumps({'status':'completed','verdict':'PASS',"
        "'score':value,'speedup':value}))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(compare, "files", lambda _: source)
    monkeypatch.setattr(compare, "task_resources", lambda _: task)
    monkeypatch.setattr(registry, "task_resources", lambda _: task)

    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "tasks": ["test-work"], "rounds": 1, "max_minutes": 5,
        "evaluation_timeout_seconds": 15, "final_reserve_seconds": 15,
        "job_max_minutes": 10, "task_arguments": {"test-work": ""},
        "model": "synthetic-model", "effort": "high", "environment_id": "test-environment",
        "python": sys.executable,
        "policy": {
            "metrics": ["speedup"],
            "tolerances": {"speedup": 0.0, "wall_seconds": 0.0, "tokens": 0.0},
            "minimum_pairs": 1,
        },
    }), encoding="utf-8")
    cand_file = tmp_path / "candidate.json"
    cand_file.write_text(json.dumps(CANDIDATE.receipt()), encoding="utf-8")
    root = tmp_path / "comparison"
    argv = [
        "benchmarks", "compare",
        "--focus", "indexer",
        "--config", str(config),
        *baseline_args,
        "--candidate-ranking-policy-file", str(cand_file),
        "--output", str(root),
        *extra_prepare_args,
    ]
    if evolution_report is not None:
        argv += ["--evolution-report", str(evolution_report)]
    if expect_exit is not None:
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == expect_exit
        return root, capsys.readouterr().err, capsys
    assert main(argv) == 0
    initial = json.loads(capsys.readouterr().out)
    return root, initial, capsys


def _op(root, capsys, action, trial=None, *extra):
    argv = ["benchmarks", "compare", "--output", str(root), "--action", action]
    if trial:
        argv += ["--trial", trial]
    assert main([*argv, *extra]) == 0
    return json.loads(capsys.readouterr().out)


def _complete_trial(
    root, capsys, trial_id, *, factor, override_ranking_policy=None, deliver_knowledge=True,
    session_id=None,
):
    opened = time.time()
    dispatched = _op(root, capsys, "dispatch", trial_id)
    assert dispatched["may_create"]
    prompt = dispatched["handoff"]["prompt"]
    command = json.loads(re.search(r"Start argv .*?: (\[.*\])\n", prompt).group(1))
    sid = session_id or f"sess-{trial_id}"
    receipt = root / f"{sid}-receipt.json"
    receipt.write_text('{"synthetic_host_creation":true}', encoding="utf-8")
    _op(root, capsys, "bind", trial_id, "--host", "synthetic",
        "--session-id", sid, "--receipt", str(receipt))

    start_args = list(command[4:])
    if override_ranking_policy is not None:
        # Deliberately run the child session with the wrong ranking policy to test rejection.
        for flag in ("--ranking-policy", "--ranking-policy-file"):
            if flag in start_args:
                idx = start_args.index(flag)
                del start_args[idx:idx + 2]
        start_args.extend(("--ranking-policy", override_ranking_policy))
    assert main(start_args) == 0
    start_out = json.loads(capsys.readouterr().out)
    campaign = Path(start_out["session"])

    evidence = campaign.parent / "baseline-profile.txt"
    evidence.write_text("Synthetic bottleneck profile.", encoding="utf-8")
    assert main([
        "session", "diagnose", "--session", str(campaign),
        "--bottleneck", "Main hot loop", "--evidence", str(evidence),
    ]) == 0
    capsys.readouterr()

    if deliver_knowledge:
        planned = json.loads(re.search(r"Knowledge argv .*?: (\[.*\])\n", prompt).group(1))
        ref = re.search(r"material_ref equals ([\w:.-]+) and", prompt).group(1)
        assert main(planned[4:]) == 0
        found = json.loads(capsys.readouterr().out)
        hit, = [item for item in found["items"] if item["material_ref"] == ref]
        assert main(hit["read_args"]) == 0
        capsys.readouterr()

    cand_code = campaign.parent / "candidate.py"
    cand_code.write_text(f"FACTOR = {factor}\n", encoding="utf-8")
    assert main([
        "session", "round", "--session", str(campaign),
        "--candidate", str(cand_code), "--strategy", "optimize",
        "--hypothesis", "Improve factor",
    ]) == 0
    capsys.readouterr()

    assert main(["session", "final", "--session", str(campaign)]) == 0
    capsys.readouterr()

    obs = root / f"{sid}-observation.json"
    obs.write_text(json.dumps({
        "host": "synthetic",
        "session_id": sid,
        "state": "completed",
        "native_receipt": {"synthetic": True},
        "benchmark_observation": {
            "model": "synthetic-model",
            "effort": "high",
            "environment_id": "test-environment",
            "environment_fingerprint": "a" * 64,
            "knowledge_policy_violation": False,
        },
        "usage_scope": "session_total",
        "usage": {"input_tokens": 1000, "output_tokens": 200, "cached_input_tokens": 0},
        "native_session_window": {
            "session_id": sid,
            "started_at": opened,
            "ended_at": time.time() + 1.0,
        },
    }), encoding="utf-8")
    _op(root, capsys, "record", trial_id, "--observation", str(obs))
    return _op(root, capsys, "collect", trial_id), command


def test_indexer_compare_end_to_end_with_evolution_overhead(tmp_path, monkeypatch, capsys):
    evo_report = tmp_path / "evo_report.json"
    evo_report.write_text(json.dumps({
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": 2,
        "h0_receipt": DEFAULT_RANKING_POLICY.receipt(),
        "selected_rule": CANDIDATE.receipt(),
        "budget": {
            "spent_units": 2.0,
            "reserved_units": 0.0,
            "evolver_calls_submitted": 0,
            "usage_tokens_known": False,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
        },
    }), encoding="utf-8")

    root, initial, capsys = _setup_synthetic_compare(
        tmp_path, monkeypatch, capsys, evolution_report=evo_report,
    )
    assert initial["focus"] == "indexer"
    assert [t["condition"] for t in initial["trials"]] == ["candidate", "baseline"]

    cand_trial = initial["trials"][0]
    base_trial = initial["trials"][1]
    # Both workspaces keep knowledge/data; candidate workspace has frozen ranking_policy.json.
    data_rel = "runtime/inferrsi/knowledge/data/synthetic.txt"
    assert (root / cand_trial["workspace"] / data_rel).is_file()
    assert (root / base_trial["workspace"] / data_rel).is_file()
    assert (root / cand_trial["workspace"] / "ranking_policy.json").is_file()
    assert not (root / base_trial["workspace"] / "ranking_policy.json").exists()

    cand_collected, cand_cmd = _complete_trial(root, capsys, cand_trial["id"], factor=3)
    base_collected, base_cmd = _complete_trial(root, capsys, base_trial["id"], factor=1.5)
    assert "--ranking-policy-file" in cand_cmd
    assert "--ranking-policy" in base_cmd
    assert cand_cmd[cand_cmd.index("--knowledge") + 1] == "on"
    assert base_cmd[base_cmd.index("--knowledge") + 1] == "on"
    assert cand_collected["trial"]["eligible"] is True
    assert base_collected["trial"]["eligible"] is True
    assert cand_collected["trial"]["knowledge_delivery"]["capture"] is not None
    assert base_collected["trial"]["knowledge_delivery"]["capture"] is not None

    rep = _op(root, capsys, "report")
    assert rep["assessment"]["conclusion"]["kind"] == "efficiency_improved"
    assert "Candidate ranking policy" in rep["assessment"]["conclusion"]["text"]
    task_metrics = rep["assessment"]["tasks"][0]["metrics"]["speedup"]
    assert task_metrics["candidate_median"] == pytest.approx(3.0)
    assert task_metrics["baseline_median"] == pytest.approx(1.5)
    assert task_metrics["paired_factor"] == pytest.approx(2.0)

    json_report = json.loads(Path(rep["reports"]["json"]).read_text(encoding="utf-8"))
    md_report = Path(rep["reports"]["markdown"]).read_text(encoding="utf-8")
    assert json_report["focus"] == "indexer"
    assert json_report["benchmark_metrics"]["treatment"] == "candidate"
    assert json_report["benchmark_metrics"]["reference"] == "baseline"
    assert json_report["ranking_policies"]["candidate"]["receipt"] == CANDIDATE.receipt()
    assert (
        json_report["ranking_policies"]["baseline"]["receipt"] == DEFAULT_RANKING_POLICY.receipt()
    )
    assert json_report["evolution_overhead"]["evolver_mode"] == "deterministic"
    assert json_report["evolution_overhead"]["budget"]["spent_units"] == 2.0
    assert "Indexer ranking comparison" in md_report
    assert "Evolver search overhead" in md_report
    assert "Token consumption below 1 favors candidate" in md_report


def test_indexer_compare_without_knowledge_delivery_yields_insufficient_evidence(
    tmp_path, monkeypatch, capsys,
):
    """Skipping Find/Read in both arms excludes both trials and reports insufficient_evidence."""
    root, initial, capsys = _setup_synthetic_compare(tmp_path, monkeypatch, capsys)
    cand_trial, base_trial = initial["trials"]

    cand_collected, _ = _complete_trial(
        root, capsys, cand_trial["id"], factor=3, deliver_knowledge=False,
    )
    base_collected, _ = _complete_trial(
        root, capsys, base_trial["id"], factor=1.5, deliver_knowledge=False,
    )
    assert cand_collected["trial"]["knowledge_deliveries"] == []
    assert base_collected["trial"]["knowledge_deliveries"] == []
    assert cand_collected["trial"]["eligible"] is False
    assert base_collected["trial"]["eligible"] is False
    assert any(
        "Required knowledge card body was not delivered" in gap
        for gap in cand_collected["trial"]["gaps"]
    )
    assert any(
        "Required knowledge card body was not delivered" in gap
        for gap in base_collected["trial"]["gaps"]
    )
    rep = _op(root, capsys, "report")
    assert rep["assessment"]["conclusion"]["kind"] == "insufficient_evidence"


def test_indexer_compare_rejects_task_without_knowledge_delivery_manifest(
    tmp_path, monkeypatch, capsys,
):
    """Tasks lacking knowledge_delivery are refused before creating comparison output."""
    root, stderr, _ = _setup_synthetic_compare(
        tmp_path, monkeypatch, capsys, include_knowledge_delivery=False, expect_exit=2,
    )
    assert "knowledge_delivery" in stderr
    assert not root.exists()


def test_indexer_compare_baseline_policy_file_alignment_with_child_session(
    tmp_path, monkeypatch, capsys,
):
    """Registered baseline file promotes cleanly to registry; mutated weights are rejected."""
    reg_file = tmp_path / "default_baseline.json"
    reg_file.write_text(json.dumps(DEFAULT_RANKING_POLICY.receipt()), encoding="utf-8")

    root, initial, capsys = _setup_synthetic_compare(
        tmp_path,
        monkeypatch,
        capsys,
        baseline_args=("--baseline-ranking-policy-file", str(reg_file)),
    )
    plan = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    assert plan["ranking_policies"]["baseline"]["source"] == "registry"
    cand_trial, base_trial = initial["trials"]
    assert not (root / base_trial["workspace"] / "ranking_policy.json").exists()

    cand_collected, _ = _complete_trial(root, capsys, cand_trial["id"], factor=2.5)
    base_collected, base_cmd = _complete_trial(root, capsys, base_trial["id"], factor=1.5)
    assert "--ranking-policy" in base_cmd
    assert "--ranking-policy-file" not in base_cmd
    assert cand_collected["trial"]["eligible"] is True
    assert base_collected["trial"]["eligible"] is True

    # Mutated configuration reusing a registered id is rejected before creating output.
    bad_base = tmp_path / "bad_default_baseline.json"
    mutated = json.loads(json.dumps(DEFAULT_RANKING_POLICY.receipt()))
    mutated["weights"]["title"] = 9.0
    del mutated["config_sha256"]
    bad_base.write_text(json.dumps(mutated), encoding="utf-8")
    bad_root, stderr, _ = _setup_synthetic_compare(
        tmp_path / "bad_run",
        monkeypatch,
        capsys,
        baseline_args=("--baseline-ranking-policy-file", str(bad_base)),
        expect_exit=2,
    )
    assert "cannot reuse registered policy id" in stderr
    assert not bad_root.exists()


def test_indexer_compare_evolution_overhead_missing_tokens_stays_unknown(
    tmp_path, monkeypatch, capsys,
):
    """Missing token count in evolution report stays unknown instead of rendering as 0."""
    evo_report = tmp_path / "evo_missing_tokens.json"
    evo_report.write_text(json.dumps({
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "evolver_mode": "provider",
        "status": "accepted_h1",
        "rounds_attempted": 1,
        "h0_receipt": DEFAULT_RANKING_POLICY.receipt(),
        "selected_rule": CANDIDATE.receipt(),
        "budget": {
            "spent_units": 1.0,
            "reserved_units": 0.0,
            "evolver_calls_submitted": 1,
            "usage_tokens_known": True,
            "total_input_tokens": 120,
        },
    }), encoding="utf-8")

    root, initial, capsys = _setup_synthetic_compare(
        tmp_path, monkeypatch, capsys, evolution_report=evo_report,
    )
    cand_trial, base_trial = initial["trials"]
    _complete_trial(root, capsys, cand_trial["id"], factor=2.0)
    _complete_trial(root, capsys, base_trial["id"], factor=1.0)
    rep = _op(root, capsys, "report")
    md_report = Path(rep["reports"]["markdown"]).read_text(encoding="utf-8")
    assert "| provider | 1 | 1 | 1 | 0 | unknown |" in md_report


def test_indexer_compare_detects_wrong_child_policy_and_tampered_policy_file(
    tmp_path, monkeypatch, capsys,
):
    root, initial, capsys = _setup_synthetic_compare(tmp_path, monkeypatch, capsys)
    cand_trial = initial["trials"][0]
    base_trial = initial["trials"][1]

    # Child session ignores --ranking-policy-file and runs default -> marked ineligible!
    cand_collected, _ = _complete_trial(
        root, capsys, cand_trial["id"], factor=3, override_ranking_policy="default",
    )
    assert cand_collected["trial"]["eligible"] is False
    assert any(
        "Campaign ranking policy differs" in gap for gap in cand_collected["trial"]["gaps"]
    )

    # Complete baseline cleanly, then tamper with candidate's frozen ranking_policy.json.
    base_collected, _ = _complete_trial(root, capsys, base_trial["id"], factor=2)
    assert base_collected["trial"]["eligible"] is True
    policy_path = root / cand_trial["workspace"] / "ranking_policy.json"
    policy_path.write_text('{"tampered": true}\n', encoding="utf-8")
    st = _op(root, capsys, "status")
    assert st["runtime_issues"][cand_trial["id"]] == "changed_ranking_policy"


def test_indexer_compare_cli_rejects_invalid_option_combinations(tmp_path, capsys):
    cand_file = tmp_path / "cand.json"
    cand_file.write_text(json.dumps(CANDIDATE.receipt()), encoding="utf-8")
    reg_file = tmp_path / "reg.json"
    reg_file.write_text(json.dumps(DEFAULT_RANKING_POLICY.receipt()), encoding="utf-8")
    bad_evo = tmp_path / "bad_evo.json"
    bad_evo.write_text('{"kind": "not_evolution"}', encoding="utf-8")
    wrong_cand_evo = tmp_path / "wrong_cand_evo.json"
    wrong_cand_evo.write_text(json.dumps({
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": 1,
        "h0_receipt": DEFAULT_RANKING_POLICY.receipt(),
        "selected_rule": RankingPolicy("other-search-cand", {"applicability": 4.0}).receipt(),
        "budget": {"spent_units": 1.0},
    }), encoding="utf-8")
    wrong_base_evo = tmp_path / "wrong_base_evo.json"
    wrong_base_evo.write_text(json.dumps({
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": 1,
        "h0_receipt": RankingPolicy("other-base", {"title": 3.0}).receipt(),
        "selected_rule": CANDIDATE.receipt(),
        "budget": {"spent_units": 1.0},
    }), encoding="utf-8")
    list_budget_evo = tmp_path / "list_budget_evo.json"
    list_budget_evo.write_text(json.dumps({
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": 1,
        "h0_receipt": DEFAULT_RANKING_POLICY.receipt(),
        "selected_rule": CANDIDATE.receipt(),
        "budget": [1, 2],
    }), encoding="utf-8")
    bad_spent_evo = tmp_path / "bad_spent_evo.json"
    bad_spent_evo.write_text(json.dumps({
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": 1,
        "h0_receipt": DEFAULT_RANKING_POLICY.receipt(),
        "selected_rule": CANDIDATE.receipt(),
        "budget": {"spent_units": "not-a-number"},
    }), encoding="utf-8")
    bad_rounds_evo = tmp_path / "bad_rounds_evo.json"
    bad_rounds_evo.write_text(json.dumps({
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": "two",
        "h0_receipt": DEFAULT_RANKING_POLICY.receipt(),
        "selected_rule": CANDIDATE.receipt(),
        "budget": {"spent_units": 1.0},
    }), encoding="utf-8")

    missing_h0_evo = tmp_path / "missing_h0_evo.json"
    missing_h0_evo.write_text(json.dumps({
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": 1,
        "selected_rule": CANDIDATE.receipt(),
        "budget": {"spent_units": 1.0},
    }), encoding="utf-8")
    bad_ver_evo = tmp_path / "bad_ver_evo.json"
    bad_ver_evo.write_text(json.dumps({
        "schema_version": 99,
        "kind": "indexer_evolution_report",
        "evolver_mode": "deterministic",
        "status": "accepted_h1",
        "rounds_attempted": 1,
        "h0_receipt": DEFAULT_RANKING_POLICY.receipt(),
        "selected_rule": CANDIDATE.receipt(),
        "budget": {"spent_units": 1.0},
    }), encoding="utf-8")

    cases = [
        (["--focus", "indexer", "--output", str(tmp_path / "o1")], "requires --candidate-ranking"),
        (["--focus", "knowledge", "--candidate-ranking-policy-file", str(cand_file),
          "--output", str(tmp_path / "o2")], "require --focus indexer"),
        (["--baseline-ranking-policy", "applicability", "--output", str(tmp_path / "o2b")],
         "require --focus indexer"),
        (["--focus", "indexer", "--baseline-ranking-policy", "default",
          "--baseline-ranking-policy-file", str(reg_file),
          "--candidate-ranking-policy-file", str(cand_file),
          "--output", str(tmp_path / "o2c")],
         "not allowed with argument --baseline-ranking-policy"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(reg_file),
          "--output", str(tmp_path / "o3")], "registered policy id"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(cand_file),
          "--evolution-report", str(bad_evo), "--output", str(tmp_path / "o4")],
         "indexer_evolution_report"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(cand_file),
          "--evolution-report", str(missing_h0_evo), "--output", str(tmp_path / "o4b")],
         "h0_receipt does not match"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(cand_file),
          "--evolution-report", str(bad_ver_evo), "--output", str(tmp_path / "o4c")],
         "schema_version == 1"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(cand_file),
          "--evolution-report", str(wrong_cand_evo), "--output", str(tmp_path / "o5")],
         "selected_rule receipt does not match"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(cand_file),
          "--evolution-report", str(wrong_base_evo), "--output", str(tmp_path / "o6")],
         "h0_receipt does not match"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(cand_file),
          "--evolution-report", str(list_budget_evo), "--output", str(tmp_path / "o7")],
         "budget must be a JSON object"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(cand_file),
          "--evolution-report", str(bad_spent_evo), "--output", str(tmp_path / "o8")],
         "budget.spent_units"),
        (["--focus", "indexer", "--candidate-ranking-policy-file", str(cand_file),
          "--evolution-report", str(bad_rounds_evo), "--output", str(tmp_path / "o9")],
         "rounds_attempted"),
    ]
    for extra, expected in cases:
        out_dir = Path(extra[-1])
        with pytest.raises(SystemExit) as exc:
            main(["benchmarks", "compare", *extra])
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err
        assert not out_dir.exists()


@pytest.mark.parametrize("obstacle", ["changed", "symlink"])
def test_indexer_compare_retry_preserves_and_verifies_ranking_policy_file(
    tmp_path, monkeypatch, capsys, obstacle,
):
    """Retrying a candidate indexer trial copies and hash-verifies its frozen policy file."""
    if obstacle == "symlink":
        probe = tmp_path / "link"
        try:
            probe.symlink_to(Path(__file__).resolve())
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                pytest.skip("This Windows account cannot create symbolic links")
            raise
        probe.unlink()
    root, initial, capsys = _setup_synthetic_compare(tmp_path, monkeypatch, capsys)
    cand_trial = initial["trials"][0]
    _complete_trial(root, capsys, cand_trial["id"], factor=2.0, override_ranking_policy="default")

    # A pre-existing retry destination must contain an intact, regular policy file.
    attempt2_ws = root / (cand_trial["workspace"] + "-attempt-002")
    attempt2_ws.mkdir(parents=True)
    shutil.copytree(
        root / cand_trial["workspace"] / "runtime", attempt2_ws / "runtime",
    )
    policy = attempt2_ws / "ranking_policy.json"
    original = root / cand_trial["workspace"] / "ranking_policy.json"
    if obstacle == "symlink":
        policy.symlink_to(original)
    else:
        policy.write_bytes(original.read_bytes() + b" ")
    with pytest.raises(SystemExit) as exc:
        main(["benchmarks", "compare", "--output", str(root),
              "--action", "retry", "--trial", cand_trial["id"]])
    assert exc.value.code == 2
    assert "already exists with other content" in capsys.readouterr().err
    if obstacle == "symlink":
        return
    shutil.rmtree(attempt2_ws)

    # Clean retry creates attempt-002 workspace with the frozen ranking_policy.json intact.
    retried = _op(root, capsys, "retry", cand_trial["id"])
    assert (attempt2_ws / "ranking_policy.json").is_file()
    assert not (attempt2_ws / "ranking_policy.json").is_symlink()
    assert json.loads((attempt2_ws / "ranking_policy.json").read_text(encoding="utf-8")) == (
        CANDIDATE.receipt()
    )
    assert retried.get("runtime_issues", {}) == {}

    # Complete attempt 2 cleanly with the frozen candidate policy -> eligible.
    cand_collected2, _ = _complete_trial(
        root, capsys, cand_trial["id"], factor=3.0, session_id=f"sess-{cand_trial['id']}-a2",
    )
    assert cand_collected2["trial"]["eligible"] is True
