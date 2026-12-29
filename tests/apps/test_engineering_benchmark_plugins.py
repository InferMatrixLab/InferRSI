"""Task-owned integration checks for both standalone plugin distributions."""

import hashlib
import json
import sys

from tests.apps.test_codex_plugin import distribution as distribution
from tests.apps.test_codex_plugin import invoke
from tests.apps.test_project_optimization import project as project
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args


def test_isolated_benchmark_child_uses_its_bundled_runtime(distribution, tmp_path, monkeypatch):
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    (shadow / "inferrsi.py").write_text("raise RuntimeError('wrong child runtime')\n")
    (tmp_path / "inferrsi.py").write_text("raise RuntimeError('wrong cwd runtime')\n")
    monkeypatch.setenv("PYTHONPATH", str(shadow))
    result = invoke(distribution, tmp_path, "benchmarks", "run", "moe-forward-npu", "--help")
    assert result.returncode == 0, result.stderr
    assert "--pairs" in result.stdout and "--candidate" in result.stdout


def test_isolated_tts_entry_prepares_its_bundled_workload(distribution, tmp_path):
    prepared = tmp_path / "prepared"
    result = invoke(
        distribution, tmp_path, "benchmarks", "run", "qwen3-tts-npu", "prepare",
        "--output-dir", str(prepared), "--concurrency", "1", "--warmups", "1",
        "--quality-scorer-id", "synthetic-software-control",
        "--min-improvement-pct", "0", "--max-error-rate-increase", "0",
        "--max-speaker-drop", "0", "--max-duration-change-pct", "0",
        "--max-ttfa-regression-pct", "0",
    )
    assert result.returncode == 0, result.stderr
    assert len((prepared / "workload.jsonl").read_text(encoding="utf-8").splitlines()) == 12
    # #412 R3: the evaluation lives in benchmark.py; no sibling evaluation.py is frozen.
    assert (prepared / "benchmark.py").is_file() and not (prepared / "evaluation.py").exists()
    assert json.loads((prepared / "policy.json").read_text())["quality_scorer_id"] == (
        "synthetic-software-control"
    )


def test_isolated_qwen4_ttft_entry_prepares_its_bundled_workload(distribution, tmp_path):
    help_result = invoke(
        distribution, tmp_path, "benchmarks", "run", "qwen4-35b-ttft-npu", "--help"
    )
    assert help_result.returncode == 0, help_result.stderr
    assert all(
        w in help_result.stdout
        for w in ("prepare", "serve", "collect", "assess", "verify-baseline", "evaluate")
    )
    iterative = invoke(distribution, tmp_path, "benchmarks", "list", "--iterative")
    assert iterative.returncode == 0, iterative.stderr
    assert "qwen4-35b-ttft-npu" in json.loads(iterative.stdout)
    prepared = tmp_path / "prepared-qwen4"
    result = invoke(
        distribution, tmp_path, "benchmarks", "run", "qwen4-35b-ttft-npu", "prepare",
        "--output-dir", str(prepared), "--profile", "a2",
        "--image-digest", "sha256:" + "a" * 64,
        "--baseline-vllm-ascend-commit", "b" * 40,
        "--concurrency", "1", "--warmups", "1",
        "--min-improvement-pct", "5", "--max-tpot-regression-pct", "5", "--min-needle-recall", "1",
    )
    assert result.returncode == 0, result.stderr
    assert len((prepared / "workload.jsonl").read_text(encoding="utf-8").splitlines()) == 6
    assert (prepared / "benchmark.py").is_file() and (prepared / "baseline.py").is_file()
    policy = json.loads((prepared / "policy.json").read_text(encoding="utf-8"))
    assert policy["profile"] == "a2" and policy["target_prompt_tokens"] == 131072
    assert policy["max_cached_prefix_tokens"] == 0


def test_isolated_qwen4_pd_decode_entry_prepares_its_bundled_workload(distribution, tmp_path):
    help_result = invoke(
        distribution, tmp_path, "benchmarks", "run", "qwen4-35b-pd-decode-npu", "--help"
    )
    assert help_result.returncode == 0, help_result.stderr
    assert all(
        w in help_result.stdout
        for w in ("prepare", "serve", "collect", "assess", "verify-baseline", "evaluate")
    )
    iterative = invoke(distribution, tmp_path, "benchmarks", "list", "--iterative")
    assert iterative.returncode == 0, iterative.stderr
    assert "qwen4-35b-pd-decode-npu" in json.loads(iterative.stdout)
    prepared = tmp_path / "prepared-qwen4-pd"
    result = invoke(
        distribution, tmp_path, "benchmarks", "run", "qwen4-35b-pd-decode-npu", "prepare",
        "--output-dir", str(prepared), "--profile", "a2",
        "--image-digest", "sha256:" + "a" * 64,
        "--baseline-vllm-ascend-commit", "b" * 40,
        "--concurrency", "16", "--concurrency", "32", "--warmup-requests", "4",
        "--min-external-kv-hit-ratio", "0.9",
        "--min-improvement-pct", "5", "--max-tpot-regression-pct", "5",
        "--max-ttft-regression-pct", "10", "--min-needle-recall", "1",
        "--max-repetition-ratio", "0.35",
    )
    assert result.returncode == 0, result.stderr
    assert len((prepared / "workload.jsonl").read_text(encoding="utf-8").splitlines()) == 6
    assert (prepared / "benchmark.py").is_file() and (prepared / "baseline.py").is_file()
    policy = json.loads((prepared / "policy.json").read_text(encoding="utf-8"))
    assert policy["profile"] == "a2" and policy["concurrencies"] == [16, 32]
    assert policy["target_prompt_tokens"] == 4096 and policy["target_output_tokens"] == 1024


def test_current_agent_session_uses_bundled_task_and_enforces_rounds(distribution, tmp_path):
    session = tmp_path / "optimization-session"
    started = invoke(
        distribution, tmp_path, "session", "start", "benchmark", "qwen21-denoise-npu",
        "--session", str(session), "--rounds", "2", "--max-minutes", "5",
        "--evaluation-timeout-seconds", "30", "--condition", "software-control",
        "--evaluation-args", "--pairs 2 --samples 1 --warmups 1",
    )
    assert started.returncode == 0, started.stderr
    assert json.loads(started.stdout)["next_action"] == "record_bottleneck_diagnosis"
    assert (session / "frozen/optimization.py").is_file()
    assert (session / "work/candidate.py").is_file()
    diagnosed = invoke(distribution, tmp_path, *diagnosis_args(session, "session"))
    assert diagnosed.returncode == 0, diagnosed.stderr
    found = invoke(distribution, tmp_path, "find", "cgroupv2", "--session", str(session),
                   "--limit", "1", "--json")
    assert found.returncode == 0, found.stderr
    search = json.loads(found.stdout)
    assert search["reference"]["kind"] == "knowledge_search"
    opened = invoke(distribution, tmp_path, *search["items"][0]["read_args"])
    assert opened.returncode == 0, opened.stderr
    delivery = json.loads(opened.stdout)
    assert delivery["reference"]["kind"] == "delivered_context" and delivery["content"]
    final = invoke(
        distribution, tmp_path, "session", "final", "--session", str(session)
    )
    assert final.returncode == 2 and "planned round" in final.stderr


def test_isolated_plugin_runs_project_round_and_retained_final(distribution, tmp_path, project):
    repo, protocol, instructions, root = project
    started = invoke(
        distribution, tmp_path, *approved_start([
        "session", "start", "project", "--comparison", "abba", "--directory", str(root),
        "--repo", str(repo), "--include", "engine.py", "--include", "config.json",
        "--protocol", str(protocol), "--instructions", str(instructions),
        "--measure-command", '"{python}" "{protocol}/measure.py" "{candidate}" "{result}"',
        "--quality-command", '"{python}" "{protocol}/quality.py" "{candidate}" "{result}"',
        "--metric-key", "metric", "--metric-unit", "synthetic-units", "--direction", "maximize",
        "--quality-benchmark", "fixture-exact-v1", "--quality-key", "correct",
        "--scope", "synthetic-software-control",
        "--min-improvement-pct", "1", "--warmups", "0", "--repetitions", "1",
        "--rounds", "1", "--max-minutes", "5", "--evaluation-timeout-seconds", "30",
        "--python", sys.executable]),
    )
    assert started.returncode == 0, started.stderr
    intake = json.loads(started.stdout)["intake"]
    digest = hashlib.sha256((root / "intake.json").read_bytes()).hexdigest()
    plan = json.loads((root / "plan.json").read_bytes())
    assert intake["sha256"] == digest
    assert plan["intake_receipt"] == f"plan/intake-{digest}.json"
    assert json.loads((root / plan["intake_receipt"]).read_bytes()) == intake
    diagnosed = invoke(distribution, tmp_path, *diagnosis_args(root, "session"))
    assert diagnosed.returncode == 0, diagnosed.stderr
    (repo / "config.json").write_text('{"metric":20}', encoding="utf-8")
    submitted = invoke(distribution, tmp_path, "session", "round", "--directory", str(root),
                       "--candidate", str(repo), "--hypothesis", "Synthetic fixture change")
    assert submitted.returncode == 0, submitted.stderr or submitted.stdout
    assert json.loads(submitted.stdout)["best"]["score"] == 20
    (repo / "engine.py").write_text("raise RuntimeError('unsubmitted')", encoding="utf-8")
    final = invoke(distribution, tmp_path, "session", "final", "--directory", str(root),
                   "--reason", "Synthetic software control finished")
    assert final.returncode == 0, final.stderr
    assert json.loads(final.stdout)["state"] == "completed"
    rendered = invoke(distribution, tmp_path, "dashboard", "--input", str(root),
                      "--output", str(tmp_path / "report.html"))
    assert rendered.returncode == 0, rendered.stderr
    assert "Independent final: PASS" in (tmp_path / "report.html").read_text(encoding="utf-8")
