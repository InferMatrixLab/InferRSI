import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[2]
PUBLISHER = REPOSITORY / ".buildkite" / "publish_upstream_pr.py"
TASK = Path(__file__).parent / "task" / "qwen-image-21-turbo-agent.json"


def test_hunyuan_publication_uses_the_four_card_omni_experiment():
    loader = runpy.run_path(str(PUBLISHER.with_name("upload_pipeline.py")))
    pipeline = yaml.safe_load(PUBLISHER.with_name("test-nightly.yml").read_bytes())
    hardware = PUBLISHER.parent / "common/ci_mirror_hardwares.yml"
    loader["expand"](pipeline["steps"], yaml.safe_load(hardware.read_bytes()))
    steps = {step["key"]: step for step in pipeline["steps"][0]["steps"]}
    key = "hunyuan-image-3-agent-a2"
    experiment = steps[key]
    publish = steps[key + "-publish"]
    assert experiment["agents"]["queue"] == "910B2_4"
    shared = "build-qwen-image-agent-a2"
    build = steps[experiment["depends_on"]]
    assert build["agents"]["queue"] == "cpu"
    assert build["depends_on"] == shared
    assert build["command"] == "bash .buildkite/build_image.sh --hunyuan"
    assert build["env"]["INFERRSI_E2E_IMAGE_SUFFIX"] == "-hunyuan"

    def image(step):
        return next(config["image"] for plugin in step["plugins"]
                    for name, config in plugin.items() if name.startswith("docker#"))

    for other in ("qwen-image-agent-a2", "minicpmo-4-5-agent-a2", "qwen3-omni-agent-a2"):
        assert steps[other]["depends_on"] == shared
        assert image(experiment) == image(steps[other]) + "-hunyuan"
    assert experiment["secrets"] == steps["qwen-image-agent-a2"]["secrets"]
    for step in (steps[experiment["depends_on"]], experiment):
        assert "INFERRSI_E2E_CI_POLICY_JSON" not in step.get("secrets", {})
    assert "if" not in experiment
    assert "skip" not in publish
    assert publish["if"] == steps["qwen-image-agent-a2-publish"]["if"]
    assert publish["agents"]["queue"] == "cpu"
    assert publish["depends_on"] == publish["env"]["EXPERIMENT_STEP"] == key
    path = experiment["env"]["INFERRSI_TEST_AGENT_TASK"]
    assert publish["env"]["INFERRSI_TEST_AGENT_TASK"] == path
    task = json.loads((REPOSITORY / path).read_bytes())
    assert task["device"] == {"model": "Ascend 910B2", "count": 4}
    assert task["final_accuracy"] == "hunyuan-dit-it2i"
    assert task["omni_bench"]["concurrency"] == 1
    assert task["omni_bench"]["upstream_cases"] == ["test_hunyuan_image3_distil_int8_dit_sp4_a3"]


def test_url_uses_experiment_prefix(monkeypatch):
    filename = runpy.run_path(str(PUBLISHER))["_url_filename"]
    monkeypatch.setenv("BUILDKITE_STEP_KEY", "qwen-image-agent-a2-publish")
    prefix = f"{TASK.stem}_20261217_qwen-image-agent-a2_"
    assert filename(TASK, {"metrics_prefix": prefix}) == prefix + "upstream-pr-url.txt"
    for invalid in (None, "../" + prefix, prefix + "../", "other_20261217_step_"):
        with pytest.raises(ValueError, match="metrics_prefix"):
            filename(TASK, {"metrics_prefix": invalid})


def test_qwen3_omni_manual_validation_gate():
    pipeline = runpy.run_path(str(PUBLISHER.with_name("upload_pipeline.py")))["pipeline_for"]
    group = pipeline({"NIGHTLY": "1", "BENCHMARK_TASKS": ""})["steps"][0]
    assert group["if"] == 'build.env("NIGHTLY") == "1"'
    steps = {step["key"]: step for step in group["steps"]}
    gate = 'build.env("QWEN3_OMNI_CI") == "1"'
    experiment = "qwen3-omni-agent-a2"
    assert steps[experiment]["if"] == gate
    shared = steps["minicpmo-4-5-agent-a2-publish"]["if"]
    assert steps[experiment + "-publish"]["if"] == f"{gate} && {shared}"
    assert {key for key, step in steps.items() if gate in step.get("if", "")} == {
        experiment, experiment + "-publish",
    }


@pytest.mark.parametrize(("experiment", "count", "load"), [
    ("minicpmo-4-5-agent-a2", 2, 64),
    ("qwen3-omni-agent-a2", 4, 32),
])
def test_seed_tts_publication_uses_its_own_experiment_and_quality_gates(experiment, count, load):
    pipeline = runpy.run_path(str(PUBLISHER.with_name("upload_pipeline.py")))["pipeline_for"]
    steps = {step["key"]: step for step in pipeline({"BENCHMARK_TASKS": ""})["steps"][0]["steps"]}
    publish = steps[experiment + "-publish"]
    assert steps[experiment]["agents"]["queue"] == f"910B2_{count}"
    assert publish["agents"]["queue"] == "cpu"
    assert publish["depends_on"] == publish["env"]["EXPERIMENT_STEP"] == experiment
    task = steps[experiment]["env"]["INFERRSI_TEST_AGENT_TASK"]
    assert publish["env"]["INFERRSI_TEST_AGENT_TASK"] == task
    config = json.loads((REPOSITORY / task).read_bytes())
    assert config["device"] == {"model": "Ascend 910B2", "count": count}
    assert config["upstream_pr"]["repository"] == "vllm-project/vllm-omni"
    benchmark = config["omni_bench"]
    rows = {name: {"baseline": 1, "candidate": 1, "direction": direction}
            for name, direction in benchmark["metrics"].items()}
    rows["mean_audio_rtf"]["candidate"] = 0.95
    wer = rows["seed_tts_content_error_mean"]
    wer.update(baseline=0, candidate=0)
    assert benchmark["concurrency"] == load
    assert config["session"]["rounds"] == 4
    if experiment == "qwen3-omni-agent-a2":
        assert config["model"]["repo_id"] == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
        assert steps[experiment]["env"]["SEED_TTS_EVAL_DEVICE"] == "npu:3"
        assert steps[experiment]["env"]["SEED_TTS_SIM_DEVICE"] == "npu:3"
    comparison = {f"{case}.c{load}": rows for case in benchmark["upstream_cases"]}
    manifest = {
        "final_attempt_id": "a" * 32,
        "final_retest_initiator": "agent",
        "final_measurements": [{"receipt_sha256": "b" * 64, "comparison": comparison}],
    }
    validation = runpy.run_path(str(PUBLISHER))["_validation_section"]
    body = validation(manifest, benchmark, None)
    assert "Mean audio RTF | 1.000 | 0.950 | -5.00%" in body
    assert "Mean WER | 0.000 | 0.000 | N/A" in body
    for metric, value in (
        ("mean_audio_rtf", 0.951), ("mean_audio_ttfp_ms", 1.01),
        ("request_throughput", 0.99), ("audio_throughput", 0.99),
        ("seed_tts_content_error_mean", 0.01), ("seed_tts_sim_mean", 0.99),
    ):
        original = rows[metric]["candidate"]
        rows[metric]["candidate"] = value
        with pytest.raises(ValueError, match="performance gate"):
            validation(manifest, benchmark, None)
        rows[metric]["candidate"] = original


def test_publish_describes_verified_final_performance():
    validation = runpy.run_path(str(PUBLISHER))["_validation_section"]
    benchmark = json.loads(TASK.read_text(encoding="utf-8"))["omni_bench"]
    comparisons = {
        f"{case}.c{benchmark['concurrency']}": {
            "mean_e2el_ms": {"baseline": 1000, "candidate": 950, "direction": "minimize"},
            "request_throughput": {"baseline": 1.0, "candidate": 1.0, "direction": "maximize"},
        }
        for case in benchmark["upstream_cases"]
    }
    manifest = {
        "final_attempt_id": "a" * 32,
        "final_retest_initiator": "pytest_fallback",
        "final_measurements": [{"receipt_sha256": "b" * 64, "comparison": comparisons}],
    }
    url = "https://buildkite.com/infermatrixlab/inferrsi/builds/28"
    body = validation(manifest, benchmark, url)

    assert "## Validation" in body
    assert "(Pytest fallback)" in body
    assert "Mean E2E latency (ms) | 1000.000 | 950.000 | -5.00%" in body
    assert "Request throughput (req/s) | 1.000 | 1.000 | +0.00%" in body
    assert f"[Buildkite evidence]({url})" in body
    assert all(f"`{case}`" in body for case in comparisons)

    scenario = next(iter(comparisons.values()))
    scenario["mean_e2el_ms"]["candidate"] = 951
    with pytest.raises(ValueError, match="performance gate"):
        validation(manifest, benchmark, url)
    scenario["mean_e2el_ms"]["candidate"] = 950
    scenario["request_throughput"]["candidate"] = 0.99
    with pytest.raises(ValueError, match="performance gate"):
        validation(manifest, benchmark, url)


@pytest.mark.parametrize("retry_after_422", [False, True], ids=["lookup", "create-race"])
@pytest.mark.parametrize(
    ("state", "draft"), [("open", True), ("closed", True), ("open", False)],
    ids=["open-draft", "closed", "ready"],
)
def test_publish_reuses_only_open_draft(tmp_path, monkeypatch, retry_after_422, state, draft):
    publish = runpy.run_path(str(PUBLISHER))["publish"]
    settings = json.loads(TASK.read_text(encoding="utf-8"))["upstream_pr"]
    baseline = "a" * 40
    url = "https://github.com/vllm-project/vllm-omni/pull/1"
    queries = []
    creates = []

    def github_pulls(upstream, *, query=None, payload=None):
        if payload is not None:
            creates.append(payload)
            raise HTTPError(url, 422, "already exists", None, None)
        queries.append(query)
        if retry_after_422 and len(queries) == 1:
            return []
        return [{
            "head": {"label": query["head"]}, "base": {"ref": query["base"]},
            "state": state, "draft": draft, "html_url": url,
        }]

    monkeypatch.setitem(publish.__globals__, "github_pulls", github_pulls)
    monkeypatch.setitem(publish.__globals__, "_ensure_publication_branch", lambda *args: None)
    monkeypatch.setitem(publish.__globals__, "subprocess", SimpleNamespace(
        run=lambda *args, **kwargs: None, check_output=lambda *args, **kwargs: baseline,
    ))
    monkeypatch.setenv("INFERRSI_PR_GIT_NAME", "Fixture")
    monkeypatch.setenv("INFERRSI_PR_GIT_EMAIL", "fixture@example.invalid")
    args = (settings, "fork-owner/vllm-omni", baseline, b"fixture-patch", tmp_path / "out", "")
    if state == "open" and draft:
        assert publish(*args) == url
    else:
        with pytest.raises(RuntimeError, match="No open draft PR was delivered") as error:
            publish(*args)
        assert url in str(error.value)
    assert len(queries) == (2 if retry_after_422 else 1)
    assert len(creates) == int(retry_after_422)
