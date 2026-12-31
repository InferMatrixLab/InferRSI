"""Real campaign subprocesses with synthetic host receipts; no Agent/device launch."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli import main
from inferrsi.apps.workflows import benchmark_compare as compare
from inferrsi.benchmark import registry
from inferrsi.harness import manager
from inferrsi.harness.manager import benchmark_grading, session_runtime_identity
from inferrsi.knowledge.atomic import skill_catalog
from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from tests.fixtures.legacy_catalog import legacy_package as legacy_package
from tests.fixtures.legacy_catalog import legacy_records as legacy_records
from tests.fixtures.search_profiler import fake_msprof as fake_msprof
from tests.fixtures.skill_yaml import _use_c_safe_loader
from tests.fixtures.skill_yaml import retrieval_skill_yaml as retrieval_skill_yaml


@pytest.fixture
def experiment(tmp_path, monkeypatch, capsys, request, legacy_records):
    # Each comparison issues many commands. Reuse the grammar only within this
    # experiment and let each call to main parse a fresh namespace.
    monkeypatch.setattr(cli, "parser", cache(cli.parser))
    source = tmp_path / "source/inferrsi"
    source.mkdir(parents=True)
    from importlib.resources import files

    actual = Path(str(files("inferrsi")))
    for name in benchmark_grading.runtime_identity():
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual / name, target)
    corpus = source / "knowledge/data"
    corpus.mkdir(parents=True)
    (corpus / "synthetic.txt").write_text("Test knowledge", encoding="utf-8")
    task = source / "benchmark/tasks/test-work"
    task.mkdir(parents=True)
    manifest = {"devices": 1}
    card_budget = getattr(request, "param", None)
    if card_budget is not None:
        qwen = actual / "benchmark/tasks/qwen21-denoise-npu/task.json"
        requirement = json.loads(qwen.read_text(encoding="utf-8"))["knowledge_delivery"]
        requirement.pop("decision")  # Replay the v1 request along with the v1 bytes.
        requirement["scenario"] = "diffusion.t2i"
        manifest["knowledge_delivery"] = requirement
        card = "skill_library/records/" + requirement["ref"].split(":", 1)[1] + ".json"
        (corpus / card).parent.mkdir(parents=True)
        (corpus / card).write_bytes((legacy_records / Path(card).name).read_bytes())
        if card_budget == "one-card":
            card_budget = len(KnowledgeReader().read(requirement["ref"]).content["record.json"])
        requirement["context_bytes"] = card_budget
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
        "if 'final' in out.parts and Path('final-score.json').exists():\n"
        "    value=json.loads(Path('final-score.json').read_text())\n"
        "result={'status':'completed','verdict':'PASS','score':value,'speedup':value}\n"
        "if Path('miss-target').exists():\n"
        "    result.update(verdict='FAIL',quality_passed=True,target_met=False)\n"
        "if 'final' in out.parts and Path('fail-final-quality').exists():\n"
        "    result.update(verdict='FAIL',quality_passed=False,target_met=False)\n"
        "(out/'result.json').write_text(json.dumps(result))\n", encoding="utf-8",
    )
    monkeypatch.setattr(compare, "files", lambda _: source)
    monkeypatch.setattr(compare, "task_resources", lambda _: task)
    monkeypatch.setattr(registry, "task_resources", lambda _: task)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"tasks": ["test-work"], "rounds": 1, "max_minutes": 5,
        "evaluation_timeout_seconds": 15, "final_reserve_seconds": 15,
        "job_max_minutes": 10, "task_arguments": {"test-work": ""},
        "model": "synthetic-model", "effort": "high", "environment_id": "test-environment"}),
        encoding="utf-8")
    root = tmp_path / "comparison"
    assert main(["benchmarks", "compare", "--config", str(config), "--output", str(root)]) == 0
    initial = json.loads(capsys.readouterr().out)
    return root, initial, capsys


def operation(experiment, action, trial=None, *arguments):
    root, _, capsys = experiment
    argv = ["benchmarks", "compare", "--output", str(root), "--action", action]
    if trial:
        argv += ["--trial", trial]
    assert main([*argv, *arguments]) == 0
    return json.loads(capsys.readouterr().out)


def _coverage(campaign, trial, session_id):
    control = json.loads((campaign / "state.json").read_bytes())
    return {
        "trial_id": trial, "session_id": session_id, "scope": "trial_agent_session",
        "started_at": control["started_at"], "ended_at": control["settled_at"],
        "includes": dict.fromkeys(("pre_start", "retrieval", "failures_retries", "final"), True),
    }


def finish(experiment, trial, *, factor=2, final=True, model="synthetic-model", usage=True,
           final_score=None, legacy_session_id=None, python=None, environment_digest="a" * 64,
           knowledge=False, token_coverage=False, usage_counts=None, collect=True,
           session_id=None, host_state="completed", window=True, legacy_attempt=1,
           card_timing=None, search_count=1, card_scenario=None, extra_read=None,
           card_ranges=None, round_submit=main):
    root, _, capsys = experiment
    opened = time.time()
    dispatch = operation(experiment, "dispatch", trial)
    assert dispatch["may_create"]
    prompt = dispatch["handoff"]["prompt"]
    command = json.loads(re.search(r"Start argv .*?: (\[.*\])\n", prompt).group(1))
    receipt = root / (trial + "-receipt.json")
    receipt.write_text('{"synthetic_host_creation":true}', encoding="utf-8")
    session_id = session_id or legacy_session_id or trial
    if legacy_session_id:
        suffix = "" if legacy_attempt == 1 else f"-attempt-{legacy_attempt:03d}"
        manager.bind_agent_session(root / "jobs" / (trial + suffix), host="synthetic",
                            session_id=session_id, receipt=receipt)
    else:
        operation(experiment, "bind", trial, "--host", "synthetic", "--session-id", session_id,
                  "--receipt", str(receipt))
    if python:
        command[command.index("--python") + 1] = python
    assert main(command[4:]) == 0
    start = json.loads(capsys.readouterr().out)
    campaign = Path(start["session"])
    assert start["next_action"] == "record_bottleneck_diagnosis"
    evidence = campaign.parent / "baseline-profile.txt"
    evidence.write_text("Synthetic workload: reference operation accounts for 80% of runtime.",
                        encoding="utf-8")
    assert main(["benchmarks", "session", "diagnose", "--session", str(campaign),
                 "--bottleneck", "Dominant reference operation", "--evidence", str(evidence)]) == 0
    diagnosis = json.loads(capsys.readouterr().out)["diagnosis"]

    def deliver_required_cards():
        planned = json.loads(re.search(r"Knowledge argv .*?: (\[.*\])\n", prompt).group(1))
        assert planned[:5] == [*command[:4], "find"]
        ref = re.search(r"material_ref equals ([\w:.-]+) and", prompt).group(1)
        assert Path(planned[planned.index("--session") + 1]) == campaign
        assert "--context-bytes" not in planned
        for index in range(search_count):
            argv = planned.copy()
            if card_scenario:
                argv[argv.index("--scenario") + 1] = card_scenario
            assert main(argv[4:]) == 0
            found = json.loads(capsys.readouterr().out)
            hit, = [item for item in found["items"] if item["material_ref"] == ref]
            assert "content" not in hit
            if card_timing == "find_only":
                continue
            for interval in card_ranges[index] if card_ranges else [None]:
                args = hit["read_args"]
                if interval:
                    args = [*args, "--byte-range", *map(str, interval)]
                assert main(args) == 0
                read = json.loads(capsys.readouterr().out)
                capture = json.loads((campaign / read["reference"]["path"]).read_bytes())
                assert capture["selection"]["method"] == "find-lexical-v1"
                assert capture["diagnosis_binding"]["diagnosis_id"] == diagnosis["id"]
                assert capture["contexts"][0]["resources"][0]["content"] == read["content"]
            if extra_read:
                arguments = hit["read_args"]
                if extra_read == "attachment":
                    skill = next(item for item in found["items"]
                                if item["id"].endswith(".ascend_graph_mode"))
                    arguments = [*skill["read_args"], "--resource",
                                 "references/torchair-graph-path.md"]
                assert main(arguments) == 0
                assert json.loads(capsys.readouterr().out)["content"]

    if card_timing in ("before_round", "find_only"):
        deliver_required_cards()
    elif knowledge:
        assert main(["find", "cache per-step masks ran out of device memory",
                     "--session", str(campaign), "--limit", "1"]) == 0
        hit, = json.loads(capsys.readouterr().out)["items"]
        assert main(hit["read_args"]) == 0
        path = json.loads(capsys.readouterr().out)["reference"]["path"]
        capture = json.loads((campaign / path).read_bytes())
        assert capture["contexts"]
        binding = capture["diagnosis_binding"]
        assert binding["diagnosis_id"] == diagnosis["id"]
        assert binding["started_at"] >= diagnosis["recorded_at"]
    candidate = Path(start["working_candidate"])
    (campaign / candidate).write_text(f"FACTOR = {factor}\n", encoding="utf-8")
    assert round_submit([
        "benchmarks", "session", "round", "--session", str(campaign),
        "--candidate", str(campaign / candidate), "--hypothesis", "Synthetic hypothesis",
        "--strategy", "Synthetic strategy",
    ]) == 0
    capsys.readouterr()
    if card_timing == "after_round":
        deliver_required_cards()
    if final:
        if final_score is not None:
            (campaign / "final-score.json").write_text(json.dumps(final_score))
        assert main(["benchmarks", "session", "final", "--session", str(campaign)]) == 0
        capsys.readouterr()
    observation = {"host": "synthetic", "host_id": None, "session_id": session_id,
        "state": host_state, "native_receipt": {"synthetic_host_terminal": True},
        "benchmark_observation": {"model": model, "effort": "high",
            "environment_id": "test-environment", "environment_fingerprint": environment_digest,
            "knowledge_policy_violation": False}}
    if trial.endswith("-inferrsi"):
        assert command[command.index("--knowledge") + 1] == "on"
        assert "read_args" in prompt
        observation["benchmark_observation"]["optimizer"] = "inferrsi"
    if usage:
        observation.update(usage_scope="session_total", usage=usage_counts or {
            "input_tokens": 100, "output_tokens": 20})
    if token_coverage:
        coverage = _coverage(campaign, trial, session_id)
        if callable(token_coverage):
            token_coverage(coverage)
        observation["benchmark_token_coverage"] = coverage
    if window:
        observation["native_session_window"] = {
            "session_id": session_id, "started_at": opened, "ended_at": time.time(),
            **(window if isinstance(window, dict) else {})}
    receipt.write_text(json.dumps(observation), encoding="utf-8")
    operation(experiment, "record", trial, "--observation", str(receipt))
    if not collect:
        return campaign, None
    trial_result = operation(experiment, "collect", trial)["trial"]
    assert trial_result["trace"][0]["diagnosis_id"] == diagnosis["id"]
    return campaign, trial_result


@pytest.fixture
def interrupt_round(monkeypatch, capsys):
    from inferrsi.harness import executor

    def interrupted(*args):
        raise KeyboardInterrupt("before dispatch")

    def round_submit(args):
        with monkeypatch.context() as patch:
            patch.setattr(executor, "execute_ordinary", interrupted)
            with pytest.raises(KeyboardInterrupt, match="before dispatch"):
                main(args)
        recover = ["benchmarks", "session", "recover", *args[3:5]]
        assert main(recover) == 2
        capsys.readouterr()
        return main([*recover, "--confirm-domain-empty"])

    return round_submit


def test_compare_keeps_interrupted_round_in_the_trace(experiment, interrupt_round):
    trial = experiment[1]["trials"][0]["id"]
    _, retained = finish(experiment, trial, round_submit=interrupt_round)
    row, = retained["trace"]
    assert row["assessment_status"] == "interrupted"
    assert row["quality"] == "INCONCLUSIVE"
    assert row["speedup"] is None and row["adopted"] is False
    review = _case_review(operation(experiment, "report", None, "--case-trace"))
    step = review["cases"][0]["attempts"][0]
    assert step["status"] == "interrupted" and step["verdict"] == "INCONCLUSIVE"
    assert step["decision"] is None and not step["metrics"]


def test_metrics_summary_is_first_and_complete_token_ratio_has_explicit_direction(experiment):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    campaign, retained = finish(experiment, on, factor=2, token_coverage=True,
                                usage_counts={"input_tokens": 80, "output_tokens": 20,
                                              "cached_input_tokens": 60})
    assert retained["eligible"] and retained["knowledge_deliveries"] == []
    assert "knowledge_delivery" not in retained
    finish(experiment, off, factor=1.5, token_coverage=True,
           usage_counts={"input_tokens": 180, "output_tokens": 20})
    basic = retained["benchmark_metrics"]
    assert basic["final_speedup"] == 2
    assert basic["step_acceptance_rate"] == 1
    assert basic["accepted_steps"] == basic["assessed_steps"] == 1
    assert basic["token_usage"]["total_tokens"] == 100
    assert "token_usage" not in basic["missing_reasons"]
    report = operation(experiment, "report")
    metrics = report["benchmark_metrics"]["tasks"][0]["metrics"]
    assert metrics["performance_benefit_ratio"]["value"] == pytest.approx(2 / 1.5)
    assert metrics["token_consumption_ratio"]["value"] == 0.5
    old_factor = report["assessment"]["tasks"][0]["metrics"]["tokens"]["paired_factor"]
    assert old_factor == pytest.approx(2)
    from inferrsi.apps.views.comparison_report import _LABELS

    expected_label = _LABELS[report["assessment"]["conclusion"]["kind"]]
    for name in ("markdown", "html"):
        text = Path(report["reports"][name]).read_text(encoding="utf-8")
        assert text.index("Benchmark metrics") < text.index("Task comparisons")
        assert "Token consumption" in text and "on/off" in text
        conclusion = (f"**{expected_label}**" if name == "markdown"
                      else f"<p class=conclusion>{expected_label}</p>")
        assert conclusion in text
    from inferrsi.apps.delivery import project

    _, single, _ = project(campaign, export_id="metrics-single")
    assert single["benchmark_metrics"]["final_speedup"] == 2
    assert single["benchmark_metrics"]["token_usage"]["total_tokens"] is None
    assert (root / "experiment.json").exists()


@pytest.mark.parametrize("without_extension", [False, True])
def test_retrieval_skill_yaml_scope(monkeypatch, without_extension):
    yaml = skill_catalog._yaml()
    safe_load = yaml.safe_load
    source = b'---\nname: sample\nmetadata:\n  inferrsi: |\n    {"tags": ["x"]}\n---\n'
    expected = skill_catalog._frontmatter_parts(BytesIO(source))
    if without_extension:
        monkeypatch.delattr(yaml, "CSafeLoader", raising=False)
    with monkeypatch.context() as scoped:
        enabled = _use_c_safe_loader(scoped)
        assert enabled == hasattr(yaml, "CSafeLoader")
        assert (skill_catalog._yaml() is yaml) == (not enabled)
        assert yaml.safe_load is safe_load
        assert skill_catalog._frontmatter_parts(BytesIO(source)) == expected
        for bad in (b"name: [", b"name: !!python/tuple [1]"):
            with pytest.raises(ValueError, match="Invalid skill YAML"):
                skill_catalog._frontmatter_parts(BytesIO(b"---\n" + bad + b"\n---\n"))
    assert skill_catalog._yaml() is yaml


@pytest.mark.usefixtures("retrieval_skill_yaml")
@pytest.mark.parametrize(
    "experiment,card_timing,extra_read,scenario,expected_gap",
    [
        pytest.param(65536, "before_round", None, None, None, id="body"),
        pytest.param("one-card", "before_round", None, "diffusion.t2i", None, id="alias-exact-fit"),
        pytest.param(1024, "before_round", None, None, "context budget exceeded", id="over-budget"),
        pytest.param(0, "before_round", None, None, "context budget exceeded", id="zero-budget"),
        pytest.param(65536, None, None, None, "before the first round", id="missing"),
        pytest.param(65536, "find_only", None, None, "before the first round",
                     id="hit-without-read"),
        pytest.param(65536, "after_round", None, None, "before the first round", id="late"),
        pytest.param("one-card", "before_round", "repeat", None, "context budget exceeded",
                     id="repeat-after-body"),
        pytest.param("one-card", "before_round", "attachment", None, "context budget exceeded",
                     id="attachment-after-body"),
    ],
    indirect=["experiment"],
)
def test_required_card_delivery_controls_pair_eligibility(
    experiment, card_timing, extra_read, scenario, expected_gap
):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    plan = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    requirement = plan["task_settings"]["test-work"]["knowledge_delivery"]
    assert requirement["scenario"] == "diffusion.image_generation"
    campaign, result = finish(
        experiment, on, card_timing=card_timing,
        card_scenario=scenario, extra_read=extra_read,
    )
    _, off_result = finish(experiment, off)
    assert off_result["eligible"] and "knowledge_delivery" not in off_result
    delivery = result["knowledge_delivery"]
    assert delivery["ref"] == requirement["ref"]
    assert delivery["revision"] == requirement["revision"]
    assert result["status"] == "completed"
    assert result["final"]["assessment"]["verdict"] == "PASS"
    eligible = expected_gap is None
    searches = [r for r in result["knowledge_deliveries"] if r["kind"] == "knowledge_search"]
    reads = [r for r in result["knowledge_deliveries"] if r["kind"] == "delivered_context"]
    assert len(searches) == int(card_timing is not None)
    assert len(reads) == int(card_timing in ("before_round", "after_round")) + int(bool(extra_read))
    assert requirement["budget_source"] == delivery["budget_source"] == "experiment_plan"
    expected_sizes = dict.fromkeys([search["path"] for search in searches], 0)
    for reference in reads:
        assert (reference in result["trace"][0]["available_contexts"]) == (
            card_timing == "before_round")
        capture = json.loads((campaign / reference["path"]).read_text(encoding="utf-8"))
        assert capture["request"]["relevance"] == requirement["query"]
        assert capture["request"]["scenario"] == (scenario or requirement["scenario"])
        assert capture["context_budget"] is None and not capture["context_omissions"]
        card, = capture["contexts"]
        body, = card["resources"]
        actual = len(body["content"].encode("utf-8"))
        expected_sizes[reference["search_ref"]] += actual
        assert actual == capture["context_bytes_used"]
        assert body["content"] in capture["assembled_text"]
        if card["ref"] == delivery["ref"]:
            assert body["path"] == "record.json"
            assert card["revision"] == requirement["revision"]
            assert body["sha256"] == requirement["body_sha256"]
            assert json.loads(body["content"])["verification"]["locally_verified"] is False
        else:
            assert extra_read == "attachment" and body["role"] == "reference"
    groups = delivery["requests"]
    if card_timing in ("before_round", "find_only"):
        assert {g["search_ref"]: g["delivered_bytes"] for g in groups} == expected_sizes
        assert all("requested_bytes" not in group for group in groups)
        assert all(bool(g["body_capture"]) == (card_timing == "before_round") for g in groups)
    else:
        assert groups == []
    if eligible:
        assert delivery["capture"] == reads[0]
    assert result["eligible"] == result["metrics_comparable"] == eligible
    if not eligible:
        assert delivery["capture"] is None
        gap, = result["gaps"]
        assert expected_gap in gap
    report = operation(experiment, "report")
    assert report["assessment"]["counts"]["eligible_pairs"] == int(eligible)
    performance = report["benchmark_metrics"]["tasks"][0]["metrics"]["performance_benefit_ratio"]
    assert performance["eligible_pairs"] == int(eligible)
    assert _document(report)["trials"][0]["knowledge_delivery"] == delivery
    if groups:
        for fmt in ("markdown", "html"):
            text = Path(report["reports"][fmt]).read_text(encoding="utf-8")
            assert "Delivered UTF-8 bytes" in text and "Requested bytes" not in text


def test_single_capture_verifies_the_original_body_or_budget_omission(tmp_path, legacy_records):
    from inferrsi.apps.delivery.snapshot import Snapshot
    from inferrsi.apps.workflows.campaign import capture_context, create_campaign

    create_campaign(tmp_path, "single-delivery")
    task = "qwen21-denoise-npu"
    manifest = json.loads((compare.task_resources(task) / "task.json").read_bytes())
    manifest["knowledge_delivery"].pop("decision")
    frozen = compare._freeze_knowledge_delivery(manifest, task)
    reader = KnowledgeReader()
    for budget in (frozen["context_bytes"], 1024):
        path, digest = capture_context(
            tmp_path, context_id=f"capture-{budget}", reader=reader, ids=[frozen["ref"]],
            revisions={frozen["ref"]: frozen["revision"]}, relevance=frozen["query"],
            scenario="diffusion.t2i", context_bytes=budget,
        )
        reference = {"kind": "delivered_context", "path": path.relative_to(tmp_path).as_posix(),
                     "sha256": digest, "round": 1}
        requirement = {**frozen, "context_bytes": budget}
        del requirement["budget_source"]  # The single-capture protocol predates plan-only budgets.
        snapshot = Snapshot(tmp_path, "test")
        report, gap = compare._card_delivery(snapshot, "single-delivery", [reference], requirement)
        request, = report["requests"]
        if budget == 1024:
            assert gap and "recorded context budget omission" in gap
            assert request["omitted_for_budget"] and not request["delivered_bytes"]
            assert request["body_capture"] is None and report["capture"] is None
        else:
            assert not gap and report["capture"] == request["body_capture"] == reference
            body = reader.read(frozen["ref"]).content["record.json"]
            assert request["delivered_bytes"] == len(body)
            for field in ("revision", "body_sha256", "query", "scenario"):
                failed, gap = compare._card_delivery(snapshot, "single-delivery", [reference],
                                                     {**requirement, field: "different"})
                assert gap and failed["capture"] is None


@pytest.mark.parametrize(("limit", "declared", "expected_gap"), [
    (65536, [65536], None), (65536, [None], "differs"),
    (1024, [65536], "differs"), (1024, [1024, 65536], "exceeded"),
    (65536, [65536, 131072], "differs"),
])
def test_historical_find_keeps_retry_limits(
    tmp_path, limit, declared, expected_gap, legacy_records,
):
    from inferrsi.apps.delivery.snapshot import Snapshot
    from inferrsi.harness.records.knowledge_capture import prepare_capture, store_capture
    from inferrsi.knowledge.context_projection import assemble_context_text

    manifest = json.loads((compare.task_resources("qwen21-denoise-npu") / "task.json").read_bytes())
    manifest["knowledge_delivery"].pop("decision")
    frozen = compare._freeze_knowledge_delivery(manifest, "qwen21-denoise-npu")
    del frozen["budget_source"]
    frozen["context_bytes"] = limit
    item = {"ref": frozen["ref"], "revision": frozen["revision"]}
    body = KnowledgeReader().read(item["ref"]).content["record.json"]
    context = {**item, "omissions": [], "resources": [{"path": "record.json", "role": "record",
               "sha256": frozen["body_sha256"], "content": body.decode("utf-8")}]}

    def retain(name, action, request, contexts):
        document = prepare_capture(
            context_id=name, campaign_id="legacy", selection={}, request=request,
            items=[item], omissions=[], context_omissions=[], context_budget=None,
            context_bytes_used=len(body) if contexts else 0, contexts=contexts,
            assembled_text=assemble_context_text(contexts), retrieval={"entrypoint": action},
        )
        path, digest = store_capture(tmp_path, document)
        return {"kind": "knowledge_search" if action == "find" else "delivered_context",
                "path": path.relative_to(tmp_path).as_posix(), "sha256": digest}

    references = []
    for index, budget in enumerate(declared):
        request = {"query": frozen["query"], "relevance": frozen["query"],
                   "scenario": "diffusion.t2i", "context_bytes": budget}
        found = retain(f"find-{index}", "find", request, [])
        read_request = {**request, "search_ref": found["path"]}
        opened = retain(f"read-{index}", "read", read_request, [context])
        references.extend((found, {**opened, "search_ref": found["path"]}))
    result, gap = compare._card_delivery(Snapshot(tmp_path, "test"), "legacy", references, frozen)
    assert [g["requested_bytes"] for g in result["requests"]] == declared
    assert all(g["delivered_bytes"] == len(body) and g["body_capture"] for g in result["requests"])
    assert bool(result["capture"]) == (expected_gap is None)
    if expected_gap is None:
        assert gap is None
    else:
        assert expected_gap in gap


@pytest.mark.parametrize("experiment", [1024], indirect=True)
def test_handoff_uses_the_frozen_runtime_knowledge_syntax(experiment):
    root, initial, _ = experiment
    trial = initial["trials"][0]
    plan = json.loads((root / "experiment.json").read_bytes())
    frozen = compare._knowledge_requirement(plan, trial)
    workspace = root / trial["workspace"]

    def knowledge_argv():
        prompt = compare._prompt(root, plan, trial, workspace)
        return json.loads(re.search(r"Knowledge argv .*?: (\[.*\])\n", prompt).group(1))[4:]

    current = knowledge_argv()
    assert current[:2] == ["find", frozen["query"]] and "--context-bytes" not in current
    del frozen["budget_source"]
    assert knowledge_argv() == [*current, "--context-bytes", "1024"]
    del plan["knowledge_command"]
    legacy = knowledge_argv()
    assert legacy[:3] == ["benchmarks", "session", "knowledge"]
    assert legacy[legacy.index("--query") + 1] == frozen["query"]
    assert legacy[-2:] == ["--context-bytes", "1024"]


@pytest.mark.parametrize("bad", [-1, True, 2.5, None, "1024"])
def test_declared_card_budget_must_be_a_nonnegative_byte_count(bad):
    manifest = {"knowledge_delivery": {"query": "card", "scenario": "diffusion.t2i",
                "ref": "package:card", "context_bytes": bad}}
    with pytest.raises(ValueError, match="context_bytes must be a nonnegative integer"):
        compare._freeze_knowledge_delivery(manifest, "test-work")


@pytest.mark.parametrize("experiment", [65536], indirect=True)
def test_retry_cannot_replace_an_unverified_first_round_input(experiment):
    from inferrsi.apps.delivery.snapshot import Snapshot

    root, initial, _ = experiment
    trial = initial["trials"][0]
    campaign, _ = finish(experiment, trial["id"], collect=False, card_timing="before_round",
                         search_count=2)
    state = json.loads((campaign / "state.json").read_bytes())
    campaign_id = json.loads((campaign / "campaign.json").read_bytes())["campaign_id"]
    plan = json.loads((root / "experiment.json").read_bytes())
    requirement = compare._knowledge_requirement(plan, trial)
    find, read, retry_find, retry_read = state["rounds"][0]["contexts"]
    wrong_scenario, gap = compare._card_delivery(
        Snapshot(campaign, "test"), campaign_id, [find, read],
        {**requirement, "scenario": "diffusion.t2v"},
    )
    assert gap and wrong_scenario["requests"] == [] and wrong_scenario["capture"] is None
    for inputs in ([read, retry_find, retry_read],
                   [find, {**read, "sha256": "0" * 64}, retry_find, retry_read]):
        report, gap = compare._card_delivery(Snapshot(campaign, "test"), campaign_id,
                                             inputs, requirement)
        assert gap and "could not be verified" in gap
        assert report["capture"] is None and report["requests"][-1]["body_capture"] == retry_read
        if inputs[0] == find:
            assert report["requests"][0]["delivered_bytes"] is None


@pytest.mark.parametrize("experiment,case,eligible", [
    ("one-card", "three-pages", True), ("one-card", "missing-middle", False),
    ("one-card", "different-searches", False), (65536, "overlap-and-repeat", True),
    ("one-card", "overlap-and-repeat", False),
], indirect=["experiment"])
def test_frozen_card_reconstructed_from_actual_scoped_reads(experiment, case, eligible):
    root, initial, _ = experiment
    trial = initial["trials"][0]
    plan = json.loads((root / "experiment.json").read_bytes())
    requirement = compare._knowledge_requirement(plan, trial)
    card = KnowledgeReader().read(requirement["ref"]).content["record.json"]

    def boundary(at):
        while card[at] & 0xc0 == 0x80:
            at -= 1
        return at

    a, b = boundary(len(card) // 3), boundary(2 * len(card) // 3)
    first, middle, last = (0, a), (a, b - a), (b, len(card) - b)
    if case == "overlap-and-repeat":
        earlier = boundary(a - 1)
        ranges = [[(earlier, b - earlier), last, first, last]]
    elif case == "missing-middle":
        ranges = [[first, last]]
    elif case == "different-searches":
        ranges = [[first, last], [middle]]
    else:
        ranges = [[middle, last, first]]
    _, result = finish(experiment, trial["id"], card_timing="before_round",
                       search_count=len(ranges), card_ranges=ranges)
    assert result["eligible"] == result["metrics_comparable"] == eligible
    report = result["knowledge_delivery"]
    assert report["capture"] is None
    for group, requested in zip(report["requests"], ranges, strict=True):
        assert group["body_capture"] is None
        assert group["delivered_bytes"] == sum(length for _, length in requested)
        if case in ("missing-middle", "different-searches"):
            assert not group["body_captures"]
        else:
            assert len(group["body_captures"]) == 3
    if eligible:
        assert report["captures"] == report["requests"][0]["body_captures"]
    else:
        assert "captures" not in report
        assert any(("context budget exceeded" if case == "overlap-and-repeat"
                    else "not delivered") in gap for gap in result["gaps"])


def test_conflicting_or_wrong_page_bytes_cannot_prove_the_frozen_hash():
    left = ({"start": 0, "end": 2, "total_bytes": 3}, b"ab", {"path": "first"})
    right = ({"start": 1, "end": 3, "total_bytes": 3}, b"bc", {"path": "second"})
    digest = hashlib.sha256(b"abc").hexdigest()
    assert compare._complete_card_pages([right, left], digest) == [left[2], right[2]]
    assert not compare._complete_card_pages([left, (right[0], b"xc", right[2])], digest)
    assert not compare._complete_card_pages([left, right], hashlib.sha256(b"abd").hexdigest())


def _token_comparison(experiment, *, select_tokens=True):
    root, _, capsys = experiment
    config = root.parent / "config.json"
    settings = json.loads(config.read_bytes())
    settings["policy"] = {"metrics": ["speedup", "tokens"] if select_tokens else ["speedup"]}
    config.write_text(json.dumps(settings), encoding="utf-8")
    output = root.parent / "token-comparison"
    assert main(["benchmarks", "compare", "--config", str(config), "--output", str(output)]) == 0
    return output, json.loads(capsys.readouterr().out), capsys


@pytest.mark.parametrize(("declared", "counts", "ratio", "benefit", "verdict"), [
    (True, (10, 100), 0.1, 10, "efficiency_improved"),
    (False, (10, 100), None, None, "insufficient_evidence"),
    (True, (0, 0), None, 1, "no_gain"),
    (False, (0, 0), None, None, "insufficient_evidence"),
])
def test_token_verdict_and_observations_share_one_scope(
        experiment, declared, counts, ratio, benefit, verdict):
    pair = _token_comparison(experiment)
    root, initial, _ = pair
    plan = json.loads((root / "experiment.json").read_bytes())
    assert plan["token_coverage_rule"] == "terminal-session-v1"
    assert plan["metrics_policy"] == compare.POLICY
    assert json.loads((root / "state.json").read_bytes())["plan_digest"] == compare.digest(plan)
    coverage = "complete" if declared else "partial"
    collected = []
    for trial, count in zip(initial["trials"], counts):
        _, retained = finish(pair, trial["id"], factor=2, token_coverage=declared,
                             usage_counts={"input_tokens": count, "output_tokens": 0,
                                           "cached_input_tokens": count})
        collected.append(retained)

    report = operation(pair, "report")
    saved = _document(report)
    for field in ("assessment", "benchmark_metrics", "final_performance"):
        assert saved[field] == report[field]
    assert saved["assessment"]["conclusion"]["kind"] == verdict
    assert saved["assessment"]["pairs"][0]["metrics"]["tokens"]["factor"] == benefit
    metrics = saved["benchmark_metrics"]["tasks"][0]["metrics"]
    assert metrics["token_consumption_ratio"]["value"] == ratio
    assert metrics["performance_benefit_ratio"]["value"] == 1
    assert saved["final_performance"]["tasks"][0]["value"] == 1
    markdown = Path(report["reports"]["markdown"]).read_text(encoding="utf-8")
    html = Path(report["reports"]["html"]).read_text(encoding="utf-8")
    for retained, trial, count in zip(collected, saved["trials"], counts):
        expected = count if declared else None
        assert trial["eligible"] and trial["metrics_comparable"]
        assert trial["metrics"]["tokens"] == retained["metrics"]["tokens"] == expected
        native = trial["usage"]["host_session_tokens"]
        usage = trial["benchmark_metrics"]["token_usage"]
        assert native == retained["usage"]["host_session_tokens"]
        assert usage == retained["benchmark_metrics"]["token_usage"]
        assert native["source"] == usage["source"] and len(usage["source"]) == 64
        assert native["coverage"] == usage["coverage"] == coverage
        assert native["observed_tokens"] == usage["observed_tokens"] == count
        assert usage["total_tokens"] == expected
        assert ("token_usage" in trial["benchmark_metrics"]["missing_reasons"]) == (not declared)
        attempt, = trial["attempts"]
        for row in (attempt, trial["attempt_accounting"]):
            assert row["tokens"] == expected
            assert row["observed_tokens"] == count
            assert row["token_coverage"] == coverage
        total = str(count) if declared else "unknown"
        assert f"| Agent session | {count} | 0 | {count} | {total} | {coverage} |" in markdown
        cells = ("Agent session", count, 0, count, total, coverage)
        assert "".join(f"<td>{value}</td>" for value in cells) in html


@pytest.mark.parametrize("invalidate", [
    pytest.param(lambda c: c.update(session_id="other"), id="wrong-session"),
    pytest.param(lambda c: c.update(trial_id="other"), id="wrong-trial"),
    pytest.param(lambda c: c.update(started_at=c["started_at"] + 1), id="late-start"),
    pytest.param(lambda c: c.update(ended_at=c["ended_at"] - 1), id="early-end"),
    pytest.param(lambda c: c["includes"].update(failures_retries=False), id="omitted-retries"),
    pytest.param(lambda c: c["includes"].update(final=1), id="non-boolean"),
    pytest.param(lambda c: c.update(scope="settled_search_rounds"), id="wrong-scope"),
])
def test_incomplete_declaration_retains_only_observed_tokens(experiment, invalidate):
    pair = _token_comparison(experiment)
    on, off = [t["id"] for t in pair[1]["trials"]]
    _, result = finish(pair, on, token_coverage=invalidate)
    finish(pair, off, token_coverage=True)
    assert result["metrics"]["tokens"] is result["attempt_tokens"] is None
    usage = result["benchmark_metrics"]["token_usage"]
    assert usage["total_tokens"] is None and usage["observed_tokens"] == 120
    assert usage["coverage"] == "partial"
    assert usage["missing_reason"] == "complete_session_usage_unavailable"
    report = operation(pair, "report")
    assert report["assessment"]["conclusion"]["kind"] == "insufficient_evidence"
    assert report["final_performance"]["tasks"][0]["value"] == 1
    assert _document(report)["trials"][0]["benchmark_metrics"]["token_usage"] == usage


def test_coverage_rule_cannot_be_removed_after_preparation(experiment):
    root, _, _ = experiment
    plan_path = root / "experiment.json"
    plan = json.loads(plan_path.read_bytes())
    del plan["token_coverage_rule"]
    compare.atomic_write_json(plan_path, plan)
    with pytest.raises(ValueError, match="Frozen comparison plan changed"):
        compare.report(root)


def test_partial_tokens_do_not_block_a_speedup_only_policy(experiment):
    pair = _token_comparison(experiment, select_tokens=False)
    on, off = [t["id"] for t in pair[1]["trials"]]
    finish(pair, on, factor=3)
    finish(pair, off, factor=2)
    report = operation(pair, "report")
    assert report["assessment"]["conclusion"]["kind"] == "efficiency_improved"
    assert report["assessment"]["pairs"][0]["metrics"]["tokens"]["factor"] is None
    assert report["final_performance"]["tasks"][0]["value"] == 1.5


def _replace_plan_field(root, field, marker):
    plan_path, state_path = root / "experiment.json", root / "state.json"
    plan = json.loads(plan_path.read_bytes())
    del plan[field]
    plan.update(marker)
    state = json.loads(state_path.read_bytes())
    state["plan_digest"] = compare.digest(plan)
    compare.atomic_write_json(plan_path, plan)
    compare.atomic_write_json(state_path, state)


def _freeze_token_rule(root, marker):
    _replace_plan_field(root, "token_coverage_rule", marker)


@pytest.mark.parametrize("marker", [{}, {"token_coverage_rule": "future"},
                                    {"token_coverage_rule": None}, {"token_coverage_rule": True}])
def test_only_absent_marker_replays_the_historical_token_verdict(experiment, marker):
    pair = _token_comparison(experiment)
    root, initial, _ = pair
    _freeze_token_rule(root, marker)
    for trial, count in zip(initial["trials"], (10, 100)):
        finish(pair, trial["id"], token_coverage=bool(marker),
               usage_counts={"input_tokens": count, "output_tokens": 0})
    report = _document(operation(pair, "report"))
    expected = "insufficient_evidence" if marker else "efficiency_improved"
    assert report["assessment"]["conclusion"]["kind"] == expected
    assert report["final_performance"]["tasks"][0]["value"] == 1
    for trial, count in zip(report["trials"], (10, 100)):
        usage = trial["benchmark_metrics"]["token_usage"]
        assert usage["observed_tokens"] == count and usage["total_tokens"] is None
        assert trial["metrics"]["tokens"] == (None if marker else count)
        assert trial["attempt_accounting"]["tokens"] == (None if marker else count)
        if marker:
            assert usage["missing_reason"] == "unsupported_token_coverage_rule"
            assert trial["attempt_accounting"]["token_coverage"] == "partial"


def test_covered_retry_cannot_complete_an_earlier_subtotal(experiment):
    pair = _token_comparison(experiment)
    on, off = [t["id"] for t in pair[1]["trials"]]
    _, failed = finish(pair, on, final=False, host_state="failed",
                       usage_counts={"input_tokens": 20, "output_tokens": 4})
    operation(pair, "retry", on)
    finish(pair, on, session_id=on + "-retry", token_coverage=True,
           usage_counts={"input_tokens": 80, "output_tokens": 20})
    finish(pair, off, token_coverage=True)
    report = operation(pair, "report")
    trial = _document(report)["trials"][0]
    first, retry = trial["attempts"]
    assert first["status"] == failed["status"] == "blocked"
    assert first["observed_tokens"] == 24 and first["tokens"] is None
    assert first["token_coverage"] == "partial"
    assert retry["tokens"] == retry["observed_tokens"] == trial["metrics"]["tokens"] == 100
    assert retry["token_coverage"] == "complete"
    assert report["assessment"]["pairs"][0]["metrics"]["tokens"]["factor"] == 1.2
    assert report["assessment"]["conclusion"]["kind"] == "efficiency_improved"
    arm = trial["attempt_accounting"]
    assert arm["failed_attempts"] == 1 and arm["token_coverage"] == "partial"
    assert arm["tokens"] is None and arm["observed_tokens"] == 124
    assert arm["missing_reasons"]["tokens"] == [
        "attempt 1: complete_session_usage_unavailable"]
    markdown = Path(report["reports"]["markdown"]).read_text(encoding="utf-8")
    html = Path(report["reports"]["html"]).read_text(encoding="utf-8")
    for observed in (24, 124):
        assert f"| {observed} | unknown | partial |" in markdown
        assert f"<td>{observed}</td><td>unknown</td><td>partial</td>" in html


def test_new_metrics_missing_tokens_does_not_remove_valid_performance(experiment):
    _, initial, _ = experiment
    for trial in initial["trials"]:
        finish(experiment, trial["id"], usage=False)
    report = operation(experiment, "report")
    metrics = report["benchmark_metrics"]["tasks"][0]["metrics"]
    assert metrics["performance_benefit_ratio"]["value"] == 1
    assert metrics["token_consumption_ratio"]["value"] is None
    assert metrics["token_consumption_ratio"]["missing_reasons"]


def test_knowledge_final_can_remain_comparable_after_terminal_host_failure(experiment):
    on, off = [trial["id"] for trial in experiment[1]["trials"]]
    _, failed = finish(experiment, on, host_state="failed", factor=3)
    finish(experiment, off, factor=2)
    assert failed["metrics_comparable"] and not failed["eligible"]
    report = operation(experiment, "report")
    assert report["assessment"]["conclusion"]["kind"] == "insufficient_evidence"
    metrics = report["benchmark_metrics"]["tasks"][0]["metrics"]
    row, = report["final_performance"]["tasks"]
    assert row["value"] == metrics["performance_benefit_ratio"]["value"] == 1.5
    assert row["direction"] == 1


def test_boolean_child_schema_cannot_upgrade_unknown_tokens(experiment, monkeypatch):
    from inferrsi.harness import manager

    original = manager.run_session

    def boolean_policy(request, **kwargs):
        if request.action == "start":
            metadata = kwargs["report_metadata"]["benchmark_metrics"]
            kwargs["report_metadata"] = {"benchmark_metrics": {
                **metadata, "metrics_schema_version": True}}
        return original(request, **kwargs)

    monkeypatch.setattr(manager, "run_session", boolean_policy)
    trial = experiment[1]["trials"][0]["id"]
    _, result = finish(experiment, trial, token_coverage=True)
    assert result["benchmark_metrics"]["token_usage"]["total_tokens"] is None
    assert result["benchmark_metrics"]["assessed_steps"] is None
    assert result["metrics_comparable"] is False


def test_default_cli_requires_environment_and_discovers_both_tasks(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert main(["benchmarks", "compare"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "configuration_required"
    assert result["resolved_config"]["tasks"] == list(compare.DEFAULT_TASKS)
    assert result["resolved_config"]["rounds"] == 8
    assert not list(tmp_path.iterdir())


def test_unspecified_target_cannot_freeze_authored_actions(tmp_path, capsys, monkeypatch):
    task = "qwen21-denoise-npu"
    directory = tmp_path / task
    shutil.copytree(compare.task_resources(task), directory)
    path = directory / "task.json"
    manifest = json.loads(path.read_bytes())
    manifest["knowledge_delivery"].pop("decision")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    original = compare.task_resources
    monkeypatch.setattr(compare, "task_resources",
                        lambda n: directory if n == task else original(n))
    root = tmp_path / "unscoped"
    with pytest.raises(SystemExit) as refused:
        main(["benchmarks", "compare", "--environment-id", "software-control",
              "--output", str(root)])
    assert refused.value.code == 2
    assert "qwen_image_21_eager_t2i" in capsys.readouterr().err
    assert not root.exists()


def test_legacy_unsealed_preparation_and_off_runtime_boots(
    tmp_path, capsys, legacy_package, monkeypatch,
):
    monkeypatch.setattr(compare, "files", lambda _: legacy_package)
    tasks = legacy_package / "benchmark/tasks"
    monkeypatch.setattr(compare, "task_resources", lambda name: tasks / name)
    task = tasks / "qwen21-denoise-npu/task.json"
    manifest = json.loads(task.read_bytes())
    manifest["knowledge_delivery"].pop("decision")
    task.write_text(json.dumps(manifest), encoding="utf-8")
    root = tmp_path / "real-corpus-comparison"
    assert main(["benchmarks", "compare", "--environment-id", "software-control",
                 "--output", str(root)]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert len(prepared["trials"]) == 4
    assert {trial["task"] for trial in prepared["trials"]} == set(compare.DEFAULT_TASKS)
    plan = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    assert "knowledge_delivery" in plan["task_settings"]["qwen21-denoise-npu"]
    assert "knowledge_delivery" not in plan["task_settings"]["moe-forward-npu"]
    on = next(t for t in prepared["trials"]
              if t["condition"] == "on" and t["task"] == "qwen21-denoise-npu")
    card = plan["task_settings"][on["task"]]["knowledge_delivery"]
    path = "knowledge/data/skill_library/records/" + card["ref"].split(":", 1)[1] + ".json"
    on_root = compare._io_path(root / on["workspace"] / "runtime/inferrsi")
    assert (on_root / path).read_bytes() == (legacy_package / path).read_bytes()
    off = next(trial for trial in prepared["trials"]
               if trial["condition"] == "off" and trial["task"] == "qwen21-denoise-npu")
    assert "Knowledge argv" not in compare._prompt(root, plan, off, root / off["workspace"])
    runtime = compare._io_path(root / off["workspace"] / "runtime")
    environment = {**os.environ, "PYTHONPATH": str(runtime), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-B", "-m", "inferrsi", "benchmarks", "--help"],
                            cwd=tmp_path, env=environment, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert b"compare" in result.stdout


def test_prepare_failure_does_not_publish_partial_experiment(experiment, monkeypatch):
    root, _, _ = experiment
    from inferrsi.apps.cli.arguments import parser

    def interrupted(*_):
        raise OSError("Synthetic copy failure")

    monkeypatch.setattr(compare, "_copy_runtime", interrupted)
    output = root.parent / "interrupted"
    with pytest.raises(OSError, match="copy failure"):
        compare.prepare(parser().parse_args([
            "benchmarks", "compare", "--config", str(root.parent / "config.json"),
            "--output", str(output)]))
    assert not output.exists()
    assert not list(root.parent.glob(".compare-*"))


def test_only_inferrsi_focus_inherits_the_shared_default(monkeypatch):
    from inferrsi.apps.cli.arguments import parser
    from inferrsi.harness.profiler import search

    args = parser()
    command = ["benchmarks", "compare"]
    for flags in ([], ["--focus", "knowledge"], ["--focus", "indexer"]):
        assert "profiling" not in compare.resolve_config(args.parse_args(command + flags))[0]
        with pytest.raises(ValueError, match="requires --focus inferrsi"):
            compare.resolve_config(args.parse_args(command + flags + ["--profiling", "each"]))
    monkeypatch.setattr(search, "DEFAULT_MODE", "first")
    command.extend(["--focus", "inferrsi"])
    assert compare.resolve_config(args.parse_args(command))[0]["profiling"] == "first"
    assert compare.resolve_config(args.parse_args(command + ["--profiling", "off"]))[0][
        "profiling"] == "off"


def test_cli_overrides_config_and_reports_sources(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"rounds":2,"policy":{"tolerances":{"speedup":0.01}}}')
    from inferrsi.apps.cli.arguments import parser

    resolved, sources = compare.resolve_config(parser().parse_args([
        "benchmarks", "compare", "--config", str(config), "--rounds", "4"]))
    assert resolved["rounds"] == 4 and sources["rounds"] == "cli"
    assert resolved["policy"]["tolerances"]["speedup"] == 0.01
    assert resolved["policy"]["tolerances"]["wall_seconds"] == 0


@pytest.mark.parametrize("field,value", [("rounds", True), ("repeats", 0),
    ("max_minutes", float("inf")), ("task_arguments", []), ("unexpected", 1)])
def test_invalid_configuration_rejected(tmp_path, field, value):
    from inferrsi.apps.cli.arguments import parser

    config = tmp_path / "bad.json"
    config.write_text(json.dumps({field: value}))
    with pytest.raises(ValueError):
        compare.resolve_config(parser().parse_args([
            "benchmarks", "compare", "--config", str(config)]))


def test_preparation_separates_corpus_and_preserves_shared_runtime(experiment):
    root, initial, _ = experiment
    assert len(initial["trials"]) == 2
    assert initial["next_action"]["operation"] == "dispatch"
    for trial in initial["trials"]:
        corpus = root / trial["workspace"] / "runtime/inferrsi/knowledge/data"
        assert corpus.exists() is (trial["condition"] == "on")
    status = operation(experiment, "status")
    assert [trial["state"] for trial in status["trials"]] == ["pending", "pending"]


def test_off_runtime_omits_installed_and_authored_knowledge(tmp_path):
    source = tmp_path / "package"
    private = {"_release_intake_generation.txt", "_atomic/knowledge/seal.json",
               "_atomic/skills/card.md", "knowledge/data/card.json",
               "knowledge/atoms/claim.json", "knowledge/compositions/card.json"}
    shared = {"knowledge/atomic/reader.py", "benchmark/tasks/task/task.json"}
    for name in private | shared:
        path = source / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"fixture")
    root = tmp_path / "plan"
    root.mkdir()
    decision = {"purpose": "mechanism", "target": {"backend": "ascend"}}
    settings = {"task": {"knowledge_delivery": {"decision": decision}}}
    compare._prepare_at({"tasks": ["task"], "repeats": 1}, {}, source, settings, root)
    plan, _ = compare._load(root)
    assert set(plan["runtime_files"]) == shared
    assert set(plan["knowledge_files"]) == private
    on, off = plan["trials"]
    conditions = root / on["workspace"] / on["knowledge_conditions_file"]
    assert json.loads(conditions.read_bytes()) == decision["target"]
    assert "knowledge_conditions_file" not in off
    assert not (root / off["workspace"] / conditions.name).exists()
    conditions.write_bytes(b"{}")
    assert compare._runtime_error(root, plan, on, 1) == "changed_knowledge_conditions"
    with pytest.raises(ValueError, match="Frozen comparison runtime changed"):
        compare._load(root)
    conditions.unlink()
    assert compare._runtime_error(root, plan, on, 1) == "missing_knowledge_conditions"
    for trial, expected in ((on, shared | private), (off, shared)):
        runtime = root / trial["workspace"] / "runtime/inferrsi"
        assert set(compare._manifest(runtime)) == expected
    # A previously frozen common manifest could put the seal and pin in both arms.
    plan["runtime_files"].update(plan["knowledge_files"])
    for name in private:
        (runtime / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / name, runtime / name)
    assert compare._runtime_error(root, plan, off, 1) == "changed"


def test_dispatch_once_and_serial_order(experiment):
    first, second = [trial["id"] for trial in experiment[1]["trials"]]
    assert operation(experiment, "dispatch", first)["may_create"]
    assert not operation(experiment, "dispatch", first)["may_create"]
    with pytest.raises(ValueError, match="next declared"):
        compare.dispatch(experiment[0], second)
    assert operation(experiment, "dispatch", second, "--parallel")["may_create"]
    assert not operation(experiment, "dispatch", second, "--parallel")["may_create"]


def test_binding_is_idempotent_for_one_trial_and_rejects_reuse(experiment):
    root, initial, capsys = experiment
    first, second = [trial["id"] for trial in initial["trials"]]
    operation(experiment, "dispatch", first)
    operation(experiment, "dispatch", second, "--parallel")
    receipt = root / "receipt.json"
    receipt.write_text('{"synthetic_host_creation":true}', encoding="utf-8")
    arguments = ["--host", "synthetic", "--session-id", "shared", "--receipt", str(receipt)]
    first_bind = operation(experiment, "bind", first, *arguments)
    assert operation(experiment, "bind", first, *arguments) == first_bind
    with pytest.raises(SystemExit) as error:
        operation(experiment, "bind", second, *arguments, "--host-id", "local")
    assert error.value.code == 2
    assert f"already bound to trial {first}" in capsys.readouterr().err
    assert operation(experiment, "status")["trials"][1]["host"]["native_session"] is None


def test_full_pair_collects_independent_finals_trace_and_report(experiment):
    first, second = [trial["id"] for trial in experiment[1]["trials"]]
    _, on = finish(experiment, first, token_coverage=True)
    assert on["eligible"] and on["metrics"]["speedup"] == 2
    assert on["trace"][0]["strategy"] == "Synthetic strategy"
    assert on["trace"][0]["knowledge_refs"] is None
    assert on["metrics"]["tokens"] == 120
    executable = Path(sys.executable)
    python_alias = os.sep.join((str(executable.parent), ".", executable.name))
    _, off = finish(experiment, second, factor=1.5, python=python_alias)
    assert off["eligible"] and off["knowledge_deliveries"] == []
    report = operation(experiment, "report")
    assert report["assessment"]["counts"]["eligible_pairs"] == 1
    pair, = report["assessment"]["pairs"]
    assert pair["campaign_overlap"] == {"status": "disjoint", "seconds": 0}
    assert all(Path(path).is_file() for path in report["reports"].values())
    assert report["next_action"]["operation"] == "completed"
    assert operation(experiment, "status")["next_action"]["operation"] == "completed"


def test_report_excludes_legacy_duplicate_bindings(experiment):
    first, second = [trial["id"] for trial in experiment[1]["trials"]]
    finish(experiment, first, token_coverage=True)
    _export_allocations(experiment, first)
    finish(experiment, second, legacy_session_id=first)
    report = operation(experiment, "report")
    assert report["assessment"]["counts"]["eligible_pairs"] == 0
    document = json.loads(Path(report["reports"]["json"]).read_text(encoding="utf-8"))
    for trial in document["trials"]:
        assert not trial["eligible"]
        assert "Native session is bound to multiple comparison trials" in trial["gaps"]
        # Each recorded success stays one; the shared session is a current-evidence gap
        # that withholds the successful wall without inventing a historical failure.
        row, accounting = trial["attempts"][0], trial["attempt_accounting"]
        assert (row["status"], row["eligible"]) == ("completed", True)
        assert row["reverification"] == {
            "verified": False, "status": "completed", "eligible": False,
            "added_gaps": ["Native session is bound to multiple comparison trials"]}
        assert accounting["failed_attempts"] == 0
        assert accounting["success_wall_seconds"] is None
        assert accounting["missing_reasons"]["success_wall_seconds"] == [
            "selected_attempt_current_evidence_not_verified"]
        # Both arms exported valid usage and windows for the one shared session; neither
        # arm may claim that usage or interval as its own.
        assert row["device_seconds"] is None and row["device_seconds_missing"] == (
            "native_session_bound_to_multiple_attempts")
        assert row["tokens"] is None and row["attempt_window"] is None
        assert row["observed_tokens"] is None and row["token_coverage"] == "unknown"
        assert trial["metrics"]["tokens"] is None
        assert trial["benchmark_metrics"]["token_usage"]["observed_tokens"] is None
        assert row["tokens_missing"] == row["attempt_window_missing"] == (
            "native_session_bound_to_multiple_attempts")
        assert accounting["tokens"] is None and accounting["observed_tokens"] is None
        assert accounting["token_coverage"] == "unknown"
        assert accounting["total_wall_seconds"] is None
        assert accounting["missing_reasons"]["tokens"] == [
            "attempt 1: native_session_bound_to_multiple_attempts"]
        assert accounting["missing_reasons"]["total_wall_seconds"] == [
            "attempt 1: native_session_bound_to_multiple_attempts"]


def test_shared_failed_hosts_clear_versioned_observations_on_unmarked_plans(experiment):
    root, initial, _ = experiment
    _freeze_token_rule(root, {})
    first, second = [trial["id"] for trial in initial["trials"]]
    for trial in (first, second):
        _, collected = finish(experiment, trial, final=False, host_state="failed",
                              legacy_session_id=first if trial == second else None)
        assert "host_session_tokens" not in collected["usage"]
        assert collected["benchmark_metrics"]["token_usage"]["observed_tokens"] == 120

    report = operation(experiment, "report")
    assert report["assessment"]["conclusion"]["kind"] == "insufficient_evidence"
    for trial in _document(report)["trials"]:
        assert trial["attempt_accounting"]["observed_tokens"] is None
        metrics = trial["benchmark_metrics"]
        usage = metrics["token_usage"]
        assert usage["observed_tokens"] is usage["total_tokens"] is None
        assert usage["coverage"] == "unknown"
        assert usage["missing_reason"] == compare.SHARED_SESSION
        assert metrics["missing_reasons"]["token_usage"] == [compare.SHARED_SESSION]
    for kind in ("markdown", "html"):
        text = Path(report["reports"][kind]).read_text(encoding="utf-8")
        assert "tokens: partial" not in text
        assert text.count("tokens: unknown") == 2


def test_report_does_not_double_count_a_session_shared_by_one_arms_attempts(experiment):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    operation(experiment, "retry", on)
    finish(experiment, on, legacy_session_id=on, legacy_attempt=2, token_coverage=True)
    finish(experiment, off, factor=1.5, token_coverage=True)
    document = _document(operation(experiment, "report"))
    arm = document["trials"][0]
    attempts, accounting = arm["attempts"], arm["attempt_accounting"]
    # Historical classification is kept; only the shared session's costs become unknown.
    assert [(item["status"], item["eligible"]) for item in attempts] == [
        ("blocked", False), ("completed", True)]
    assert all(item["tokens"] is None and item["attempt_window"] is None for item in attempts)
    assert all(item["observed_tokens"] is None for item in attempts)
    assert accounting["observed_tokens"] is None
    assert accounting["failed_attempts"] == 1
    assert accounting["tokens"] is None and accounting["token_coverage"] == "unknown"
    assert accounting["total_wall_seconds"] is None
    assert accounting["missing_reasons"]["tokens"] == [
        f"attempt {number}: native_session_bound_to_multiple_attempts" for number in (1, 2)]
    off_accounting = document["trials"][1]["attempt_accounting"]
    assert off_accounting["tokens"] == 120 and off_accounting["total_wall_seconds"] is not None


def test_report_excludes_different_observed_environments(experiment):
    first, second = [trial["id"] for trial in experiment[1]["trials"]]
    finish(experiment, first)
    finish(experiment, second, environment_digest="b" * 64)
    report = operation(experiment, "report")
    assert report["assessment"]["counts"]["eligible_pairs"] == 0
    performance, = report["final_performance"]["tasks"]
    assert performance["direction"] is performance["value"] is None
    assert performance["eligible_pairs"] == 0
    assert any("incomparable_or_missing_trial" in gap for gap in performance["missing_reasons"])
    document = json.loads(Path(report["reports"]["json"]).read_text(encoding="utf-8"))
    assert all("Paired actual Agent/environment settings differ" in trial["gaps"]
               for trial in document["trials"])


def test_missing_final_is_not_replaced_by_best_round(experiment):
    trial = experiment[1]["trials"][0]["id"]
    _, result = finish(experiment, trial, final=False)
    assert not result["eligible"]
    assert result["metrics"]["speedup"] is None
    report = operation(experiment, "report")
    assert report["assessment"]["conclusion"]["kind"] == "insufficient_evidence"


def test_valid_final_regression_remains_a_measurement(experiment):
    trial = experiment[1]["trials"][0]["id"]
    _, result = finish(experiment, trial, final_score=0.98)
    assert result["eligible"]
    assert result["metrics"]["speedup"] == 0.98
    assert result["final"]["speedup"] == 0.98
    assert result["trace"][0]["best_speedup"] == 2


def test_missing_usage_stays_unknown(experiment):
    trial = experiment[1]["trials"][0]["id"]
    _, result = finish(experiment, trial, usage=False)
    assert result["eligible"] and result["metrics"]["tokens"] is None


def _record_conflicting_supplements(experiment, trial):
    root, _, _ = experiment
    receipt = root / (trial + "-receipt.json")
    observation = json.loads(receipt.read_bytes())
    for violation, tokens in ((True, 130), (False, 140)):
        observation["benchmark_observation"]["knowledge_policy_violation"] = violation
        observation["usage"]["input_tokens"] = tokens - 20
        receipt.write_text(json.dumps(observation), encoding="utf-8")
        operation(experiment, "record", trial, "--observation", str(receipt))


@pytest.mark.parametrize("collected", [False, True])
def test_missing_observation_kind_cannot_hide_a_conflict(experiment, collected):
    root, initial, _ = experiment
    first, second = [trial["id"] for trial in initial["trials"]]
    finish(experiment, first)
    finish(experiment, second, token_coverage=True, collect=collected)
    _record_conflicting_supplements(experiment, second)
    state_path = root / "jobs" / second / "state.json"
    state = json.loads(state_path.read_bytes())
    del state["receipts"][-2]["kind"]
    state_path.write_text(json.dumps(state), encoding="utf-8")

    if not collected:
        with pytest.raises(ValueError, match="Malformed retained host receipt"):
            compare.collect(root, second)
    report = operation(experiment, "report")
    verified, blocked = json.loads(Path(report["reports"]["json"]).read_bytes())["trials"]
    assert verified["eligible"] and verified["benchmark_metrics"]["final_speedup"] == 2
    assert blocked["status"] == "blocked" and not blocked["eligible"]
    assert blocked["benchmark_metrics"] is None
    assert blocked["gaps"] == ["Native job evidence could not be verified (ValueError)"]
    assert report["assessment"]["conclusion"]["kind"] == "insufficient_evidence"
    assert report["assessment"]["counts"]["eligible_trials"] == 1


@pytest.mark.parametrize("arm", [0, 1])
@pytest.mark.parametrize("collected", [False, True])
def test_conflicting_completed_observations_stay_unpaired(experiment, arm, collected):
    root, initial, _ = experiment
    trial = initial["trials"][arm]["id"]
    if arm == 1:
        finish(experiment, initial["trials"][0]["id"])
    _, original = finish(experiment, trial, token_coverage=True, collect=collected)
    conflict = "conflicting_knowledge_policy_observations"
    _record_conflicting_supplements(experiment, trial)
    saved = operation(experiment, "collect", trial)["trial"]
    if collected:
        assert saved == original and saved["eligible"] and saved["metrics"]["tokens"] == 120
    else:
        assert conflict in saved["gaps"] and not saved["eligible"]
        assert not saved["metrics_comparable"] and saved["metrics"]["tokens"] == 140
    if arm == 0:
        finish(experiment, initial["trials"][1]["id"])
    report = operation(experiment, "report")
    document = json.loads(Path(report["reports"]["json"]).read_bytes())
    current = next(row for row in document["trials"] if row["id"] == trial)
    assert conflict in current["gaps"] and not current["eligible"]
    assert not current["metrics_comparable"] and current["metrics"]["tokens"] == 140
    assert current["final"] == saved["final"]
    review = current["attempts"][0]["reverification"]
    assert not review["eligible"] and review["verified"] is not collected
    assert (conflict in review["added_gaps"]) is collected
    pair, = document["assessment"]["pairs"]
    assert not pair["eligible"] and any(conflict in gap for gap in pair["gaps"])


def test_supplements_require_literal_policy_booleans(experiment):
    root, initial, _ = experiment
    trial = initial["trials"][0]["id"]
    finish(experiment, trial, collect=False)
    receipt = root / (trial + "-receipt.json")
    observation = json.loads(receipt.read_bytes())
    for value in (1, "true", None, False):
        observation["benchmark_observation"]["knowledge_policy_violation"] = value
        receipt.write_text(json.dumps(observation), encoding="utf-8")
        operation(experiment, "record", trial, "--observation", str(receipt))
    assert operation(experiment, "collect", trial)["trial"]["eligible"]


def test_changed_evidence_after_collection_invalidates_report(experiment):
    trial = experiment[1]["trials"][0]["id"]
    campaign, result = finish(experiment, trial)
    assert result["eligible"]
    (campaign / "frozen/baseline.py").write_text("CHANGED = True\n")
    result = operation(experiment, "report")
    document = json.loads(Path(result["reports"]["json"]).read_text(encoding="utf-8"))
    assert not document["trials"][0]["eligible"]
    assert result["assessment"]["conclusion"]["kind"] == "insufficient_evidence"


@pytest.mark.parametrize(("damage", "field"), [
    ("missing-receipt", None), ("changed-receipt", None),
    ("last_observation", "path"), ("last_observation", "sha256"),
    ("receipts", "path"), ("receipts", "sha256"),
])
def test_bad_native_receipt_keeps_verified_arm_in_report(experiment, damage, field):
    root, initial, _ = experiment
    first, second = [trial["id"] for trial in initial["trials"]]
    finish(experiment, first)
    collected = damage == "missing-receipt"
    finish(experiment, second, collect=collected)
    job = root / "jobs" / second
    state_path = job / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    receipt = job / state["last_observation"]["path"]
    if collected:
        receipt.unlink()
    elif damage == "changed-receipt":
        receipt.write_text("{}", encoding="utf-8")
    else:
        reference = state["receipts"][-1] if damage == "receipts" else state["last_observation"]
        del reference[field]
        state_path.write_text(json.dumps(state), encoding="utf-8")

    report = operation(experiment, "report")
    document = json.loads(Path(report["reports"]["json"]).read_text(encoding="utf-8"))
    verified, blocked = document["trials"]
    assert verified["eligible"] and verified["benchmark_metrics"]["final_speedup"] == 2
    assert blocked["status"] == "blocked" and not blocked["eligible"]
    assert blocked["benchmark_metrics"] is None
    evidence_gap = "Native job evidence could not be verified"
    error = "FileNotFoundError" if collected else "ValueError"
    assert blocked["gaps"] == [f"{evidence_gap} ({error})"]
    assert report["assessment"]["conclusion"]["kind"] == "insufficient_evidence"
    assert report["assessment"]["counts"]["eligible_trials"] == 1
    assert report["benchmark_metrics"]["performance_benefit_ratio"] is None
    for name in ("markdown", "html"):
        assert evidence_gap in Path(report["reports"][name]).read_text(encoding="utf-8")
    next_action = report["next_action"]
    # The documented resume path reads the same damaged job without failing.
    assert compare.status(root)["next_action"]["operation"] == next_action["operation"]
    if collected:
        assert next_action["operation"] == "completed"
    else:
        assert next_action["operation"] == "inspect_retained_host_evidence"
        assert next_action["trial"] == second
        expected_error = {
            "changed-receipt": "Retained host receipt changed",
            "last_observation": "Malformed retained host observation",
            "receipts": "Malformed retained host receipt",
        }[damage]
        with pytest.raises(ValueError, match=expected_error):
            compare.collect(root, second)


@pytest.mark.parametrize("damage", ["missing-summary", "blank-summary", "later-reference",
                                    "later-recorded-at", "knowledge-rebound"])
def test_report_rejects_incomplete_or_rebound_diagnosis(experiment, damage):
    first = experiment[1]["trials"][0]["id"]
    campaign, collected = finish(experiment, first, knowledge=damage == "knowledge-rebound")
    assert collected["eligible"]
    path = campaign / "state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    diagnosis = state["diagnoses"][0]
    round_record = state["rounds"][0]
    later = round_record["started_at"] + 1
    if damage == "missing-summary":
        diagnosis.pop("measurement_summary")
    elif damage == "blank-summary":
        diagnosis["measurement_summary"] = " "
    elif damage in ("later-reference", "knowledge-rebound"):
        state["diagnoses"].append({**diagnosis, "id": "diagnosis-later", "recorded_at": later})
        record = state["contexts"][0] if damage == "knowledge-rebound" else round_record
        record["diagnosis_id"] = "diagnosis-later"
    else:
        diagnosis["recorded_at"] = later
    path.write_text(json.dumps(state), encoding="utf-8")
    result = operation(experiment, "report")
    document = json.loads(Path(result["reports"]["json"]).read_text(encoding="utf-8"))
    assert not document["trials"][0]["eligible"]
    assert result["assessment"]["conclusion"]["kind"] == "insufficient_evidence"


def test_actual_model_mismatch_cannot_pass(experiment):
    trial = experiment[1]["trials"][0]["id"]
    _, result = finish(experiment, trial, model="other-model")
    assert not result["eligible"]
    assert any("model" in reason for reason in result["gaps"])


@pytest.mark.parametrize("lock_exists", [False, True])
def test_changed_frozen_runtime_rejects_resume(experiment, monkeypatch, lock_exists):
    root, initial, capsys = experiment
    on, off = initial["trials"]
    assert operation(experiment, "dispatch", on["id"])["may_create"]
    compare_lock = root / ".compare.lock"
    if lock_exists:
        compare_lock.write_bytes(b"\0")
    else:
        compare_lock.unlink()
    for lock in (root / "jobs").rglob("*.lock"):
        lock.unlink()
    runtime = root / off["workspace"] / "runtime/inferrsi"
    data = runtime / "knowledge/data"
    data.mkdir()
    (data / "injected.txt").write_text("Unexpected corpus")

    def snapshot():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    view = operation(experiment, "status")
    assert view["read_only"] is True
    assert view["runtime_issues"] == {off["id"]: "changed"}
    assert view["next_action"]["operation"] == "restore_frozen_runtime"
    assert view["trials"][0]["state"] == "dispatching"
    def unexpected_lock(_path):
        pytest.fail("Mismatched comparison tried to acquire a lock")

    with monkeypatch.context() as patch:
        patch.setattr(compare, "file_lock", unexpected_lock)
        for action in ("dispatch", "retry", "report"):
            with pytest.raises(SystemExit) as error:
                main(["benchmarks", "compare", "--output", str(root), "--action", action,
                      "--trial", off["id"]])
            assert error.value.code == 2
            assert "Frozen comparison runtime changed" in capsys.readouterr().err
    assert snapshot() == before

    shutil.rmtree(data)
    assert "read_only" not in operation(experiment, "status")
    assert operation(experiment, "dispatch", on["id"])["may_create"] is False


def test_round_cannot_cite_undelivered_knowledge(experiment):
    root, _, capsys = experiment
    campaign = root / "citation-control"
    assert main(["benchmarks", "session", "start", "test-work", "--session", str(campaign),
                 "--rounds", "1", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
                 "--condition", "citation-control", "--evaluation-args", ""]) == 0
    capsys.readouterr()
    round_args = ["benchmarks", "session", "round", "--session", str(campaign),
                  "--candidate", str(campaign / "work/candidate.py"), "--hypothesis", "Test"]
    knowledge_args = ["find", "implementation option", "--session", str(campaign)]
    for arguments in (knowledge_args, round_args):
        with pytest.raises(SystemExit) as error:
            main(arguments)
        assert error.value.code == 2
        assert "Record measured bottleneck evidence" in capsys.readouterr().err
    evidence = root / "control-profile.txt"
    evidence.write_text("Synthetic measurement: reference operation took 4 ms.", encoding="utf-8")
    assert main(["benchmarks", "session", "diagnose", "--session", str(campaign),
                 "--bottleneck", "Reference operation", "--evidence", str(evidence)]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        main([*round_args, "--knowledge-ref", "knowledge/missing.json"])
    assert error.value.code == 2
    assert "delivered context" in capsys.readouterr().err
    assert json.loads((campaign / "state.json").read_text())["rounds"] == []


def _document(report):
    return json.loads(Path(report["reports"]["json"]).read_text(encoding="utf-8"))


def _case_review(result):
    paths = result["reports"]
    assert set(paths) == {"json", "markdown", "html", "trace", "dashboard"}
    assert len({Path(path).parent for path in paths.values()}) == 1
    trace = json.loads(Path(paths["trace"]).read_bytes())
    html = Path(paths["dashboard"]).read_text(encoding="utf-8")
    embedded = html.split('id="trace-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == trace
    return trace


def test_comparison_case_trace_round_trip(experiment):
    """Two arms in alternating order. Leave repeat two pending for the progress view."""
    import jsonschema

    base, _, capsys = experiment
    root = base.parent / "two-repeats"
    assert main(["benchmarks", "compare", "--config", str(base.parent / "config.json"),
                 "--output", str(root), "--repeats", "2"]) == 0
    pair = root, json.loads(capsys.readouterr().out), capsys
    on, off, _, _ = [trial["id"] for trial in pair[1]["trials"]]
    fail_before_campaign(pair, on, session_id="private-first-job")
    operation(pair, "retry", on)
    finish(pair, on, session_id="private-retry", factor=2, final_score=1.75)
    finish(pair, off, factor=1.5)

    basic = operation(pair, "report")
    assert set(basic["reports"]) == {"json", "markdown", "html"}
    result = operation(pair, "report", None, "--case-trace")
    for key, path in basic["reports"].items():
        assert Path(result["reports"][key]).read_bytes() == Path(path).read_bytes()
    review = _case_review(result)
    assert review["kind"] == "trace_review" and review["schema_version"] == 2
    assert review["allowed_use"] == "review_only" and not review["eligible_for_evolver"]
    assert "private-" not in json.dumps(review) and "Synthetic strategy" not in json.dumps(review)
    raw = Path(result["reports"]["json"]).read_bytes()
    schema = Path(__file__).parents[2] / "trace/case_trace.schema.json"
    validator = jsonschema.Draft202012Validator(json.loads(schema.read_bytes()))
    cases = review["cases"]
    assert len({case["case_id"] for case in cases}) == len(cases) == 4
    for index, (case, trial) in enumerate(zip(cases, json.loads(raw)["trials"], strict=True)):
        validator.validate(case)
        assert case["root"] is None and case["source"] == "reconstructed"
        assert case["case_id"] == f"comparison:{hashlib.sha256(raw).hexdigest()}:trial:{index + 1}"
        assert case["verdict"] is None
        assert case["search_path"] is case["profile"] is None
        source = case["extensions"]["comparison"]
        assert source["ref"] == f"/trials/{index}"
        assert source["sha256"] == hashlib.sha256(raw).hexdigest()
        for field in ("task", "condition", "repeat", "status", "eligible", "metrics_comparable"):
            assert source[field] == trial[field]
    for case in cases[2:]:
        assert not case["attempts"] and case["coverage"]["measured_attempts"] == 0
        assert case["extensions"]["comparison"]["status"] == "pending"

    retry = cases[0]["extensions"]["comparison"]
    assert retry["current_attempt"] == 2
    for index, entry in enumerate(retry["attempts"]):
        assert entry["attempt_id"] == f"attempt-{index + 1}"
        assert entry["ref"] == f"/trials/0/attempts/{index}"
    assert [entry["status"] for entry in retry["attempts"]] == ["failed", "completed"]
    step, final = cases[0]["attempts"]
    assert step["extensions"]["attempt"] == final["extensions"]["attempt"] == 2
    assert step["round"] == 1 and step["decision"] == "adopted"
    assert step["metrics"][0]["value"] == 2
    assert step["attempt_id"] == "attempt-2:round-1" and step["ref"] == "/trials/0/trace/0"
    assert step["metrics"][0]["ref"] == "/trials/0/trace/0/speedup"
    assert final["phase"] == "final" and final["round"] is final["decision"] is None
    assert final["metrics"][0]["value"] == 1.75 and final["verdict"] == "PASS"
    assert final["attempt_id"] == "attempt-2:final" and final["ref"] == "/trials/0/final"
    assert final["metrics"][0]["ref"] == "/trials/0/final/speedup"

    shutil.rmtree(root / "jobs" / on)
    later = _case_review(operation(pair, "report", None, "--case-trace"))
    history = later["cases"][0]["extensions"]["comparison"]["attempts"]
    assert history[0]["status"] == "failed"
    assert history[0]["reverification"]["verified"] is False
    assert retry["attempts"][0]["reverification"]["verified"] is True
    assert later["cases"][0]["attempts"] == [step, final]
    assert _case_review(result) == review


@pytest.mark.parametrize("options", [
    [], ["--action", "prepare"], ["--action", "status"], ["--action", "retry"],
    ["--action", "grade"], ["--action", "report"],
])
def test_case_trace_requires_report_before_touching_the_experiment(tmp_path, capsys, options):
    root = tmp_path / "comparison"
    output = [] if "report" in options else ["--output", str(root)]
    with pytest.raises(SystemExit) as error:
        main(["benchmarks", "compare", "--case-trace", *options, *output])
    assert error.value.code == 2
    assert "--case-trace requires --action report" in capsys.readouterr().err
    assert not root.exists()


@pytest.mark.parametrize("options", [
    ["--trial", "test"], ["--parallel"], ["--host", "test"], ["--host-id", "test"],
    ["--session-id", "test"], ["--receipt", "test"], ["--observation", "test"],
    ["--step", "0"], ["--description", ""], ["--focus", "knowledge"], ["--repeats", "1"],
])
def test_comparison_trace_rejects_options_for_other_actions(tmp_path, capsys, options):
    with pytest.raises(SystemExit) as error:
        main(["benchmarks", "compare", "--case-trace", "--action", "report",
              "--output", str(tmp_path), *options])
    assert error.value.code == 2
    assert f"--case-trace cannot be combined with {options[0]}" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_case_trace_export_failure_preserves_published_report(experiment, monkeypatch):
    root, _, capsys = experiment
    previous = operation(experiment, "report")["reports"]
    state = (root / "state.json").read_bytes()
    original = Path.write_bytes

    def fail_dashboard(path, data):
        if path.name == "dashboard.html":
            raise OSError("simulated dashboard write failure")
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail_dashboard)
    with pytest.raises(SystemExit) as error:
        operation(experiment, "report", None, "--case-trace")
    assert error.value.code == 2
    assert "simulated dashboard write failure" in capsys.readouterr().err
    assert (root / "state.json").read_bytes() == state
    assert list((root / "reports").iterdir()) == [Path(previous["json"]).parent]


def test_failed_attempt_is_retained_and_counted_after_explicit_retry(experiment):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    first_campaign, _ = finish(experiment, on, final=False, host_state="failed", collect=False)
    with pytest.raises(ValueError, match="Retry only after collecting"):
        compare.retry(root, on)
    failed = operation(experiment, "collect", on)["trial"]
    assert failed["status"] == "blocked" and not failed["eligible"]
    resumed = operation(experiment, "retry", on)
    row = resumed["trials"][0]
    assert row["attempt"] == 2 and row["state"] == "pending" and row["collection"] is None
    assert row["workspace"] == initial["trials"][0]["workspace"] + "-attempt-002"
    assert [(item["attempt"], item["status"]) for item in row["previous_attempts"]] == [
        (1, "blocked")]
    assert (resumed["next_action"]["operation"], resumed["next_action"]["trial"]) == (
        "dispatch", on)
    assert (root / row["workspace"] / "runtime/inferrsi/knowledge/data").is_dir()
    second_campaign, retried = finish(experiment, on, session_id=on + "-attempt-2",
                                      token_coverage=True)
    assert retried["eligible"] and second_campaign != first_campaign
    with pytest.raises(ValueError, match="eligible completed"):
        compare.retry(root, on)
    finish(experiment, off, factor=1.5)

    report = operation(experiment, "report")
    document = _document(report)
    arm = document["trials"][0]
    attempts, accounting = arm["attempts"], arm["attempt_accounting"]
    assert [item["status"] for item in attempts] == ["blocked", "completed"]
    assert [item["native_session"]["session_id"] for item in attempts] == [on, on + "-attempt-2"]
    assert accounting["attempts"] == 2 and accounting["failed_attempts"] == 1
    assert accounting["success_wall_seconds"] == arm["metrics"]["wall_seconds"]
    assert accounting["success_wall_seconds"] == attempts[1]["wall_seconds"]
    windows = [item["attempt_window"] for item in attempts]
    campaigns = [item["campaign_window"] for item in attempts]
    # Each native session encloses its campaign, so start-up and wrap-up are counted.
    for window, campaign in zip(windows, campaigns):
        assert window["started_at"] <= campaign["started_at"]
        assert campaign["ended_at"] is None or campaign["ended_at"] <= window["ended_at"]
    total = windows[1]["ended_at"] - windows[0]["started_at"]
    assert accounting["total_wall_seconds"] == total > accounting["success_wall_seconds"]
    assert total >= campaigns[1]["ended_at"] - campaigns[0]["started_at"]
    assert all(item["reverification"]["verified"] for item in attempts)
    assert accounting["tokens"] is None and accounting["token_coverage"] == "partial"
    assert accounting["observed_tokens"] == 240
    assert first_campaign.is_dir() and (first_campaign / "state.json").is_file()
    from inferrsi.benchmark.comparison import summarize

    assert report["assessment"] == summarize(document["trials"], document["tasks"],
                                             document["repeats"], document["policy"])
    assert report["assessment"]["counts"]["eligible_pairs"] == 1
    assert report["next_action"]["operation"] == "completed"
    for name in ("markdown", "html"):
        text = Path(report["reports"][name]).read_text(encoding="utf-8")
        assert "Attempts and wall time" in text
        assert "1: blocked; 2: completed" in text
        assert "Total wall from first attempt start" in text


def test_late_campaign_return_cannot_replace_collected_retry(experiment):
    root, initial, _ = experiment
    first, other = [trial["id"] for trial in initial["trials"]]
    earlier, failed = finish(experiment, first, factor=9, host_state="failed")
    assert failed["metrics"]["speedup"] == 9 and not failed["eligible"]
    operation(experiment, "retry", first)
    current, selected = finish(experiment, first, session_id="retry", factor=2, token_coverage=True)
    finish(experiment, other, factor=3)
    before = operation(experiment, "report")
    assert before["assessment"]["counts"]["eligible_pairs"] == 1
    original = _document(before)["trials"][0]
    saved = current.rename(root / "saved-return")
    shutil.copytree(earlier, current)

    report = operation(experiment, "report", None, "--case-trace")
    trial, peer = _document(report)["trials"]
    assert not trial["eligible"] and not trial["metrics_comparable"]
    assert trial["final"] is None and trial["trace"] == []
    assert trial["benchmark_metrics"] is None and trial["campaign_window"] is None
    assert trial["metrics"]["speedup"] is trial["metrics"]["wall_seconds"] is None
    assert trial["knowledge_deliveries"] == []
    assert trial["observed_settings"] == selected["observed_settings"]
    assert peer["eligible"] and peer["metrics"]["speedup"] == 3
    assert report["assessment"]["counts"]["eligible_pairs"] == 0
    previous, retry = trial["attempts"]
    assert previous == original["attempts"][0]
    assert retry["status"] == "completed" and retry["eligible"]
    assert retry["reverification"]["verified"] is False
    assert retry["reverification"]["added_gaps"] == trial["gaps"]
    assert retry["attempt_window"] == original["attempts"][1]["attempt_window"]
    assert retry["observed_tokens"] == 120 and retry["tokens"] is None
    assert retry["campaign_ownership"] == "campaign_mismatch"
    case = _case_review(report)["cases"][0]
    assert case["attempts"] == [] and case["coverage"]["measured_attempts"] == 0
    history = case["extensions"]["comparison"]["attempts"]
    assert history[1]["campaign_ownership"] == "campaign_mismatch"
    assert history[1]["eligible"] and not history[1]["reverification"]["eligible"]
    assert operation(experiment, "collect", first)["trial"] == selected
    with pytest.raises(ValueError, match="eligible completed"):
        compare.retry(root, first)

    shutil.rmtree(current)
    shutil.copytree(saved, current)
    restored = _document(operation(experiment, "report"))["trials"][0]
    assert restored["attempts"] == original["attempts"]
    assert restored["eligible"] and restored["final"]["speedup"] == 2


def test_campaign_restored_between_delivery_and_control_reads(experiment, monkeypatch):
    root, initial, _ = experiment
    first = initial["trials"][0]["id"]
    earlier, _ = finish(experiment, first, host_state="failed", factor=9)
    operation(experiment, "retry", first)
    current, _ = finish(experiment, first, session_id="retry", factor=2)
    correct = current.rename(root / "correct-return")
    shutil.copytree(earlier, current)
    project = compare.project

    def restore_after_projection(campaign, **options):
        projected = project(campaign, **options)
        if campaign == current:
            current.rename(root / "late-return")
            correct.rename(current)
        return projected

    with monkeypatch.context() as patch:
        patch.setattr(compare, "project", restore_after_projection)
        report = operation(experiment, "report", None, "--case-trace")
    trial = _document(report)["trials"][0]
    assert trial["campaign_ownership"] == "campaign_mismatch"
    assert trial["final"] is None and trial["benchmark_metrics"] is None
    assert not _case_review(report)["cases"][0]["attempts"]
    recovered = _document(operation(experiment, "report"))["trials"][0]
    assert recovered["eligible"] and recovered["final"]["speedup"] == 2


def test_return_changes_after_control_read_withholds_campaign_only(experiment, monkeypatch):
    root, initial, _ = experiment
    first = initial["trials"][0]["id"]
    earlier, _ = finish(experiment, first, host_state="failed", factor=9)
    operation(experiment, "retry", first)
    current, selected = finish(experiment, first, session_id="retry", token_coverage=True)
    read = manager.read_session_records

    def replace_after_read(campaign):
        records = read(campaign)
        if campaign == current:
            current.rename(root / "original")
            shutil.copytree(earlier, current)
        return records

    monkeypatch.setattr(manager, "read_session_records", replace_after_read)
    report = operation(experiment, "report", None, "--case-trace")
    trial = _document(report)["trials"][0]
    assert "Campaign changed while collecting" in trial["gaps"]
    assert trial["campaign_ownership"] == "campaign_mismatch"
    assert trial["final"] is None and trial["trace"] == []
    assert trial["benchmark_metrics"] is None and trial["campaign_window"] is None
    assert trial["attempt_window"] == selected["attempt_window"]
    assert trial["attempts"][1]["observed_tokens"] == 120
    assert not _case_review(report)["cases"][0]["attempts"]


def test_current_return_in_archive_does_not_change_selected_final(experiment):
    root, initial, _ = experiment
    first, other = [trial["id"] for trial in initial["trials"]]
    earlier, failed = finish(experiment, first, final=False, host_state="failed")
    operation(experiment, "retry", first)
    current, _ = finish(experiment, first, session_id="second-job")
    finish(experiment, other, factor=3)
    earlier.rename(root / "failed-return")
    shutil.copytree(current, earlier)

    report = operation(experiment, "report", None, "--case-trace")
    trial = _document(report)["trials"][0]
    archived, selected = trial["attempts"]
    assert archived["status"] == failed["status"] and archived["gaps"] == failed["gaps"]
    assert archived["campaign_ownership"] == "campaign_mismatch"
    assert not archived["reverification"]["verified"]
    assert archived["wall_seconds"] is None and archived["campaign_window"] is None
    assert archived["attempt_window"] == failed["attempt_window"]
    assert selected["campaign_ownership"] == "attempt" and selected["reverification"]["verified"]
    assert trial["attempt_accounting"]["failed_attempts"] == 1
    assert trial["eligible"] and trial["final"]["speedup"] == 2
    assert report["assessment"]["counts"]["eligible_pairs"] == 1
    case = _case_review(report)["cases"][0]
    history = case["extensions"]["comparison"]["attempts"]
    assert history[0]["campaign_ownership"] == "campaign_mismatch"
    assert [row["attempt_id"] for row in case["attempts"]] == [
        "attempt-2:round-1", "attempt-2:final",
    ]


def test_foreign_return_at_first_collection_is_retryable_without_host_window(experiment):
    root, initial, _ = experiment
    first = initial["trials"][0]["id"]
    earlier, _ = finish(experiment, first, host_state="failed", factor=9)
    operation(experiment, "retry", first)
    current, _ = finish(experiment, first, session_id="second-job", collect=False, window=False)
    current.rename(root / "held-back")
    shutil.copytree(earlier, current)

    result = operation(experiment, "collect", first)["trial"]
    assert result["attempt"] == 2 and result["status"] == "blocked"
    assert result["campaign_ownership"] == "campaign_mismatch"
    assert result["attempt_window"] is None and result["attempt_window_missing"]
    assert not result["eligible"] and not result["trace"] and result["final"] is None
    assert result["gaps"] == ["Returned campaign does not match this comparison attempt"]
    retried = operation(experiment, "retry", first)["trials"][0]
    assert retried["attempt"] == 3
    third, success = finish(experiment, first, session_id="third-job", factor=4, window=False)
    assert success["eligible"] and success["final"]["speedup"] == 4
    assert success["attempt"] == 3 and success["campaign_ownership"] == "attempt"
    assert json.loads((third / "plan.json").read_bytes())["condition"] != json.loads(
        (earlier / "plan.json").read_bytes())["condition"]


def test_separately_prepared_comparisons_cannot_exchange_returns(experiment):
    root, initial, capsys = experiment
    first = initial["trials"][0]["id"]
    second = root.parent / "another-comparison"
    assert main(["benchmarks", "compare", "--config", str(root.parent / "config.json"),
                 "--output", str(second)]) == 0
    other = second, json.loads(capsys.readouterr().out), capsys
    plans = [json.loads((path / "experiment.json").read_bytes()) for path in (root, second)]
    assert plans[0].pop("campaign_binding") != plans[1].pop("campaign_binding")
    assert plans[0] == plans[1]
    original, _ = finish(experiment, first, factor=9)
    current, _ = finish(other, first, session_id="other-session", collect=False)
    current.rename(second / "saved")
    shutil.copytree(original, current)
    trial = _document(operation(other, "report"))["trials"][0]
    assert trial["campaign_ownership"] == "campaign_mismatch"
    assert not trial["eligible"] and trial["final"] is None
    assert trial["attempts"][0]["reverification"] is None
    assert operation(other, "collect", first)["trial"]["campaign_ownership"] == "campaign_mismatch"


def test_intact_wrong_job_does_not_supply_retry_host_observations(experiment):
    root, initial, _ = experiment
    first = initial["trials"][0]["id"]
    finish(experiment, first, host_state="failed", token_coverage=True)
    operation(experiment, "retry", first)
    finish(experiment, first, session_id="retry", token_coverage=True)
    current = root / "jobs" / f"{first}-attempt-002"
    current.rename(root / "original-job")
    shutil.copytree(root / "jobs" / first, current)

    report = operation(experiment, "report", None, "--case-trace")
    trial = _document(report)["trials"][0]
    archived, retry = trial["attempts"]
    assert archived["reverification"]["verified"] and archived["observed_tokens"] == 120
    assert retry["eligible"] and not retry["reverification"]["verified"]
    assert retry["campaign_ownership"] == "request_mismatch"
    assert retry["native_session"] is retry["attempt_window"] is retry["observed_tokens"] is None
    assert trial["observed_settings"] is None and trial["final"] is None
    assert not _case_review(report)["cases"][0]["attempts"]


@pytest.mark.parametrize("field, value", [
    ("attempt", True), ("attempt", 2), ("comparison", "other"), ("trial", "other"),
])
def test_native_request_must_identify_the_expected_attempt(experiment, field, value):
    root, initial, _ = experiment
    first = initial["trials"][0]["id"]
    operation(experiment, "dispatch", first)
    job = root / "jobs" / first
    request = json.loads((job / "request.json").read_bytes())
    request["task_reference"][field] = value
    state = json.loads((job / "state.json").read_bytes())
    state["request_digest"] = compare.digest(request)
    compare.atomic_write_json(job / "request.json", request)
    compare.atomic_write_json(job / "state.json", state)

    with pytest.raises(ValueError, match="does not belong"):
        compare.dispatch(root, first)
    with pytest.raises(ValueError, match="does not belong"):
        compare.collect(root, first)
    assert operation(experiment, "status")["trials"][0]["state"] == "blocked"
    report = operation(experiment, "report", None, "--case-trace")
    trial = _document(report)["trials"][0]
    assert trial["campaign_ownership"] == "request_mismatch"
    assert trial["attempts"][0]["native_session"] is None
    assert trial["observed_settings"] is None and trial["attempt_window"] is None
    case = _case_review(report)["cases"][0]
    history = case["extensions"]["comparison"]["attempts"]
    assert history[0]["campaign_ownership"] == "request_mismatch"


@pytest.mark.parametrize("binding", [None, False, "", "attempt-v1:", "attempt-v2:" + "a" * 32])
def test_unknown_binding_cannot_fall_back_to_trial_only(experiment, binding):
    root, initial, _ = experiment
    _replace_plan_field(root, "campaign_binding", {"campaign_binding": binding})
    with pytest.raises(ValueError, match="Unsupported comparison campaign binding"):
        compare.dispatch(root, initial["trials"][0]["id"])
    assert not (root / "jobs").exists()


def test_historical_comparison_replays_trial_only_condition_on_retry(experiment):
    root, initial, _ = experiment
    first = initial["trials"][0]["id"]
    _replace_plan_field(root, "campaign_binding", {})
    original = (root / "experiment.json").read_bytes()
    earlier, _ = finish(experiment, first, host_state="failed")
    operation(experiment, "retry", first)
    current, result = finish(experiment, first, session_id="second-job")
    for campaign in (earlier, current):
        assert json.loads((campaign / "plan.json").read_bytes())["condition"] == first
    assert result["eligible"] and result["campaign_ownership"] == "legacy_trial_only"
    report = operation(experiment, "report", None, "--case-trace")
    case = _case_review(report)["cases"][0]
    history = case["extensions"]["comparison"]["attempts"]
    assert len(history) == 2 and all(row["campaign_ownership"] == "legacy_trial_only"
                                     for row in history)
    assert (root / "experiment.json").read_bytes() == original


def test_arm_without_retry_has_one_attempt_and_equal_walls(experiment):
    on, _ = [trial["id"] for trial in experiment[1]["trials"]]
    finish(experiment, on, token_coverage=True)
    document = _document(operation(experiment, "report"))
    completed, pending = (trial["attempt_accounting"] for trial in document["trials"])
    assert completed["attempts"] == 1 and completed["failed_attempts"] == 0
    assert completed["statuses"] == [{"attempt": 1, "status": "completed", "eligible": True,
                                      "reverified": True}]
    assert completed["success_wall_seconds"] == document["trials"][0]["metrics"]["wall_seconds"]
    # The attempt's own native session window, not the campaign window.
    window = document["trials"][0]["attempts"][0]["attempt_window"]
    assert completed["total_wall_seconds"] == window["ended_at"] - window["started_at"]
    assert completed["total_wall_seconds"] >= completed["success_wall_seconds"]
    assert completed["tokens"] == 120 and completed["token_coverage"] == "complete"
    # An arm that has not run yet is neither a failure nor a measured cost.
    assert pending["attempts"] == 1 and pending["failed_attempts"] == 0
    assert pending["success_wall_seconds"] is None and pending["total_wall_seconds"] is None
    assert pending["missing_reasons"]["total_wall_seconds"] == [
        "attempt 1: native_execution_not_terminated"]
    assert pending["tokens"] is None and pending["token_coverage"] == "unknown"


def test_missing_attempt_export_keeps_arm_tokens_unknown(experiment):
    root, initial, _ = experiment
    on = initial["trials"][0]["id"]
    finish(experiment, on, final=False, usage=False, host_state="failed")
    operation(experiment, "retry", on)
    finish(experiment, on, session_id=on + "-attempt-2", token_coverage=True)
    report = operation(experiment, "report")
    arm = _document(report)["trials"][0]
    accounting = arm["attempt_accounting"]
    assert [item["tokens"] for item in arm["attempts"]] == [None, 120]
    assert accounting["tokens"] is None and accounting["observed_tokens"] == 120
    assert accounting["token_coverage"] == "partial"
    assert accounting["missing_reasons"]["tokens"] == [
        "attempt 1: complete_session_usage_unavailable"]
    # The selected attempt's own export is unchanged by the earlier missing one.
    assert arm["metrics"]["tokens"] == 120
    markdown = Path(report["reports"]["markdown"]).read_text(encoding="utf-8")
    row = next(line for line in markdown.splitlines() if "1: blocked; 2: completed" in line)
    assert row.endswith("| unknown | partial | tokens: attempt 1: "
                        "complete\\_session\\_usage\\_unavailable |")


def test_retry_rejects_reused_sessions_concurrency_and_changed_archives(experiment, capsys):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    operation(experiment, "dispatch", off)
    with pytest.raises(ValueError, match=f"Collect active trial {off}"):
        compare.retry(root, on)
    operation(experiment, "retry", on, "--parallel")
    assert operation(experiment, "dispatch", on)["may_create"]
    receipt = root / "retry-receipt.json"
    receipt.write_text('{"synthetic_host_creation":true}', encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        operation(experiment, "bind", on, "--host", "synthetic", "--session-id", on,
                  "--receipt", str(receipt))
    assert error.value.code == 2
    assert f"already bound to trial {on} attempt 1" in capsys.readouterr().err
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    archived = root / state["attempts"][on][0]["collection"]["path"]
    archived.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Retained comparison collection changed"):
        compare.report(root)


def _export_allocations(experiment, trial, *spans, **overrides):
    root, _, _ = experiment
    trials = operation(experiment, "status")["trials"]
    job = Path(next(row["job"] for row in trials if row["id"] == trial))
    state = json.loads((job / "state.json").read_bytes())
    data = json.loads((job / state["last_observation"]["path"]).read_bytes())
    data["benchmark_device_allocations"] = {
        "trial_id": trial, "session_id": data["session_id"], "scope": "trial_agent_session",
        "unit": "seconds", "complete": True, "intervals": [
            {"device": device, "started_at": start, "ended_at": end}
            for device, start, end in spans], **overrides}
    receipt = root / "allocation-export.json"
    receipt.write_text(json.dumps(data), encoding="utf-8")
    operation(experiment, "record", trial, "--observation", str(receipt))
    return receipt


def test_device_accounting_rereads_terminal_exports_without_changing_assessment(experiment):
    on, off = [trial["id"] for trial in experiment[1]["trials"]]
    fail_before_campaign(experiment, on, session_id=on, window=(0, 4))
    _export_allocations(experiment, on, ("alias-A", 0, 3), ("alias-B", 0, 4), ("alias-A", 2, 4))
    operation(experiment, "retry", on)
    finish(experiment, on, session_id=on + "-retry", window={"started_at": 5})
    finish(experiment, off)
    before = operation(experiment, "report")
    partial = _document(before)["trials"][0]["attempt_accounting"]
    assert partial["device_seconds"] is None and partial["observed_device_seconds"] == 8
    assert partial["device_coverage"] == "partial"
    assert partial["missing_reasons"]["device_seconds"] == [
        "attempt 2: device_allocations_not_exported"]

    receipt = _export_allocations(experiment, on, ("alias-A", 5, 11))
    after = operation(experiment, "report")
    assert after["assessment"] == before["assessment"]
    assert after["benchmark_metrics"] == before["benchmark_metrics"]
    arm, other = _document(after)["trials"]
    accounting = arm["attempt_accounting"]
    assert [row["device_seconds"] for row in arm["attempts"]] == [8, 6]
    assert accounting["device_seconds"] == accounting["observed_device_seconds"] == 14
    assert accounting["device_coverage"] == "complete"
    assert other["attempt_accounting"]["device_coverage"] == "unknown"
    assert other["attempt_accounting"]["observed_device_seconds"] is None
    for key in ("total_wall_seconds", "success_wall_seconds", "tokens", "failed_attempts"):
        assert accounting[key] == partial[key]
    for kind, path in after["reports"].items():
        text = Path(path).read_text(encoding="utf-8")
        assert "alias-A" not in text and "alias-B" not in text
        if kind != "json":
            assert "Allocated device-seconds" in text and "1: 8; 2: 6" in text
    data = json.loads(receipt.read_bytes())
    del data["benchmark_device_allocations"]
    receipt.write_text(json.dumps(data), encoding="utf-8")
    operation(experiment, "record", on, "--observation", str(receipt))
    assert _document(operation(experiment, "report"))["trials"][0]["attempt_accounting"] == partial
    # No stale allocation may survive a failed re-read of the archived runtime.
    root, initial, _ = experiment
    runtime = root / initial["trials"][0]["workspace"] / "runtime"
    shutil.rmtree(runtime)
    stale = _document(operation(experiment, "report"))["trials"][0]["attempt_accounting"]
    assert stale["observed_device_seconds"] is None
    assert stale["missing_reasons"]["device_seconds"][0] == (
        "attempt 1: frozen_runtime_not_verifiable")


def test_allocation_export_must_match_job_and_fit_observation(experiment):
    on = experiment[1]["trials"][0]["id"]
    finish(experiment, on, token_coverage=True)
    for mismatch in ({"session_id": "other"}, {"trial_id": "other"}, {"scope": "round"}):
        _export_allocations(experiment, on, **mismatch)
        row = _document(operation(experiment, "report"))["trials"][0]["attempts"][0]
        assert row["device_seconds"] is None
        assert row["device_seconds_missing"] == "device_allocations_unbound"
    before = operation(experiment, "report")
    _export_allocations(experiment, on, *[("alias", 0, 1)] * 4097)
    bounded = operation(experiment, "report")
    assert bounded["assessment"] == before["assessment"]
    row = _document(bounded)["trials"][0]["attempts"][0]
    assert row["device_seconds"] is None and row["device_seconds_missing"] == (
        "device_allocations_too_large")
    receipt = _export_allocations(experiment, on)
    arm = _document(operation(experiment, "report"))["trials"][0]
    assert arm["attempt_accounting"]["device_seconds"] == 0
    assert arm["attempt_accounting"]["device_coverage"] == "complete"
    # Exercise the caller's omission rule just below and just above the receipt limit.
    data = json.loads(receipt.read_bytes())
    limit = 2 * 1024 * 1024
    data["native_receipt"]["padding"] = ""
    data["native_receipt"]["padding"] = "x" * (limit - 1 - len(json.dumps(data).encode()))
    receipt.write_bytes(json.dumps(data).encode())
    assert receipt.stat().st_size == limit - 1
    operation(experiment, "record", on, "--observation", str(receipt))
    before = operation(experiment, "report")
    data["native_receipt"]["padding"] += "xx"
    assert len(json.dumps(data).encode()) == limit + 1
    del data["benchmark_device_allocations"]
    receipt.write_bytes(json.dumps(data).encode())
    operation(experiment, "record", on, "--observation", str(receipt))
    after = operation(experiment, "report")
    assert after["assessment"] == before["assessment"]
    assert after["benchmark_metrics"] == before["benchmark_metrics"]
    old, new = [_document(r)["trials"][0]["attempt_accounting"] for r in (before, after)]
    for key in ("tokens", "total_wall_seconds", "success_wall_seconds"):
        assert old[key] == new[key] is not None
    assert old["device_seconds"] == 0 and new["device_seconds"] is None
    assert new["missing_reasons"]["device_seconds"] == [
        "attempt 1: device_allocations_not_exported"]


def fail_before_campaign(experiment, trial, *, session_id, window=None):
    """A terminal native failure that never created a campaign, with its exported window."""
    root, _, _ = experiment
    opened = time.time()
    operation(experiment, "dispatch", trial)
    receipt = root / (trial + "-early-receipt.json")
    receipt.write_text('{"synthetic_host_creation":true}', encoding="utf-8")
    operation(experiment, "bind", trial, "--host", "synthetic", "--session-id", session_id,
              "--receipt", str(receipt))
    receipt.write_text(json.dumps({
        "host": "synthetic", "host_id": None, "session_id": session_id, "state": "failed",
        "native_receipt": {"synthetic_host_terminal": True},
        "usage_scope": "session_total", "usage": {"input_tokens": 30, "output_tokens": 5},
        "native_session_window": {"session_id": session_id,
                                  "started_at": window[0] if window else opened,
                                  "ended_at": window[1] if window else time.time()}}),
        encoding="utf-8")
    operation(experiment, "record", trial, "--observation", str(receipt))
    return operation(experiment, "collect", trial)["trial"]


@pytest.mark.parametrize("damage", ["missing-job", "changed-job"])
def test_unreadable_retained_attempt_keeps_recorded_failure(experiment, damage):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    early = fail_before_campaign(experiment, on, session_id=on)
    _export_allocations(experiment, on)
    # No campaign: the failure, its tokens and its own session interval are still recorded.
    assert early["status"] == "failed" and early["campaign_window"] is None
    assert early["attempt_tokens"] is None and early["attempt_window"] is not None
    assert early["usage"]["host_session_tokens"]["observed_tokens"] == 35
    operation(experiment, "retry", on)
    finish(experiment, on, session_id=on + "-attempt-2", token_coverage=True)
    finish(experiment, off, factor=1.5)
    before = operation(experiment, "report")
    arm = _document(before)["trials"][0]
    assert arm["attempt_accounting"]["failed_attempts"] == 1
    first = arm["attempts"][0]
    assert first["reverification"] == {"verified": True, "status": "failed", "eligible": False,
                                       "added_gaps": []}
    assert arm["attempt_accounting"]["total_wall_seconds"] == (
        arm["attempts"][1]["attempt_window"]["ended_at"] - early["attempt_window"]["started_at"])
    assert first["device_seconds"] == 0
    assert arm["attempt_accounting"]["tokens"] is None
    assert arm["attempt_accounting"]["observed_tokens"] == 155

    job = root / "jobs" / on
    if damage == "missing-job":
        shutil.rmtree(job)
        error = "FileNotFoundError"
    else:
        request = json.loads((job / "request.json").read_text(encoding="utf-8"))
        request["title"] = "changed"
        (job / "request.json").write_text(json.dumps(request), encoding="utf-8")
        error = "ValueError"
    after = operation(experiment, "report")
    arm = _document(after)["trials"][0]
    first, accounting = arm["attempts"][0], arm["attempt_accounting"]
    # The recorded failure and its classification survive; the re-read is shown separately.
    assert (first["status"], first["eligible"], first["gaps"]) == (
        "failed", False, early["gaps"])
    assert first["reverification"] == {
        "verified": False, "status": "blocked", "eligible": False,
        "added_gaps": [f"Native job evidence could not be verified ({error})"]}
    assert accounting["failed_attempts"] == 1
    assert accounting["statuses"][0] == {"attempt": 1, "status": "failed", "eligible": False,
                                         "reverified": False}
    # Unverifiable cost is unknown with a reason, never a stale value or zero.
    assert first["device_seconds"] is None
    assert first["device_seconds_missing"] == "native_job_evidence_not_verifiable"
    assert first["tokens"] is None and first["attempt_window"] is None
    assert accounting["total_wall_seconds"] is None
    assert accounting["missing_reasons"]["total_wall_seconds"] == [
        "attempt 1: native_job_evidence_not_verifiable"]
    assert accounting["tokens"] is None and accounting["token_coverage"] == "partial"
    assert accounting["success_wall_seconds"] == arm["metrics"]["wall_seconds"]
    # History neither changes nor clears the selected attempt's verdict.
    assert after["assessment"] == before["assessment"]
    assert after["assessment"]["counts"]["eligible_pairs"] == 1
    status = operation(experiment, "status")
    assert status["trials"][0]["previous_attempts"][0]["status"] == "failed"
    html = Path(after["reports"]["html"]).read_text(encoding="utf-8")
    assert "1: failed (current evidence not re-verified); 2: completed" in html
    assert "total wall: attempt 1: native_job_evidence_not_verifiable" in html
    assert "re-read status: blocked" in html


@pytest.mark.parametrize(("damage", "reason"), [("missing", "missing"),
                                                ("changed", "changed")])
@pytest.mark.parametrize("legacy", [False, True], ids=["marked", "unmarked"])
def test_unverifiable_archived_runtime_is_that_attempts_gap(experiment, damage, reason, legacy):
    root, initial, _ = experiment
    if legacy:
        _freeze_token_rule(root, {})
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed", collect=False)
    failed = operation(experiment, "collect", on)["trial"]
    assert failed["status"] == "blocked"
    assert failed["benchmark_metrics"]["token_usage"]["observed_tokens"] == 120
    if legacy:
        assert failed["attempt_tokens"] == 120 and "host_session_tokens" not in failed["usage"]
    else:
        assert failed["attempt_tokens"] is None
        assert failed["usage"]["host_session_tokens"]["observed_tokens"] == 120
    operation(experiment, "retry", on)
    finish(experiment, on, session_id=on + "-attempt-2", token_coverage=True)
    finish(experiment, off, factor=1.5)
    before = operation(experiment, "report")

    runtime = root / initial["trials"][0]["workspace"] / "runtime/inferrsi"
    if damage == "missing":
        shutil.rmtree(runtime)
    else:
        (runtime / "injected.py").write_text("CHANGED = True\n", encoding="utf-8")
    # Only the old copy is affected: every operation still loads.
    status = operation(experiment, "status")
    assert status["trials"][0]["previous_attempts"][0]["status"] == "blocked"
    after = operation(experiment, "report")
    arm = _document(after)["trials"][0]
    first, accounting = arm["attempts"][0], arm["attempt_accounting"]
    # The digest-checked record stays the history; the runtime is a gap of the re-read.
    assert (first["status"], first["eligible"], first["gaps"]) == (
        "blocked", False, failed["gaps"])
    assert first["reverification"] == {
        "verified": False, "status": "blocked", "eligible": False,
        "added_gaps": [f"Frozen runtime copy could not be verified ({reason})"]}
    assert accounting["failed_attempts"] == 1
    assert accounting["statuses"][0] == {"attempt": 1, "status": "blocked", "eligible": False,
                                         "reverified": False}
    # Its cost is unknown with a reason, never the recorded value.
    assert first["tokens"] is None and first["wall_seconds"] is None
    assert first["observed_tokens"] is None and first["token_coverage"] == "unknown"
    assert first["tokens_missing"] == "frozen_runtime_not_verifiable"
    assert accounting["missing_reasons"]["tokens"] == [
        "attempt 1: frozen_runtime_not_verifiable"]
    plan, _ = compare._load(root)
    _, reread, _ = compare._reverify(root, plan, compare._select(plan, on), 1,
                                      collected=True, archived=True)
    assert "host_session_tokens" not in reread["usage"]
    usage = reread["benchmark_metrics"]["token_usage"]
    assert usage["observed_tokens"] is usage["total_tokens"] is None
    assert usage["missing_reason"] == first["tokens_missing"]
    assert first["attempt_window"] is None and first["campaign_window"] is None
    assert first["device_seconds"] is None
    assert first["device_seconds_missing"] == "frozen_runtime_not_verifiable"
    assert accounting["total_wall_seconds"] is None
    assert accounting["missing_reasons"]["total_wall_seconds"] == [
        "attempt 1: frozen_runtime_not_verifiable"]
    assert accounting["tokens"] is None and accounting["observed_tokens"] == 120
    # The selected attempt is still verified live and decides the unchanged verdict.
    assert arm["attempts"][1]["reverification"]["verified"] is True
    assert arm["eligible"] and accounting["success_wall_seconds"] == arm["metrics"]["wall_seconds"]
    assert after["assessment"] == before["assessment"]
    assert after["assessment"]["counts"]["eligible_pairs"] == 1
    html = Path(after["reports"]["html"]).read_text(encoding="utf-8")
    assert "1: blocked (current evidence not re-verified); 2: completed" in html
    assert "total wall: attempt 1: frozen_runtime_not_verifiable" in html
    # The current attempt's runtime is still checked strictly.
    shutil.rmtree(root / (initial["trials"][0]["workspace"] + "-attempt-002") / "runtime")
    with pytest.raises(ValueError, match="runtime changed"):
        compare.report(root)


def test_retry_copies_the_verified_current_runtime(experiment):
    root, initial, _ = experiment
    on = initial["trials"][0]["id"]
    workspace = initial["trials"][0]["workspace"]
    finish(experiment, on, final=False, host_state="failed")
    operation(experiment, "retry", on)
    finish(experiment, on, final=False, host_state="failed", session_id=on + "-attempt-2")
    shutil.rmtree(root / workspace / "runtime")
    row = operation(experiment, "retry", on)["trials"][0]
    assert row["attempt"] == 3 and row["workspace"] == workspace + "-attempt-003"
    assert (root / row["workspace"] / "runtime/inferrsi/knowledge/data").is_dir()


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_damaged_older_collection_stops_retry_before_any_side_effect(experiment, damage):
    root, initial, _ = experiment
    on = initial["trials"][0]["id"]
    workspace = initial["trials"][0]["workspace"]
    finish(experiment, on, final=False, host_state="failed")
    operation(experiment, "retry", on)
    finish(experiment, on, final=False, host_state="failed", session_id=on + "-attempt-2")
    state_bytes = (root / "state.json").read_bytes()
    state = json.loads(state_bytes)
    archived = root / state["attempts"][on][0]["collection"]["path"]
    if damage == "changed":
        archived.write_text("{}", encoding="utf-8")
    else:
        archived.unlink()
    # The current (attempt 2) collection still verifies; the older record does not.
    with pytest.raises(ValueError, match="Retained comparison collection changed"):
        compare.retry(root, on)
    # No new workspace is published and the attempt state does not advance.
    assert not (root / (workspace + "-attempt-003")).exists()
    assert not any(path.name.startswith(".retry-") for path in root.iterdir())
    assert (root / "state.json").read_bytes() == state_bytes
    with pytest.raises(ValueError, match="Retained comparison collection changed"):
        compare.status(root)


@pytest.mark.parametrize("record", ["current", "archived"])
def test_damaged_collection_stops_parallel_dispatch(experiment, record):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    if record == "archived":
        operation(experiment, "retry", on)
    state_bytes = (root / "state.json").read_bytes()
    state = json.loads(state_bytes)
    reference = (state["attempts"][on][0]["collection"] if record == "archived"
                 else state["collections"][on])
    (root / reference["path"]).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Retained comparison collection changed"):
        compare.dispatch(root, off, parallel=True)
    assert not (root / "jobs" / off).exists()
    assert (root / "state.json").read_bytes() == state_bytes


def test_collected_selected_attempt_cannot_pass_from_its_record(experiment):
    root, initial, _ = experiment
    on = initial["trials"][0]["id"]
    _, collected = finish(experiment, on)
    assert collected["eligible"]
    shutil.rmtree(root / "jobs" / on)
    report = operation(experiment, "report")
    arm = _document(report)["trials"][0]
    # A lost job is unverifiable, not "pending", and the record cannot keep it eligible.
    assert arm["status"] == "blocked" and not arm["eligible"]
    assert arm["gaps"] == ["Native job evidence could not be verified (FileNotFoundError)"]
    assert report["assessment"]["counts"]["eligible_trials"] == 0
    row, accounting = arm["attempts"][0], arm["attempt_accounting"]
    # The recorded success stays a recorded success; only the current re-read fails.
    assert (row["status"], row["eligible"], row["gaps"]) == ("completed", True, [])
    assert row["reverification"] == {
        "verified": False, "status": "blocked", "eligible": False,
        "added_gaps": ["Native job evidence could not be verified (FileNotFoundError)"]}
    # It never ran unsuccessfully, so it is not a historical failure.
    assert accounting["failed_attempts"] == 0
    assert accounting["statuses"] == [{"attempt": 1, "status": "completed", "eligible": True,
                                       "reverified": False}]
    # Current evidence still withholds the successful campaign wall.
    assert accounting["success_wall_seconds"] is None
    assert accounting["missing_reasons"]["success_wall_seconds"] == [
        "selected_attempt_not_reverified_as_completed"]
    html = Path(report["reports"]["html"]).read_text(encoding="utf-8")
    assert ("<td>1</td><td>0</td><td>1: completed (current evidence not re-verified)</td>"
            in html)


def test_repeated_collect_keeps_first_record_and_refuses_retry(experiment):
    root, initial, _ = experiment
    on = initial["trials"][0]["id"]
    campaign, collected = finish(experiment, on)
    assert collected["status"] == "completed" and collected["eligible"]
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    pointer = state["collections"][on]
    snapshots = sorted(path.name for path in (root / "collections").iterdir())
    # Campaign evidence is lost while the native job still records a terminal session.
    shutil.rmtree(campaign)
    state = manager.agent_session_status(root / "jobs" / on)["state"]
    assert state in manager.AGENT_TERMINAL_STATES
    again = operation(experiment, "collect", on)
    # The first record is returned; no snapshot is written and the pointer is unchanged.
    assert again["already_collected"] is True and again["trial"] == collected
    assert again["collection"] == pointer
    assert sorted(path.name for path in (root / "collections").iterdir()) == snapshots
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    assert state["collections"][on] == pointer
    with pytest.raises(ValueError, match="eligible completed"):
        compare.retry(root, on)
    report = operation(experiment, "report", None, "--case-trace")
    arm = _document(report)["trials"][0]
    # The verdict reads live evidence, which no longer verifies.
    assert arm["status"] == "blocked" and not arm["eligible"]
    case = _case_review(report)["cases"][0]
    assert case["attempts"] == [] and arm["final"] is None
    assert case["extensions"]["comparison"]["attempts"][0]["campaign_ownership"] is None
    assert arm["campaign_ownership"] is None
    assert arm["attempt_window"] == collected["attempt_window"]
    assert "Campaign evidence was not returned" in arm["gaps"]
    assert report["assessment"]["counts"]["eligible_trials"] == 0
    row, accounting = arm["attempts"][0], arm["attempt_accounting"]
    # History keeps the first record: a recorded success, never a failure.
    assert (row["status"], row["eligible"], row["gaps"]) == ("completed", True, [])
    assert row["reverification"]["verified"] is False
    assert row["reverification"]["status"] == "blocked"
    assert "Campaign evidence was not returned" in row["reverification"]["added_gaps"]
    assert accounting["attempts"] == 1 and accounting["failed_attempts"] == 0
    assert accounting["success_wall_seconds"] is None
    # A tampered first record is refused rather than replaced by a new collection.
    (root / pointer["path"]).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Retained comparison collection changed"):
        compare.collect(root, on)


@pytest.mark.parametrize(("window", "reason"), [
    (False, "native_session_window_not_exported"),
    ({"session_id": "another-session"}, "native_session_window_invalid"),
    ({"started_at": 2.0, "ended_at": 1.0}, "native_session_window_invalid"),
    ({"started_at": 0.0, "ended_at": 1.0}, "native_session_window_excludes_campaign"),
])
def test_attempt_time_requires_a_bound_session_window(experiment, window, reason):
    on = experiment[1]["trials"][0]["id"]
    _, collected = finish(experiment, on, window=window)
    assert collected["eligible"] and collected["campaign_window"]["started_at"] is not None
    assert collected["attempt_window"] is None
    assert collected["attempt_window_missing"] == reason
    _export_allocations(experiment, on)
    accounting = _document(operation(experiment, "report"))["trials"][0]["attempt_accounting"]
    assert accounting["device_seconds"] is None
    assert accounting["missing_reasons"]["device_seconds"] == [f"attempt 1: {reason}"]
    # The campaign window never substitutes; the campaign's own wall is still kept.
    assert accounting["total_wall_seconds"] is None
    assert accounting["missing_reasons"]["total_wall_seconds"] == [f"attempt 1: {reason}"]
    assert accounting["success_wall_seconds"] is not None


def test_uncreated_native_session_has_no_attempt_time(experiment):
    root, initial, _ = experiment
    on = initial["trials"][0]["id"]
    operation(experiment, "dispatch", on)
    receipt = root / "not-created.json"
    receipt.write_text(json.dumps({
        "host": "synthetic", "host_id": None, "session_id": None, "state": "failed",
        "creation_outcome": "not_created", "native_receipt": {"synthetic": True}}),
        encoding="utf-8")
    operation(experiment, "record", on, "--observation", str(receipt))
    collected = operation(experiment, "collect", on)["trial"]
    assert collected["status"] == "failed"
    assert collected["attempt_window_missing"] == "native_session_not_created"


def _rewrite_state(root, change):
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    change(state)
    (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
    return (root / "state.json").read_bytes()


def _refused_everywhere(root, on, off, match):
    """Every entry point refuses at load: no job, report, retry workspace or state change."""
    state_bytes = (root / "state.json").read_bytes()
    tree = sorted(path.relative_to(root) for path in root.rglob("*"))
    for call in (compare.status, compare.report, lambda path: compare.collect(path, on),
                 lambda path: compare.retry(path, on, parallel=True),
                 lambda path: compare.dispatch(path, off, parallel=True)):
        with pytest.raises(ValueError, match=match):
            call(root)
    assert sorted(path.relative_to(root) for path in root.rglob("*")) == tree
    assert (root / "state.json").read_bytes() == state_bytes


@pytest.mark.parametrize("record", ["current", "archived"])
@pytest.mark.parametrize("target", ["experiment-root", "parent", "nested-parent", "absolute"])
def test_collection_reference_outside_collections_is_refused_before_reading(
        experiment, monkeypatch, record, target):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    if record == "archived":
        operation(experiment, "retry", on)
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    reference = (state["attempts"][on][0]["collection"] if record == "archived"
                 else state["collections"][on])
    # An exact copy outside collections/: its digest and trial id both still match.
    outside = (root.parent if target == "parent" else root) / "outside.json"
    shutil.copyfile(root / reference["path"], outside)
    path = {"experiment-root": "outside.json", "parent": "../outside.json",
            "nested-parent": "collections/../outside.json", "absolute": str(outside)}[target]

    def point(state):
        (state["attempts"][on][0]["collection"] if record == "archived"
         else state["collections"][on])["path"] = path

    _rewrite_state(root, point)
    touched = []
    io_path, digest = compare._io_path, compare.sha256
    monkeypatch.setattr(compare, "_io_path", lambda value: (
        touched.append(os.path.normpath(Path(value).absolute())), io_path(value))[1])
    monkeypatch.setattr(compare, "sha256", lambda value: (
        touched.append(os.path.normpath(Path(value).absolute())), digest(value))[1])
    _refused_everywhere(root, on, off, "Malformed comparison")
    # The shape is refused first: the foreign file is never opened or hashed.
    assert os.path.normpath(outside) not in touched


def test_linked_collection_record_is_refused(experiment):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    reference = json.loads((root / "state.json").read_text(encoding="utf-8"))[
        "collections"][on]
    outside = root.parent / "outside.json"
    shutil.copyfile(root / reference["path"], outside)
    link = root / "collections" / "linked.json"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symbolic links are unavailable on this host")
    _rewrite_state(root, lambda state: state["collections"][on].update(
        path="collections/linked.json"))
    # Same bytes through a link are not this experiment's own regular record.
    _refused_everywhere(root, on, off, "Retained comparison collection changed")


@pytest.mark.parametrize("exchange", ["current", "archived", "shared"])
def test_exchanged_valid_collection_references_are_refused(experiment, exchange):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    if exchange == "archived":
        operation(experiment, "retry", on)
        finish(experiment, on, session_id=on + "-attempt-2")
    finish(experiment, off, factor=1.5)
    original = (root / "state.json").read_bytes()

    def swap(state):
        theirs = state["collections"][off]
        if exchange == "current":
            state["collections"][on], state["collections"][off] = theirs, state["collections"][on]
        elif exchange == "archived":
            ours = state["attempts"][on][0]["collection"]
            state["attempts"][on][0]["collection"] = {
                "path": theirs["path"], "sha256": theirs["sha256"]}
            state["collections"][off] = {**ours, "attempt": 1}
        else:
            state["collections"][off] = {**state["collections"][on], "attempt": 1}

    _rewrite_state(root, swap)
    # Every referenced file still matches its digest; only its owning trial differs.
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    references = list(state["collections"].values()) + [
        entry["collection"] for entry in state.get("attempts", {}).get(on, [])]
    assert all(compare.sha256(root / item["path"]) == item["sha256"] for item in references)
    match = ("Malformed comparison collections" if exchange == "shared"
             else "Retained comparison collection belongs to another trial")
    _refused_everywhere(root, on, off, match)
    # Restoring the owners' own references loads again with the recorded history.
    (root / "state.json").write_bytes(original)
    rows = operation(experiment, "status")["trials"]
    assert [row["host"]["state"] for row in rows][1] == "completed"


def _rewrite_record(root, reference, change):
    """Edit a retained record and re-seal its digest in the reference."""
    path = root / reference["path"]
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(json.dumps(record), encoding="utf-8")
    reference["sha256"] = compare.sha256(path)


def test_exchanged_attempt_records_within_one_trial_are_refused(experiment):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    operation(experiment, "retry", on)
    finish(experiment, on, session_id=on + "-attempt-2")
    finish(experiment, off, factor=1.5)
    original = (root / "state.json").read_bytes()
    state = json.loads(original)
    # Each attempt's own record names its attempt and its trial.
    assert [json.loads((root / item["path"]).read_text(encoding="utf-8"))["attempt"]
            for item in (state["attempts"][on][0]["collection"], state["collections"][on])
            ] == [1, 2]

    def swap(state):
        old, new = state["attempts"][on][0]["collection"], state["collections"][on]
        state["attempts"][on][0]["collection"] = {"path": new["path"], "sha256": new["sha256"]}
        state["collections"][on] = {**old, "attempt": new["attempt"]}

    _rewrite_state(root, swap)
    # Both records are intact and belong to this trial; only their attempts are exchanged.
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    references = [state["attempts"][on][0]["collection"], state["collections"][on]]
    assert all(compare.sha256(root / item["path"]) == item["sha256"] for item in references)
    _refused_everywhere(root, on, off, "Retained comparison collection belongs to another attempt")
    # Restoring each attempt's own reference loads again and keeps both outcomes apart.
    (root / "state.json").write_bytes(original)
    rows = operation(experiment, "status")["trials"]
    assert [item["status"] for item in rows[0]["previous_attempts"]] == ["blocked"]


def test_retained_record_must_name_the_attempt_it_stands_for(experiment):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    reference = state["collections"][on]
    # A record that claims another attempt than the one its reference stands for is refused.
    _rewrite_record(root, reference, lambda record: record.update(attempt=2))
    _rewrite_state(root, lambda saved: saved["collections"].update({on: reference}))
    _refused_everywhere(root, on, off, "Retained comparison collection belongs to another attempt")
    _rewrite_record(root, reference, lambda record: record.update(attempt="1"))
    _rewrite_state(root, lambda saved: saved["collections"].update({on: reference}))
    _refused_everywhere(root, on, off, "Retained comparison collection belongs to another attempt")


def test_record_collected_before_retries_existed_is_attempt_one_only(experiment):
    root, initial, _ = experiment
    on, off = [trial["id"] for trial in initial["trials"]]
    finish(experiment, on, final=False, host_state="failed")
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    reference = state["collections"][on]
    # Records and references written before retries carry no attempt number.
    _rewrite_record(root, reference, lambda record: record.pop("attempt"))
    reference.pop("attempt")
    _rewrite_state(root, lambda saved: saved["collections"].update({on: reference}))
    operation(experiment, "status")
    operation(experiment, "retry", on)
    finish(experiment, on, session_id=on + "-attempt-2")
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    assert state["attempts"][on][0]["collection"]["path"] == reference["path"]
    document = _document(operation(experiment, "report"))
    assert [item["status"] for item in document["trials"][0]["attempts"]] == [
        "blocked", "completed"]
    # The same unnumbered record cannot stand for the later attempt.
    current = state["collections"][on]
    assert current["attempt"] == 2
    _rewrite_record(root, current, lambda record: record.pop("attempt"))
    _rewrite_state(root, lambda saved: saved["collections"].update({on: current}))
    _refused_everywhere(root, on, off, "Retained comparison collection belongs to another attempt")


def test_retained_record_limit_applies_to_bytes_read(experiment, monkeypatch):
    root, initial, _ = experiment
    on = initial["trials"][0]["id"]
    (root / "collections").mkdir(exist_ok=True)
    big = root / "collections" / "big.json"
    big.write_bytes(b" " * (2 * 1024 * 1024 + 1))
    reference = {"path": "collections/big.json", "sha256": compare.sha256(big)}
    with pytest.raises(ValueError, match="exceeds 2 MiB"):
        compare._retained(root, reference, on, 1)
    # A file that grew after it was inspected is still bounded by what is read.
    real = os.fstat

    def understated(descriptor):
        info = real(descriptor)
        return os.stat_result((*tuple(info)[:6], 0, *tuple(info)[7:]))

    monkeypatch.setattr(os, "fstat", understated)
    with pytest.raises(ValueError, match="exceeds 2 MiB"):
        compare._retained(root, reference, on, 1)


def _optimizer_pair(experiment, *extras):
    root, _, capsys = experiment
    output = root.parent / "pair"
    assert main(["benchmarks", "compare", "--focus", "inferrsi",
                 "--config", str(root.parent / "config.json"), "--output", str(output),
                 *extras]) == 0
    return output, json.loads(capsys.readouterr().out), capsys


def _plain_job(pair, trial, *, parallel=False):
    root, _, _ = pair
    dispatched = operation(pair, "dispatch", trial, *(["--parallel"] if parallel else []))
    handoff = dispatched["handoff"]
    assert handoff["context_mode"] == "fresh"
    assert "session start" not in handoff["prompt"] and "diagnose" not in handoff["prompt"]
    agent = Path(handoff["workspace"])
    assert {f.name for f in agent.iterdir()} == {"baseline.py", "TASK.md", "candidate.py"}
    assert not (agent.parent / "runtime/inferrsi/knowledge/data").exists()
    assert (agent / "baseline.py").read_bytes() == (agent / "candidate.py").read_bytes()
    receipt = root / "plain.json"
    receipt.write_text('{"synthetic_host_creation":true}', encoding="utf-8")
    operation(pair, "bind", trial, "--host", "synthetic", "--session-id", trial,
              "--receipt", str(receipt))
    plan, state, _ = manager.read_session_records(agent.parent / "campaign")
    assert plan["grading_job"] == dispatched["job_id"]
    assert plan["runtime_identity"] == benchmark_grading.runtime_identity()
    assert benchmark_grading.SOURCE not in session_runtime_identity()
    assert not plan["diagnosis_required"] and not plan["knowledge_allowed"]
    assert not state["contexts"]
    return agent


def _plain_record(pair, trial, *, optimizer="plain", usage=True):
    receipt = pair[0] / "plain.json"
    observation = {
        "host": "synthetic", "host_id": None, "session_id": trial,
        "state": "completed", "native_receipt": {"synthetic_host_terminal": True},
        "benchmark_observation": {"model": "synthetic-model", "effort": "high",
            "environment_id": "test-environment", "environment_fingerprint": "a" * 64,
            "knowledge_policy_violation": False, "optimizer": optimizer},
    }
    if usage:
        observation.update(usage_scope="session_total",
                           usage={"input_tokens": 110, "output_tokens": 40})
        workspace = next(t["workspace"] for t in pair[1]["trials"] if t["id"] == trial)
        observation["benchmark_token_coverage"] = _coverage(
            pair[0] / workspace / "campaign", trial, trial)
    receipt.write_text(json.dumps(observation), encoding="utf-8")
    operation(pair, "record", trial, "--observation", str(receipt))
    return operation(pair, "collect", trial)["trial"]


def test_native_report_keeps_both_speedup_directions_neutral_at_the_limit(experiment):
    config = experiment[0].parent / "config.json"
    settings = json.loads(config.read_bytes())
    settings["policy"] = {"metrics": ["speedup"], "tolerances": {"speedup": 0.05}}
    config.write_text(json.dumps(settings), encoding="utf-8")
    pair = _optimizer_pair(experiment)
    for trial in pair[1]["trials"]:
        identity = trial["id"]
        if trial["condition"] == "inferrsi":
            finish(pair, identity, knowledge=True, final_score=2.1)
        else:
            agent = _plain_job(pair, identity)
            (agent / "candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
            operation(pair, "grade", identity, "--step", "1", "--description", "Double")
            _plain_record(pair, identity)

    report = operation(pair, "report")
    saved = _document(report)
    for field in ("assessment", "benchmark_metrics", "final_performance"):
        assert saved[field] == report[field]
    joint = saved["assessment"]
    assert joint["conclusion"]["kind"] == "no_gain"
    assert joint["counts"]["eligible_pairs"] == 1
    speedup = joint["tasks"][0]["metrics"]["speedup"]
    final, = saved["final_performance"]["tasks"]
    assert speedup["paired_factor"] == final["value"] == 1.05
    assert speedup["direction"] == final["direction"] == 0
    for name in ("markdown", "html"):
        body = Path(report["reports"][name]).read_text(encoding="utf-8")
        assert "Within tolerance" in body and "1.05" in body


@pytest.mark.parametrize(("missing", "joint_pairs", "joint_factor"), [
    (None, 2, 0.5**0.5), (1, 1, 0.25), (2, 1, 2.0),
])
def test_final_performance_uses_both_retests_when_selected_tokens_are_missing(
        experiment, missing, joint_pairs, joint_factor):
    config = experiment[0].parent / "config.json"
    settings = json.loads(config.read_bytes())
    settings["policy"] = {**compare.DEFAULT_POLICY, "metrics": ["speedup", "tokens"]}
    config.write_text(json.dumps(settings), encoding="utf-8")
    pair = _optimizer_pair(experiment, "--repeats", "2")
    for trial in pair[1]["trials"]:
        identity, repeat = trial["id"], trial["repeat"]
        if trial["condition"] == "inferrsi":
            finish(pair, identity, knowledge=True, token_coverage=True,
                   final_score=2 if repeat == 1 else 1,
                   usage_counts={"input_tokens": 110, "output_tokens": 40})
        else:
            agent = _plain_job(pair, identity)
            (agent / "candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
            (agent.parent / "campaign/final-score.json").write_text(
                "1" if repeat == 1 else "4", encoding="utf-8")
            operation(pair, "grade", identity, "--step", "1", "--description", "Double")
            _plain_record(pair, identity, usage=repeat != missing)

    result = operation(pair, "report")
    snapshot = _document(result)
    assert snapshot["final_performance"] == result["final_performance"]
    assert snapshot["assessment"] == result["assessment"]
    for trial in snapshot["trials"]:
        assert trial["metrics_comparable"] and trial["eligible"] and not trial["gaps"]
        omitted = trial["condition"] == "plain" and trial["repeat"] == missing
        assert trial["metrics"]["tokens"] == (None if omitted else 150)
    joint = result["assessment"]["tasks"][0]
    assert joint["eligible_pairs"] == joint_pairs
    assert joint["metrics"]["speedup"]["paired_factor"] == pytest.approx(joint_factor)
    assert joint["conclusion"]["kind"] == ("regression" if missing is None
                                           else "insufficient_evidence")
    performance = result["final_performance"]
    assert (performance["treatment"], performance["reference"]) == ("inferrsi", "plain")
    row, = performance["tasks"]
    assert row["direction"] == -1 and row["value"] == pytest.approx(0.5**0.5)
    assert row["eligible_pairs"] == row["planned_pairs"] == 2
    assert not row["missing_reasons"]
    for name in ("markdown", "html"):
        body = Path(result["reports"][name]).read_text(encoding="utf-8")
        assert "Final performance" in body and "inferrsi/plain" in body
        assert "Lower" in body and "0.707" in body and "2/2" in body
        assert "Joint pairs with value" in body
        assert f"{joint_pairs}/2" in body.split("Joint pairs with value", 1)[1]


def test_inferrsi_rejects_different_selection_in_either_arm(experiment):
    root, _, _ = _optimizer_pair(experiment)
    plan = json.loads((root / "experiment.json").read_bytes())
    host = {"job_id": "synthetic"}
    for trial in plan["trials"]:
        campaign = compare._campaign_settings(plan, trial, host["job_id"])
        selection = {"direction": "maximize", "initial_score": 1.0, "metric": "speedup"}
        assert campaign["selection"] == selection
        assert compare._matches_campaign(plan, trial, campaign, host)
        for change in ({"direction": "minimize"}, {"initial_score": 0.0}, {"metric": "score"}):
            campaign["selection"] = {**selection, **change}
            assert not compare._matches_campaign(plan, trial, campaign, host)
        del campaign["selection"]
        assert not compare._matches_campaign(plan, trial, campaign, host)


def test_inferrsi_profiles_are_private_and_never_count_as_finals(experiment, fake_msprof):
    pair = _optimizer_pair(experiment)
    managed, plain = [t["id"] for t in pair[1]["trials"]]
    assert pair[1]["config"]["profiling"] == "auto"
    campaign, treatment = finish(pair, managed, knowledge=True, factor=4, final_score=3)
    agent = _plain_job(pair, plain)
    baseline = operation(pair, "profile", plain, "--step", "1")["profiling"]
    assert baseline["available"], baseline
    (agent / "candidate.py").write_text("FACTOR = 2\n")
    graded = operation(pair, "grade", plain, "--step", "1", "--description", "Change factor")
    assert graded["feedback"]["score"] == graded["final"]["score"] == 2
    assert "profiling" not in graded["final"]
    control = _plain_record(pair, plain)
    for root, arm in [(campaign, treatment), (agent.parent / "campaign", control)]:
        assert arm["eligible"], arm["gaps"]
        profile = arm["trace"][0]["profiling"]
        assert profile["available"] and not profile["formal_evidence"]
        assert profile["operators"][0] == {"name": "MatMul", "calls": 2, "total_us": 20.0}
        assert profile["trigger"] == "baseline" and profile["binding"]["before_round"] == 1
        assert str(root) not in json.dumps(profile)
        assert len(list((root / "search-profiles").iterdir())) == 1
    assert baseline == control["trace"][0]["profiling"]
    assert baseline["capture_id"] != treatment["trace"][0]["profiling"]["capture_id"]


def test_plain_baseline_collector_timeout_can_still_grade_and_finalize(experiment, fake_msprof):
    fake_msprof.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    pair = _optimizer_pair(experiment, "--evaluation-timeout-seconds", "2")
    plain = pair[1]["trials"][1]["id"]
    agent = _plain_job(pair, plain, parallel=True)
    profile = operation(pair, "profile", plain, "--step", "1")["profiling"]
    assert profile["reason"] == "replay_timeout" and not profile["available"]
    assert not (agent.parent / "campaign/search-profiles/inflight.json").exists()
    (agent / "candidate.py").write_text("FACTOR = 2\n")
    result = operation(pair, "grade", plain, "--step", "1", "--description", "Double")
    assert result["feedback"]["score"] == result["final"]["score"] == 2
    assert _plain_record(pair, plain)["eligible"]


@pytest.mark.parametrize("outcome", ["expired", "timeout", "missing", "invalid", "uncertain"])
def test_clean_diagnostic_failure_keeps_the_round_and_permits_final(
        experiment, fake_msprof, monkeypatch, outcome):
    from inferrsi.harness.executor import search_profile

    pair = _optimizer_pair(experiment, "--rounds", "2", "--profiling", "each")
    plain = pair[1]["trials"][1]["id"]
    agent = _plain_job(pair, plain, parallel=True)
    campaign = agent.parent / "campaign"
    parent = campaign / "search-profiles"
    execute = search_profile.execute_trial
    if outcome == "timeout":
        fake_msprof.write_text(
            f"#!{sys.executable}\nfrom pathlib import Path\nimport time\n"
            "Path('collector-entered').touch()\ntime.sleep(30)\n"
        )

    def trial(argv, cwd, output, deadline, metric, **kwargs):
        if outcome in ("expired", "timeout"):
            deadline = time.monotonic() + (2 if outcome == "timeout" else -1)
        result = execute(argv, cwd, output, deadline, metric, **kwargs)
        if outcome == "missing":
            (output.parent / "capture.json").unlink()
        elif outcome == "invalid":
            (output.parent / "capture.json").write_text("{")
        elif outcome == "uncertain":
            result["cleanup_verified"] = False
        return result

    monkeypatch.setattr(search_profile, "execute_trial", trial)
    (agent / "candidate.py").write_text("FACTOR = 2\n")
    grade = (pair, "grade", plain, "--step", "1", "--description", "First")
    if outcome == "uncertain":
        with pytest.raises(SystemExit):
            operation(*grade)
        assert (parent / "inflight.json").exists()
        state = json.loads((campaign / "state.json").read_bytes())
        assert state["rounds"][0]["assessment"]["score"] == state["best"]["score"] == 2
        with pytest.raises(ValueError, match="cleanup unconfirmed"):
            benchmark_grading._state._load(campaign)
        return
    result = operation(*grade)
    assert result["feedback"]["score"] == 2
    receipt = result["feedback"]["profiling"]
    assert not receipt["available"] and not (parent / "inflight.json").exists()
    if outcome in ("expired", "timeout"):
        assert receipt["reason"] == "replay_timeout"
        directory = parent / receipt["capture_id"]
        launch = json.loads((directory / "launch-profile.json").read_bytes())
        assert launch["spawned"] is (outcome == "timeout")
        assert (directory / "collector-entered").exists() is (outcome == "timeout")
    else:
        assert receipt["reason"] == "invalid_diagnostic_output"
    (agent / "candidate.py").write_text("FACTOR = 1.5\n")
    second = operation(pair, "grade", plain, "--step", "2", "--description", "Second")
    assert second["feedback"]["score"] == 1.5 and second["final"]["score"] == 2
    assert _plain_record(pair, plain)["eligible"]


def test_collector_failure_keeps_scores_but_reports_asymmetric_availability(
        experiment, fake_msprof):
    pair = _optimizer_pair(experiment)
    managed, plain = [t["id"] for t in pair[1]["trials"]]
    _, treatment = finish(pair, managed, knowledge=True)
    assert treatment["eligible"]
    fake_msprof.write_text(f"#!{sys.executable}\nraise SystemExit(1)\n")
    agent = _plain_job(pair, plain)
    profile = operation(pair, "profile", plain, "--step", "1")["profiling"]
    assert profile["reason"] == "replay_failed" and not profile["available"]
    (agent / "candidate.py").write_text("FACTOR = 2\n")
    reply = operation(pair, "grade", plain, "--step", "1", "--description", "Double")
    assert reply["feedback"]["score"] == reply["final"]["score"] == 2
    assert _plain_record(pair, plain)["eligible"]
    report = operation(pair, "report")
    assert report["assessment"]["counts"]["eligible_pairs"] == 0
    assert "Paired diagnostic availability differs" in json.dumps(report)


@pytest.mark.parametrize("mode, interrupt, triggers", [
    ("auto", False, ["baseline", "advance", "advance"]),
    ("auto", True, ["baseline", None, "advance"]),
    ("first", True, ["baseline", None, None]),
    ("each", True, ["baseline", None, "each"]),
], ids=["uninterrupted", "auto", "first", "each"])
def test_managed_profile_schedule_after_recovery(
        experiment, fake_msprof, interrupt_round, mode, interrupt, triggers):
    from inferrsi.harness.profiler import search
    from inferrsi.harness.records.artifact_primitives import digest

    pair = _optimizer_pair(experiment, "--python", sys.executable, "--rounds", "3",
                           "--profiling", mode)
    managed = pair[1]["trials"][0]["id"]
    launches = fake_msprof.with_suffix(".log")

    def submit(argv):
        if interrupt:
            before = launches.read_bytes()
            assert interrupt_round(argv) == 0
            assert launches.read_bytes() == before
        else:
            assert main(argv) == 0
        for factor in (3, 4):
            Path(argv[argv.index("--candidate") + 1]).write_text(f"FACTOR = {factor}\n")
            assert main(argv) == 0
        return 0

    def reported():
        report = _document(operation(pair, "report"))
        trial, = [row for row in report["trials"] if row["id"] == managed]
        return trial

    campaign, arm = finish(pair, managed, knowledge=True, round_submit=submit)
    assert arm["final"]["speedup"] == 4
    assert [row.get("profiling", {}).get("trigger") for row in arm["trace"]] == triggers
    plan, state, _ = manager.read_session_records(campaign)
    profiles = state["search_profiles"]
    assert launches.read_text().splitlines() == [p["capture_id"] for p in profiles]
    policy_gap = "Diagnostic receipts differ from the frozen profiling policy"
    gaps = {"Missing verified candidate assessments"} if interrupt else set()
    if mode == "each":
        gaps.add(policy_gap)
    for trial in (arm, reported()):
        assert set(trial["gaps"]) == gaps
        assert trial["eligible"] is (not interrupt)
        assert trial["metrics_comparable"] is (not interrupt)

    if interrupt:
        assert arm["trace"][0]["quality"] == "INCONCLUSIVE"
        # Only each owes a diagnostic before R2. A replayed baseline never fills that gap.
        first, *rest = profiles
        key = {**first["binding"], "before_round": 2}
        for trigger, valid in [("baseline", False), ("each", mode == "each")]:
            item = {**first, "binding": key, "capture_id": digest(key), "trigger": trigger}
            schedule = {**state, "search_profiles": [first, item, *rest]}
            assert search.verified_schedule(plan, schedule) is valid
    else:
        # A second history must agree with the three rounds and cannot hide missing receipts.
        ledger = campaign / "state.json"
        ledger.write_text(json.dumps({**state, "attempts": state["rounds"]}))
        assert reported()["eligible"]
        for retained in (profiles[:1], []):
            ledger.write_text(json.dumps({**state, "attempts": [], "search_profiles": retained}))
            rejected = reported()
            assert not rejected["eligible"] and rejected["gaps"] == [policy_gap]


def test_missing_each_diagnostic_survives_mislabeled_packaged_round(
        experiment, fake_msprof, interrupt_round):
    from inferrsi.harness.profiler import search

    pair = _optimizer_pair(experiment, "--python", sys.executable, "--rounds", "3",
                           "--profiling", "each")
    managed = pair[1]["trials"][0]["id"]
    launches = fake_msprof.with_suffix(".log")

    def submit(argv):
        assert main(argv) == 0
        candidate = Path(argv[argv.index("--candidate") + 1])
        candidate.write_text("FACTOR = 3\n")
        assert interrupt_round(argv) == 0
        candidate.write_text("FACTOR = 4\n")
        return main(argv)

    campaign, arm = finish(pair, managed, knowledge=True, round_submit=submit)
    plan, state, _ = manager.read_session_records(campaign)
    expected = {"Missing verified candidate assessments",
                "Diagnostic receipts differ from the frozen profiling policy"}
    assert set(arm["gaps"]) == expected
    assert [p["binding"]["before_round"] for p in state["search_profiles"]] == [1, 2]
    before = launches.read_bytes()
    for kind in ("final", "unknown", "round"):
        state["rounds"][2]["kind"] = kind
        assert not search.verified_schedule(plan, state)
        (campaign / "state.json").write_text(json.dumps(state))
        report = _document(operation(pair, "report"))
        result, = [row for row in report["trials"] if row["id"] == managed]
        assert not result["eligible"] and not result["metrics_comparable"]
        assert set(result["gaps"]) == expected
    assert launches.read_bytes() == before


def test_managed_async_profile_arrives_at_settlement_and_excludes_final(experiment, fake_msprof):
    task = experiment[0].parent / "source/inferrsi/benchmark/tasks/test-work"
    policy = {"box": "off", "adapter": "python_worker", "async_overlap": True}
    (task / "task.json").write_text(json.dumps({"devices": 1, "round_execution": policy}))
    pair = _optimizer_pair(experiment, "--profiling", "each", "--rounds", "2")
    managed = pair[1]["trials"][0]["id"]
    capsys = pair[2]

    def submit(argv):
        session = argv[argv.index("--session") + 1]
        for step in (1, 2):
            assert main(argv) == 0
            pending = json.loads(capsys.readouterr().out)
            assert pending["status"] == "submitted" and "profiling" not in pending
            assert main(["session", "wait", "--session", session,
                         "--attempt", pending["attempt_id"], "--until", "settled"]) == 0
            settled = json.loads(capsys.readouterr().out)
            assert settled["reached"] == "settled"
            if step == 1:
                assert settled["profiling"]["binding"]["before_round"] == 2
                assert settled["profiling"]["available"]
                Path(argv[argv.index("--candidate") + 1]).write_text("FACTOR = 3\n")
            else:
                assert "profiling" not in settled
        return 0

    campaign, arm = finish(pair, managed, knowledge=True, round_submit=submit)
    assert arm["eligible"], arm["gaps"]
    assert len(list((campaign / "search-profiles").iterdir())) == 2
    assert arm["final"]["speedup"] == 3


def test_plain_each_profiles_after_cold_settlement_on_retained_best(experiment, fake_msprof):
    task = experiment[0].parent / "source/inferrsi/benchmark/tasks/test-work"
    policy = {"box": "off", "adapter": "python_worker", "async_overlap": False}
    (task / "task.json").write_text(json.dumps({"devices": 1, "round_execution": policy}))
    pair = _optimizer_pair(experiment, "--async-overlap", "on", "--box", "off",
                           "--profiling", "each", "--rounds", "2")
    plain = pair[1]["trials"][1]["id"]
    agent = _plain_job(pair, plain, parallel=True)
    (agent / "candidate.py").write_text("FACTOR = 2\n")
    plan, _, _ = manager.read_session_records(agent.parent / "campaign")
    assert not plan["round_execution"]["async_overlap"] and plan["round_execution"]["box"] == "off"
    assert plan["search_profiling"]["mode"] == "each"
    first = operation(pair, "grade", plain, "--step", "1", "--description", "Double")
    next_profile = first["feedback"]["profiling"]
    assert next_profile["available"] and next_profile["trigger"] == "each", next_profile
    assert next_profile["binding"]["before_round"] == 2
    assert next_profile["binding"]["source_sha256"] == hashlib.sha256(b"FACTOR = 2\n").hexdigest()
    (agent / "candidate.py").write_text("FACTOR = 1.5\n")
    assert operation(pair, "profile", plain, "--step", "2")["profiling"] == next_profile
    second = operation(pair, "grade", plain, "--step", "2", "--description", "Smaller")
    assert second["feedback"]["score"] == 1.5 and second["final"]["score"] == 2
    control = _plain_record(pair, plain)
    assert [r["profiling"]["trigger"] for r in control["trace"]] == ["baseline", "each"]


def test_inferrsi_pair_uses_plain_grader_and_independent_finals(experiment):
    pair = _optimizer_pair(experiment)
    managed, plain = [t["id"] for t in pair[1]["trials"]]
    assert pair[1]["config"]["rounds"] == 1
    assert pair[1]["parameter_sources"]["rounds"] == "config"
    managed_root, treatment = finish(pair, managed, knowledge=True, factor=4, final_score=3)
    assert treatment["eligible"], treatment["gaps"]
    snapshot, delivery, _ = compare.project(managed_root, export_id="comparison-read")
    inputs = manager.read_session_records(managed_root)[1]["rounds"][0]["contexts"]
    campaign_id = delivery["campaign"]["id"]
    read = treatment["knowledge_delivery"]["capture"]
    assert read["kind"] == "delivered_context"
    assert compare._linked_read(snapshot, campaign_id, inputs) == read
    assert compare._linked_read(snapshot, campaign_id, inputs[::-1]) is None
    agent = _plain_job(pair, plain)
    assert "--action grade" in operation(pair, "status")["next_action"]["grading"]
    campaign = agent.parent / "campaign"
    (agent / "candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
    (campaign / "final-score.json").write_text("1.5", encoding="utf-8")
    (campaign / "miss-target").touch()
    graded = operation(pair, "grade", plain, "--step", "1", "--description", "Change factor")
    assert graded["feedback"]["score"] == 2 and graded["final"]["score"] == 1.5
    assert graded["state"] == "completed" and "retrieval_guidance" not in graded
    control = _plain_record(pair, plain)
    assert control["eligible"], control["gaps"]
    assert control["campaign_ownership"] == "grading_job"
    assert treatment["campaign_ownership"] == "attempt"
    assert control["final"]["assessment"]["verdict"] == "FAIL"
    assert control["final"]["delivery_accepted"] is False
    assert control["metrics"]["tokens"] == 150
    assert not control["knowledge_deliveries"] and control["trace"][0]["diagnosis_id"] is None
    report = operation(pair, "report")
    assert report["assessment"]["counts"]["eligible_pairs"] == 1
    metrics = report["benchmark_metrics"]["tasks"][0]["metrics"]
    assert metrics["performance_benefit_ratio"]["value"] == pytest.approx(3 / 1.5)
    for name in ("html", "markdown"):
        body = Path(report["reports"][name]).read_text(encoding="utf-8")
        assert "inferrsi/plain" in body and "Quality passed" in body and "Target met" in body
        assert "Knowledge on" not in body
    candidate, = (campaign / "final").glob("*/candidate.py")
    candidate.write_text("FACTOR = 5\n", encoding="utf-8")
    changed = operation(pair, "report")
    assert changed["assessment"]["counts"]["eligible_pairs"] == 0
    assert report["final_performance"]["tasks"][0]["direction"] == 1
    assert changed["final_performance"]["tasks"][0]["direction"] is None


def test_inferrsi_excludes_numeric_final_that_fails_quality(experiment):
    pair = _optimizer_pair(experiment)
    managed, plain = [t["id"] for t in pair[1]["trials"]]
    _, treatment = finish(pair, managed, knowledge=True, factor=4)
    assert treatment["eligible"], treatment["gaps"]
    agent = _plain_job(pair, plain)
    (agent / "candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
    (agent.parent / "campaign" / "fail-final-quality").touch()
    graded = operation(pair, "grade", plain, "--step", "1", "--description", "Change factor")
    assert graded["feedback"]["verdict"] == "PASS"
    assert graded["final"]["quality_passed"] is False
    assert graded["final"]["speedup"] == 2
    control = _plain_record(pair, plain)
    assert control["benchmark_metrics"]["final_speedup"] is None
    assert control["metrics"]["speedup"] is None
    assert not control["eligible"]
    report = operation(pair, "report")
    assert report["assessment"]["counts"]["eligible_pairs"] == 0
    assert report["benchmark_metrics"]["performance_benefit_ratio"] is None
    assert report["final_performance"]["tasks"][0]["direction"] is None


def test_inferrsi_plain_steps_are_ordered_and_not_replayed(experiment):
    task = experiment[0].parent / "source/inferrsi/benchmark/tasks/test-work"
    policy = {"box": "auto", "adapter": "python_worker", "async_overlap": True}
    (task / "task.json").write_text(json.dumps({"devices": 1, "round_execution": policy}))
    pair = _optimizer_pair(experiment, "--rounds", "2", "--repeats", "2")
    assert [t["condition"] for t in pair[1]["trials"]] == [
        "inferrsi", "plain", "plain", "inferrsi"]
    plain = pair[1]["trials"][1]["id"]

    def grade(step):
        return operation(pair, "grade", plain, "--step", str(step), "--description", "Edit")

    with pytest.raises(SystemExit):
        grade(1)
    assert "running, bound" in pair[2].readouterr().err
    agent = _plain_job(pair, plain, parallel=True)
    (agent / "candidate.py").write_text("FACTOR = 3\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        grade(2)
    assert "next --step" in pair[2].readouterr().err
    with pytest.raises(SystemExit):
        main(["session", "round", "--session", str(agent.parent / "campaign"),
              "--candidate", str(agent / "candidate.py"), "--hypothesis", "Bypass"])
    assert "bound comparison job" in pair[2].readouterr().err
    assert grade(1)["final"] is None
    with pytest.raises(SystemExit):
        grade(1)
    assert "next --step" in pair[2].readouterr().err
    (agent / "candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
    assert grade(2)["final"]["score"] == 3
    with pytest.raises(SystemExit):
        grade(3)
    assert "next --step" in pair[2].readouterr().err
    result = _plain_record(pair, plain, optimizer="inferrsi")
    assert not result["eligible"] and not result["metrics_comparable"]
    assert any("Observed optimizer" in gap for gap in result["gaps"])
    assert [row["adopted"] for row in result["trace"]] == [True, False]
    operation(pair, "retry", plain)
    retry = operation(pair, "dispatch", plain, "--parallel")
    assert "before drafting or editing" in retry["handoff"]["prompt"]
    assert "separate draft" not in retry["handoff"]["prompt"]
    new = Path(retry["handoff"]["workspace"])
    assert new != agent
    assert (new / "candidate.py").read_bytes() == (agent / "baseline.py").read_bytes()
    shutil.copytree(agent.parent / "campaign", new.parent / "campaign")
    with pytest.raises(SystemExit):
        operation(pair, "bind", plain, "--host", "synthetic", "--session-id", "second",
                  "--receipt", str(pair[0] / "plain.json"))
    assert "different job" in pair[2].readouterr().err
    with pytest.raises(SystemExit):
        grade(1)
    assert "Plain grading inputs differ" in pair[2].readouterr().err


def test_inferrsi_requires_measured_knowledge_delivery(experiment):
    pair = _optimizer_pair(experiment)
    managed = pair[1]["trials"][0]["id"]
    _, result = finish(pair, managed)
    assert not result["eligible"] and not result["metrics_comparable"]
    assert any("Find and Read" in gap for gap in result["gaps"])


def test_inferrsi_plain_ledger_requires_its_frozen_grader(experiment, monkeypatch):
    pair = _optimizer_pair(experiment)
    plain = pair[1]["trials"][1]["id"]
    agent = _plain_job(pair, plain, parallel=True)
    campaign = agent.parent / "campaign"
    before = (campaign / "state.json").read_bytes()
    # Going directly to Harness must also fail, independently of CLI routing.
    with pytest.raises(ValueError, match="Optimization runtime changed"):
        manager.run_session(
            manager.EvaluateSessionRound(session=campaign, candidate=agent / "candidate.py",
                                         hypothesis="Bypass"),
            ranking_policy_for=None, assess_packaged=None,
        )
    changed = benchmark_grading.runtime_identity()
    changed[benchmark_grading.SOURCE] = "0" * 64
    monkeypatch.setattr(benchmark_grading, "runtime_identity", lambda: changed)
    with pytest.raises(SystemExit):
        operation(pair, "grade", plain, "--step", "1", "--description", "Edit")
    assert "Plain grading inputs differ" in pair[2].readouterr().err
    assert (campaign / "state.json").read_bytes() == before


def test_inferrsi_grade_cannot_replace_a_managed_round(experiment):
    trial = experiment[1]["trials"][0]["id"]
    operation(experiment, "dispatch", trial)
    with pytest.raises(SystemExit):
        operation(experiment, "grade", trial, "--step", "1", "--description", "Edit")
    assert "running, bound" in experiment[2].readouterr().err


def test_inferrsi_parallel_grading_reserves_only_the_bound_attempt(experiment, monkeypatch):
    pair = _optimizer_pair(experiment, "--repeats", "2", "--max-minutes", "8",
                           "--evaluation-timeout-seconds", "180", "--final-reserve-seconds", "180")
    root = pair[0]
    a, b = [t["id"] for t in pair[1]["trials"] if t["condition"] == "plain"]
    second = _plain_job(pair, b, parallel=True)
    agent = _plain_job(pair, a, parallel=True)
    entered, release, at_final, finish_final = Event(), Event(), Event(), Event()
    execute = benchmark_grading.executor.execute_ordinary

    def hold_first(campaign, directory, plan, deadline):
        if campaign == agent.parent / "campaign":
            final = directory.parent.name == "final"
            (at_final if final else entered).set()
            assert (finish_final if final else release).wait(120)
        return execute(campaign, directory, plan, deadline)

    monkeypatch.setattr(benchmark_grading.executor, "execute_ordinary", hold_first)
    receipt = root / "observation-a.json"
    receipt.write_text(json.dumps({"host": "synthetic", "session_id": a, "state": "completed",
                                   "native_receipt": {"synthetic": True}}), encoding="utf-8")

    def first(action):
        return compare.compare_command(SimpleNamespace(
            output=root, trial=a, action=action, parallel=True, observation=receipt,
            **({"step": 1, "description": "First"} if action == "grade" else {}),
        ))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(first, "grade")
        try:
            assert entered.wait(60)
            (second / "candidate.py").write_text("FACTOR = 3\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", "-m", "inferrsi", "benchmarks", "compare",
                 "--action", "grade", "--output", str(root), "--trial", b,
                 "--step", "1", "--description", "Second"],
                text=True, capture_output=True, timeout=90,
            )
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout)["final"]["score"] == 3
            assert _plain_record(pair, b)["eligible"]
            for action in ("grade", "record", "collect", "retry"):
                with pytest.raises(BlockingIOError):
                    first(action)
            release.set()
            assert at_final.wait(60)
            with pytest.raises(BlockingIOError):
                manager.record_agent_session(root / "jobs" / a, observation=receipt)
            report = _document(operation(pair, "report"))
            assert next(t for t in report["trials"] if t["id"] == a)["status"] == "running"
        finally:
            release.set()
            finish_final.set()
        assert pending.result(timeout=60)["state"] == "completed"
    assert _plain_record(pair, a)["eligible"]


def test_inferrsi_grade_withholds_feedback_if_binding_changes(experiment, monkeypatch):
    pair = _optimizer_pair(experiment)
    plain = pair[1]["trials"][1]["id"]
    _plain_job(pair, plain, parallel=True)
    path = pair[0] / "jobs" / plain / "state.json"

    def replace_binding(*args, **kwargs):
        # An out-of-band write does not respect the native job lock.
        state = json.loads(path.read_bytes())
        state["native_session"]["session_id"] = "unrelated"
        path.write_text(json.dumps(state), encoding="utf-8")
        return {"state": "active", "rounds": [{"assessment": {}}], "final": None}

    monkeypatch.setattr(benchmark_grading, "grade", replace_binding)
    with pytest.raises(SystemExit):
        operation(pair, "grade", plain, "--step", "1", "--description", "Edit")
    output = pair[2].readouterr()
    assert not output.out and "binding changed during evaluation" in output.err


@pytest.mark.parametrize("overrides", [False, True])
def test_inferrsi_freezes_execution_by_condition_across_reversed_pairs(experiment, overrides):
    task = experiment[0].parent / "source/inferrsi/benchmark/tasks/test-work"
    default = {"adapter": "ascend_ttft", "box": "auto", "async_overlap": True}
    (task / "task.json").write_text(json.dumps({"devices": 2, "round_execution": default}))
    flags = ["--box", "on", "--box-zygote", "on", "--async-overlap", "on"] if overrides else []
    pair = _optimizer_pair(experiment, "--evaluation-prefix", "runner", "--repeats", "2", *flags)
    plan = json.loads((pair[0] / "experiment.json").read_bytes())
    managed = {**default, "box": "on", "box_zygote": "on"} if overrides else default
    plain = {**default, "box": "off", "box_zygote": "off", "async_overlap": False}
    for trial in pair[1]["trials"]:
        expected, other = (plain, managed) if trial["condition"] == "plain" else (managed, plain)
        campaign = compare._campaign_settings(plan, trial, "host")
        assert campaign["round_execution"] == trial["round_execution"] == expected
        campaign["round_execution"] = other
        assert not compare._matches_campaign(plan, trial, campaign, {"job_id": "host"})
    prompt = operation(pair, "dispatch", pair[1]["trials"][0]["id"])["handoff"]["prompt"]
    assert "session wait" in prompt
    if overrides:
        argv = json.loads(re.search(r"Start argv .*?: (\[.*\])\n", prompt).group(1))
        for flag in flags[::2]:
            assert argv[argv.index(flag) + 1] == "on"


def test_project_execution_overrides_remain_shared_outside_inferrsi_focus(experiment):
    root, _, capture = experiment
    task = root.parent / "source/inferrsi/benchmark/tasks/test-work"
    policy = {"adapter": "python_worker", "box": "off", "async_overlap": False}
    (task / "task.json").write_text(json.dumps({"devices": 1, "round_execution": policy}))
    config = root.parent / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_bytes()), "box": "auto",
                                  "async_overlap": "on", "evaluation_prefix": "runner"}))
    shared = root.parent / "knowledge"
    assert main(["benchmarks", "compare", "--config", str(config), "--output", str(shared)]) == 0
    capture.readouterr()
    plan, _ = compare._load(shared)
    requested = {**policy, "box": "auto", "async_overlap": True}
    for trial in plan["trials"]:
        assert compare._campaign_settings(plan, trial, "host")["round_execution"] == requested
    managed, plain = _optimizer_pair(experiment, "--async-overlap", "off")[1]["trials"]
    assert managed["round_execution"] == {**requested, "async_overlap": False}
    assert plain["round_execution"] == {**policy, "box_zygote": "off"}


@pytest.mark.skipif(os.name != "posix", reason="Box source worker requires a Unix socket")
def test_inferrsi_managed_overlap_and_plain_cold_grade_remain_comparable(experiment):
    task = experiment[0].parent / "source/inferrsi/benchmark/tasks/test-work"
    policy = {"adapter": "python_worker", "box": "off", "async_overlap": False}
    (task / "task.json").write_text(json.dumps({"devices": 1, "round_execution": policy}))
    pair = _optimizer_pair(experiment, "--box", "auto", "--async-overlap", "on")
    managed, plain = [row["id"] for row in pair[1]["trials"]]

    def submit(args):
        assert main(args) == 0
        response = json.loads(pair[2].readouterr().out)
        receipt = response.get("receipt", response)
        assert receipt["status"] == "submitted"
        return main(["session", "wait", "--session", args[args.index("--session") + 1],
                     "--attempt", receipt["attempt_id"], "--until", "settled"])

    _, treatment = finish(pair, managed, knowledge=True, round_submit=submit)
    assert treatment["eligible"], treatment["gaps"]
    assert treatment["round_execution"] == {**policy, "box": "auto", "async_overlap": True}
    assert "box_execution" in treatment["trace"][0]
    agent = _plain_job(pair, plain)
    campaign = agent.parent / "campaign"
    cold = {**policy, "box_zygote": "off"}
    assert manager.read_session_records(campaign)[0]["round_execution"] == cold
    assert "grade-status" not in operation(pair, "status")["next_action"]["grading"]
    with pytest.raises(SystemExit):
        operation(pair, "grade-status", plain, "--step", "1")
    assert "requires an asynchronous plain submission" in pair[2].readouterr().err
    (agent / "candidate.py").write_text("FACTOR = 2\n")
    grade = operation(pair, "grade", plain, "--step", "1", "--description", "Double")
    assert grade["feedback"]["score"] == grade["final"]["score"] == 2
    state = manager.read_session_records(campaign)[1]
    assert not state["rounds"][0].get("async_round") and not state["final"].get("async_round")
    assert not list(campaign.rglob("box-execution.json"))
    control = _plain_record(pair, plain)
    assert control["eligible"] and control["round_execution"] == cold
    report = operation(pair, "report")
    assert report["assessment"]["counts"]["eligible_pairs"] == 1
    assert _document(report)["trials"][1]["round_execution"] == cold
    for key in ("markdown", "html"):
        text = Path(report["reports"][key]).read_text(encoding="utf-8")
        assert "Box off · Zygote off · Async overlap off" in text
        assert "Box auto · Async overlap on" in text


def _shared_execution_pair(experiment, *extras):
    """Recreate the pre-split plan format before dispatching either arm."""
    pair = _optimizer_pair(experiment, *extras)
    root = pair[0]
    settings = json.loads((root / "experiment.json").read_bytes())["task_settings"]
    task = settings["test-work"]
    task["round_execution"] = task.pop("round_execution_by_arm")["inferrsi"]
    _replace_plan_field(root, "task_settings", {"task_settings": settings})
    return root, operation(pair, "status"), pair[2]


def test_legacy_plain_async_submission_is_scoped_and_keeps_grading_reservation(experiment):
    task = experiment[0].parent / "source/inferrsi/benchmark/tasks/test-work"
    policy = {"box": "off", "adapter": "python_worker", "async_overlap": False}
    (task / "task.json").write_text(json.dumps({"devices": 1, "round_execution": policy}))
    entry = task / "benchmark.py"
    entry.write_text(
        "import time\nfrom pathlib import Path\nPath('entered').touch()\n"
        "while not Path('continue').exists(): time.sleep(0.02)\n" + entry.read_text()
    )
    pair = _shared_execution_pair(experiment, "--async-overlap", "on", "--box", "off")
    root, _, _ = pair
    plan = json.loads((root / "experiment.json").read_bytes())
    managed, plain = plan["trials"]
    for trial in (managed, plain):
        execution = compare._campaign_settings(plan, trial, "host")["round_execution"]
        assert execution == {**policy, "async_overlap": True}
    agent = _plain_job(pair, plain["id"], parallel=True)
    campaign = agent.parent / "campaign"
    (agent / "candidate.py").write_text("FACTOR = 2\n")
    grade = [sys.executable, "-B", "-m", "inferrsi", "benchmarks", "compare",
             "--action", "grade", "--output", str(root), "--trial", plain["id"],
             "--step", "1", "--description", "Change factor"]
    with subprocess.Popen(grade, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            deadline = time.monotonic() + 30
            while (not (campaign / "entered").exists() and proc.poll() is None
                   and time.monotonic() < deadline):
                time.sleep(0.02)
            assert proc.poll() is None, proc.stderr.read()
            receipt = operation(pair, "grade-status", plain["id"], "--step", "1")
            assert receipt["status"] == "submitted"
            assert set(receipt) == {"trial", "step", "status", "attempt_id"}
            expected = (agent / "baseline.py").read_bytes()
            assert (campaign / "work/candidate.py").read_bytes() == expected
            with pytest.raises(BlockingIOError):
                compare._grade(root, plan, compare._load(root)[1], plain["id"], 1, "Second")
            (agent / "draft.py").write_text("FACTOR = 3\n")
        finally:
            (campaign / "continue").touch()
        stdout, stderr = proc.communicate(timeout=60)
        assert proc.returncode == 0, stderr
        result = json.loads(stdout)
        assert result["feedback"]["score"] == result["final"]["score"] == 2
        state = json.loads((campaign / "state.json").read_bytes())
        assert state["rounds"][0]["attempt_id"] == receipt["attempt_id"]
        assert len(state["rounds"]) == 1 and not state["final"].get("async_round")


def test_legacy_plain_grade_status_rejects_exchanged_ledgers_and_host_jobs(experiment):
    task = experiment[0].parent / "source/inferrsi/benchmark/tasks/test-work"
    policy = {"box": "off", "adapter": "python_worker", "async_overlap": True}
    (task / "task.json").write_text(json.dumps({"devices": 1, "round_execution": policy}))
    pair = _shared_execution_pair(experiment, "--repeats", "2")
    root, initial, capture = pair
    a, b = [t["id"] for t in initial["trials"] if t["condition"] == "plain"]
    first = _plain_job(pair, a, parallel=True)
    second = _plain_job(pair, b, parallel=True)
    (second / "candidate.py").write_text("FACTOR = 2\n")
    operation(pair, "grade", b, "--step", "1", "--description", "Second repeat")

    def status(trial):
        return operation(pair, "grade-status", trial, "--step", "1")

    def exchange(left, right):
        saved = root / "exchange"
        left.rename(saved)
        right.rename(left)
        saved.rename(right)

    assert status(a)["status"] == "await_submission"
    assert status(b)["status"] == "await_grade_feedback"
    for left, right, message in (
        (first.parent / "campaign", second.parent / "campaign", "Plain grading inputs differ"),
        (root / "jobs" / a, root / "jobs" / b, "running, bound plain trial"),
    ):
        exchange(left, right)
        with pytest.raises(SystemExit):
            status(a)
        output = capture.readouterr()
        assert not output.out and message in output.err
        exchange(left, right)

    # A self-consistent ledger must bind both the native job and all frozen settings.
    campaign = first.parent / "campaign"
    original = json.loads((campaign / "plan.json").read_bytes())
    other = json.loads((second.parent / "campaign/plan.json").read_bytes())
    for field in ("grading_job", "condition"):
        assert original[field] != other[field]
        plan = {**original, field: other[field]}
        (campaign / "plan.json").write_text(json.dumps(plan))
        for file in ("campaign.json", "state.json"):
            document = json.loads((campaign / file).read_bytes())
            document["plan_digest"] = compare.digest(plan)
            (campaign / file).write_text(json.dumps(document))
        with pytest.raises(SystemExit):
            status(a)
        output = capture.readouterr()
        assert not output.out and "Plain grading inputs differ" in output.err
