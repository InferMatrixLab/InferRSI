"""Real CPU trials prove one model context, early stop, cleanup and offline binding."""

import json
import os
import shutil
import sys
import time
from argparse import Namespace
from pathlib import Path

import pytest

from inferrsi.apps.workflows.video_quality import prepare
from inferrsi.benchmark.artifacts import sha256, write_json
from inferrsi.benchmark.validators import vbench, video_rules
from tests.benchmark.test_vbench_fixed_target import (
    quality_fixture,  # noqa: F401
    run_fixture,
)
from tests.benchmark.test_video_quality_gates import assessment

GENERATOR = """from contextlib import contextmanager
import json,os,time
from pathlib import Path
from inferrsi.apps.workflows.video_quality import generation_main

@contextmanager
def open_generator(source):
    config=json.loads((source/'config.json').read_text())
    events=source.parent/(source.name+'-generation-events.jsonl')
    def record(event,**fields):
        with events.open('a') as f:
            f.write(json.dumps({'event':event,'pid':os.getpid(),**fields})+'\\n')
    record('open')
    try:
        def generate(request):
            record('generate',id=request['id'],seed=request['seed'],prompt=request['prompt'])
            if config.get('raise_at')==request['ordinal']:raise RuntimeError('generation failed')
            if config.get('sleep'):time.sleep(config['sleep'])
            value=dict(config)
            if config.get('black_request')==request['ordinal']:value['black']=True
            if config.get('defect_at')==request['ordinal']:value['style']=1
            Path(request['output']).write_text(json.dumps(value))
            return {'identity':request['identity'],
                'inference_device':config.get('inference_device','cpu'),'output_observation':{
                'version':'video-output-gates-v1','shape':[8,8,8,3],
                'dtype':'uint8','nonfinite_count':0}}
        yield generate
    finally:record('close')

if __name__=='__main__':raise SystemExit(generation_main(open_generator))
"""


@pytest.fixture
def shared_fixture(quality_fixture, monkeypatch, request):  # noqa: F811
    old, baseline, candidate, cache, output = quality_fixture
    adapter = old.parent / "adapter"
    (adapter / "generate.py").write_text(GENERATOR)
    write_json(adapter / "generation-session.json", {"schema_version": 1, "lifecycle": "per_side"})
    monkeypatch.setattr(
        video_rules, "__file__", str(Path(__file__).parents[1] / "fixtures/video_screen.py")
    )
    protocol = old.parent / "shared-protocol"
    prepare(
        Namespace(
            output=protocol,
            adapter=adapter,
            vbench_root=old.parent / "upstream",
            profile=old.parent / "profile.json",
            metadata=None,
            prompt_count=2,
            seed_count=3,
            first_seed=42,
            selection_seed=19,
            max_loss_pct=3,
            scorer_python=Path(sys.executable),
            scorer_runtime_root=[],
            quality_mode="gates",
            review_proxy_defects=getattr(request, "param", None) == "review",
            require_vbench="always" if getattr(request, "param", None) == "always" else None,
            generation_mode="per_side",
            min_psnr_db=45,
            min_ssim=0.995,
            min_sharpness_ratio=0.2,
            max_style_distance=0.25,
            output_dtype="uint8",
        )
    )
    return protocol, baseline, candidate, cache, output


def events(source):
    path = source.parent / (source.name + "-generation-events.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("shared_fixture", ["review"], indirect=True)
def test_later_black_video_stops_shared_generation_after_proxy_alert(shared_fixture):
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "defect_at": 0,
                                                   "black_request": 1})
    result = run_fixture(shared_fixture)
    assert result["verdict"] == "FAIL" and "black_video" in result["defects"]
    assert len(result["proxy_alerts"]) == 1
    assert result["completed"] == {"videos": 2, "dimensions": 0}
    assert [row["event"] for row in events(shared_fixture[2])] == [
        "open", "generate", "generate", "close"]
    assert not list(shared_fixture[4].rglob("steps/score"))
    assert assessment(shared_fixture, result)["verdict"] == "FAIL"


@pytest.mark.parametrize("shared_fixture", ["always"], indirect=True)
@pytest.mark.parametrize("black", [True, False])
def test_always_scores_shared_pixel_matches_but_stops_at_hard_defects(shared_fixture, black):
    config = {"quality": 1, "pixel_match": True}
    if black:
        config["black_request"] = 0
    write_json(shared_fixture[2] / "config.json", config)
    result = run_fixture(shared_fixture)
    if black:
        assert result["verdict"] == "FAIL" and result["completed"]["videos"] == 1
        assert not list(shared_fixture[4].rglob("steps/score"))
    else:
        assert result["verdict"] == "PASS" and result["vbench_status"] == "performed"
        assert result["pixel_shortcut_eligible"] is True
        assert result["completed"] == {"videos": 6, "dimensions": 16}
    assert assessment(shared_fixture, result)["verdict"] == result["verdict"]


def test_one_context_for_all_six_requests_and_actual_receipt(shared_fixture):
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "latency": 5})
    result = run_fixture(shared_fixture)
    assert result["verdict"] == "PASS" and result["vbench_status"] == "not_performed"
    plan = vbench.read(shared_fixture[0] / "quality.json")
    for source, run in (
        (shared_fixture[1], Path(result["baseline_evidence"]).parent),
        (shared_fixture[2], Path(result["candidate_evidence"]).parent),
    ):
        recorded = events(source)
        assert [r["event"] for r in recorded] == ["open", *(["generate"] * 6), "close"]
        assert [
            (r["id"], r["prompt"], r["seed"]) for r in recorded if r["event"] == "generate"
        ] == [(r["id"], r["prompt"], r["seed"]) for r in plan["requests"]]
        receipt = vbench.read(run / "steps/generation/execution.json")
        assert receipt["cleanup_verified"] is True
        assert len({r["pid"] for r in recorded}) == 1
        if os.name != "nt":
            assert {r["pid"] for r in recorded} == {receipt["pid"]}
        assert not list(run.glob("steps/generate-*/execution.json"))
    target = Path(result["candidate_evidence"]).parent
    assert vbench.coverage(plan, target) == {"videos": 6, "dimensions": 0}
    assert vbench.coverage({**plan, "max_loss_pct": 7}, target)["videos"] == 0
    before = [events(s) for s in shared_fixture[1:3]]
    assert run_fixture(shared_fixture)["verdict"] == "PASS"
    assert [events(s) for s in shared_fixture[1:3]] == before


def test_defect_stops_before_fourth_request_and_closes_context(shared_fixture):
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "defect_at": 2})
    result = run_fixture(shared_fixture)
    assert result["verdict"] == "FAIL" and result["completed"]["videos"] == 3
    recorded = events(shared_fixture[2])
    assert [r["event"] for r in recorded] == ["open", "generate", "generate", "generate", "close"]
    assert not list(shared_fixture[4].rglob("steps/score"))
    assert assessment(shared_fixture, result)["verdict"] == "FAIL"


@pytest.mark.parametrize("shared_fixture", ["review"], indirect=True)
def test_shared_proxy_review_keeps_context_open_and_scores_all_requests(shared_fixture):
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "defect_at": 2})
    result = run_fixture(shared_fixture)
    assert result["verdict"] == "INCONCLUSIVE" and result["vbench_verdict"] == "PASS"
    assert result["completed"] == {"videos": 6, "dimensions": 16}
    assert result["proxy_alerts"] == {"000002": [f"appearance_shift_frame:{i}" for i in range(8)]}
    assert [r["event"] for r in events(shared_fixture[2])] == ["open", *(["generate"] * 6), "close"]
    assert assessment(shared_fixture, result)["reason"] == "proxy_review_required"


def test_vbench_fallback_does_not_reopen_model_and_relocated_evidence_is_offline(
    shared_fixture, tmp_path, monkeypatch
):
    write_json(shared_fixture[2] / "config.json", {"quality": 0.995, "latency": 5})
    result = run_fixture(shared_fixture)
    assert result["verdict"] == "PASS" and result["vbench_status"] == "performed"
    assert all(sum(r["event"] == "open" for r in events(s)) == 1 for s in shared_fixture[1:3])
    copied = tmp_path / "relocated"
    shutil.copytree(shared_fixture[4], copied)
    for p in (Path(result["baseline_evidence"]).parent, Path(result["candidate_evidence"]).parent):
        assert p.resolve().is_relative_to(tmp_path.resolve())
        p.rename(p.with_name(p.name + "-unavailable"))
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("offline launched process"))
    assert (
        vbench.assess(
            vbench.read(shared_fixture[0] / "quality.json"),
            copied / "baseline-evidence",
            copied / "candidate-evidence",
            result["baseline_identity"],
            result["candidate_identity"],
        )["verdict"]
        == "PASS"
    )


def test_final_is_one_new_candidate_context_and_reuses_only_baseline(shared_fixture, tmp_path):
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "latency": 5})
    search = run_fixture(shared_fixture)
    final = run_fixture(
        shared_fixture, phase="final", attempt="final-new", directory=tmp_path / "final"
    )
    assert (
        final["verdict"] == "PASS" and final["candidate_identity"] != search["candidate_identity"]
    )
    assert sum(r["event"] == "open" for r in events(shared_fixture[1])) == 1
    assert sum(r["event"] == "open" for r in events(shared_fixture[2])) == 2


@pytest.mark.parametrize(
    "name",
    ["steps/generation/execution.json", "generation-session.json", "steps/generation/result.json"],
)
def test_corrupt_batch_evidence_never_passes(shared_fixture, name):
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "latency": 5})
    result = run_fixture(shared_fixture)
    directory = Path(result["candidate_evidence"]).parent
    value = vbench.read(directory / name)
    if name.endswith("execution.json"):
        value["cleanup_verified"] = False
    else:
        value["request_ids"] = value.get("request_ids", [])[:-1]
    write_json(directory / name, value)
    completed = vbench.read(directory / "completed.json")
    completed["evidence"][name] = sha256(directory / name)
    write_json(directory / "completed.json", completed)
    assert assessment(shared_fixture, result)["verdict"] == "INCONCLUSIVE"


def test_generator_exception_closes_context_and_cannot_accept_partial_output(shared_fixture):
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "raise_at": 1})
    with pytest.raises(ValueError, match="did not complete"):
        run_fixture(shared_fixture)
    assert [r["event"] for r in events(shared_fixture[2])] == [
        "open",
        "generate",
        "generate",
        "close",
    ]
    receipt = vbench.read(shared_fixture[4] / "candidate-quality/steps/generation/execution.json")
    assert receipt["returncode"] != 0 and receipt["cleanup_verified"] is True
    assert not (shared_fixture[4] / "candidate-quality/completed.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX supervised process-domain termination")
def test_shared_generator_timeout_has_confirmed_cleanup(shared_fixture):
    from inferrsi.benchmark.video_quality import evaluate
    from inferrsi.harness.executor.trials.external import execute_trial

    write_json(shared_fixture[2] / "config.json", {"quality": 1, "latency": 5})
    run_fixture(shared_fixture)
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "sleep": 30})
    directory = shared_fixture[4].parent / "timeout"
    with pytest.raises(ValueError, match="did not complete"):
        evaluate(
            shared_fixture[0],
            shared_fixture[2],
            shared_fixture[1],
            directory,
            shared_fixture[3],
            phase="final",
            attempt="timeout",
            launch=execute_trial,
            deadline=time.monotonic() + 4,
        )
    receipt = vbench.read(directory / "candidate-quality/steps/generation/execution.json")
    assert receipt["status"] == "timeout" and receipt["cleanup_verified"] is True
    assert not (directory / "candidate-quality/completed.json").exists()


@pytest.mark.parametrize(
    "name",
    ["steps/generation/execution.json", "generation-session.json", "steps/generation/result.json"],
)
def test_non_object_batch_evidence_is_inconclusive(shared_fixture, name):
    write_json(shared_fixture[2] / "config.json", {"quality": 1, "latency": 5})
    result = run_fixture(shared_fixture)
    directory = Path(result["candidate_evidence"]).parent
    write_json(directory / name, [])
    completed = vbench.read(directory / "completed.json")
    completed["evidence"][name] = sha256(directory / name)
    write_json(directory / "completed.json", completed)
    assert assessment(shared_fixture, result)["verdict"] == "INCONCLUSIVE"


def test_new_cli_requires_lifecycle_declaration_before_qualification(tmp_path, monkeypatch):
    from argparse import ArgumentParser

    from inferrsi.apps.workflows.video_quality import register

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    for name in ("generate.py", "measure.py"):
        (adapter / name).write_text("raise AssertionError('must not execute')")
    parser = ArgumentParser()
    register(parser.add_subparsers())
    args = parser.parse_args(
        [
            "video-quality",
            "prepare",
            "--adapter",
            str(adapter),
            "--vbench-root",
            str(tmp_path / "upstream"),
            "--profile",
            "unused.json",
            "--output",
            str(tmp_path / "protocol"),
            "--prompt-count",
            "2",
            "--selection-seed",
            "19",
            "--max-loss-pct",
            "3",
            "--min-psnr-db",
            "30",
            "--min-ssim",
            "0.95",
            "--min-sharpness-ratio",
            "0.8",
            "--max-style-distance",
            "0.1",
            "--output-dtype",
            "uint8",
        ]
    )
    assert args.generation_mode == "per_side"
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("qualification launched"))
    with pytest.raises(ValueError, match="generation-session.json"):
        prepare(args)


def test_shared_generator_wrong_device_stops_before_pixel_or_vbench_acceptance(shared_fixture):
    write_json(shared_fixture[2] / "config.json",
               {"quality": 1, "latency": 5, "inference_device": "npu:0"})
    with pytest.raises(ValueError, match="Quality worker did not complete"):
        run_fixture(shared_fixture)
    recorded = events(shared_fixture[2])
    assert [r["event"] for r in recorded] == ["open", "generate", "close"]
    assert not list(shared_fixture[4].rglob("steps/score"))
