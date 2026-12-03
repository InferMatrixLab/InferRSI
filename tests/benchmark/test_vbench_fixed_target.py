"""Protocol properties and real CPU subprocesses; no model-quality claims."""

import os
import shutil
import sys
import time
import types
from argparse import Namespace
from pathlib import Path

import pytest

from inferrsi.apps.workflows.video_quality import prepare
from inferrsi.benchmark.artifacts import sha256, write_json
from inferrsi.benchmark.validators import vbench
from inferrsi.benchmark.video_quality import evaluate, execute, identity
from inferrsi.harness.executor.trials.external import execute_trial


def constants():
    names = [d.replace("_", " ") for d in vbench.DIMENSIONS]
    return {"NORMALIZE_DIC": {d: {"Min": 0, "Max": 1} for d in names},
            "DIM_WEIGHT": {d: 0.5 if d == "dynamic degree" else 1 for d in names},
            "QUALITY_LIST": names[:7], "SEMANTIC_LIST": names[7:],
            "QUALITY_WEIGHT": 4, "SEMANTIC_WEIGHT": 1}


def make_plan(**overrides):
    metadata = [{"prompt_en": f"A person is walking {i}", "dimension": list(vbench.DIMENSIONS),
                 "auxiliary_info": {"fixture": i}} for i in range(4)]
    return vbench.make_plan(
        overrides.pop("metadata", metadata), constants(), **{
            "prompt_count": 2, "selection_seed": 19, "max_loss_pct": 1,
            "generation": {"layout": "one request per invocation", "steps": 20},
            "media_contract": {"width": 8, "height": 8, "fps": "8/1", "frames": 8},
            "provenance": {"model": "synthetic fixture"}, **overrides})


def test_target_is_frozen_case_sensitive_and_preserves_metadata():
    plan = make_plan(seed_count=3, first_seed=42)
    assert plan == make_plan(seed_count=3, first_seed=42)
    assert plan["seeds"] == [42, 43, 44]
    assert len(plan["requests"]) == 6
    assert len({r["media"] for r in plan["requests"]}) == 6
    assert all("auxiliary_info" in e for e in plan["metadata"])
    assert plan["official_standard"] is False
    assert make_plan()["seed_count"] == 1
    assert plan["statistical_risk"] == {"status": "not_used", "spent": 0}
    metadata = [{"prompt_en": p, "dimension": list(vbench.DIMENSIONS)} for p in ("Hello", "hello")]
    assert len(make_plan(metadata=metadata)["requests"]) == 2


@pytest.mark.parametrize("settings", [{"prompt_count": 5}, {"seed_count": 0},
                                     {"prompt_count": True}, {"max_loss_pct": float("nan")},
                                     {"max_loss_pct": -1}])
def test_invalid_scope_or_loss_is_not_silently_changed(settings):
    with pytest.raises(ValueError):
        make_plan(**settings)


def test_missing_dimension_does_not_get_a_zero_score():
    metadata = [{"prompt_en": "p", "dimension": ["scene"]}]
    with pytest.raises(ValueError, match="cover all 16"):
        make_plan(metadata=metadata, prompt_count=1)
    with pytest.raises(ValueError, match="Missing or extra"):
        vbench.aggregate(make_plan(), {"scene": [0.9, []]})


def test_aggregate_keeps_group_weights_and_never_clamps():
    plan = make_plan()
    scores = {d: [2 if i < 7 else 0.5, []] for i, d in enumerate(vbench.DIMENSIONS)}
    assert vbench.aggregate(plan, scores)["total"] == pytest.approx(1.7)
    # Changing only dynamic degree affects half as much weight as other Quality dimensions.
    scores["dynamic_degree"][0] = 0
    assert vbench.aggregate(plan, scores)["quality"] == pytest.approx(12 / 6.5)


@pytest.fixture
def quality_fixture(tmp_path):
    upstream, adapter = tmp_path / "upstream", tmp_path / "adapter"
    (upstream / "vbench").mkdir(parents=True)
    (upstream / "vbench/__init__.py").write_text("# synthetic upstream\n")
    (upstream / "scripts").mkdir()
    (upstream / "scripts/constant.py").write_text(
        "\n".join(f"{name} = {value!r}" for name, value in constants().items()))
    write_json(upstream / "vbench/VBench_full_info.json", make_plan()["metadata"])
    adapter.mkdir()
    (adapter / "generate.py").write_text(
        "import argparse,json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "for n in ('candidate','request','result'): p.add_argument('--'+n,required=True)\n"
        "a=p.parse_args(); r=json.loads(Path(a.request).read_text())\n"
        "config=json.loads((Path(a.candidate)/'config.json').read_text())\n"
        "Path(r['output']).write_text(json.dumps(config))\n"
        "Path(a.result).write_text(json.dumps({'identity':r['identity']}))\n")
    (adapter / "measure.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "v=json.loads((Path(sys.argv[1])/'config.json').read_text())\n"
        "Path(sys.argv[2]).write_text(json.dumps({'metric':v['latency']}))\n")
    asset = tmp_path / "weights"
    asset.write_bytes(b"synthetic weights")
    profile = tmp_path / "profile.json"
    write_json(profile, {"generation": {"steps": 20, "layout": "batch1"},
                         "media_contract": make_plan()["media_contract"],
                         "provenance": {"model": "synthetic fixture"}, "assets": [str(asset)],
                         "device": "cpu", "worker_timeout_seconds": 40})
    protocol = tmp_path / "protocol"
    prepare(Namespace(output=protocol, adapter=adapter, vbench_root=upstream, profile=profile,
                      metadata=None, prompt_count=2, seed_count=1, first_seed=42,
                      selection_seed=19, max_loss_pct=1))
    # Replace the GPU worker with an explicitly frozen synthetic scorer. We test
    # process execution/coverage here; this is not an upstream model/scorer run.
    (protocol / "score.py").write_text(
        "import argparse,json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "for n in ('protocol','run','result'): p.add_argument('--'+n,required=True)\n"
        "a=p.parse_args(); run=Path(a.run)\n"
        "plan=json.loads((Path(a.protocol)/'quality.json').read_text())\n"
        "meta=json.loads((run/'metadata.json').read_text()); dimensions={}\n"
        "for d in plan['scoring']['DIM_WEIGHT']:\n"
        " name=d.replace(' ','_'); rows=[]\n"
        " for m in meta:\n"
        "  if name in m['dimension']:\n"
        "   for video in m['video_list']:\n"
        "    config=json.loads(Path(video).read_text()); score=config['quality']\n"
        "    rows.append({'video_path':video,'video_results':score})\n"
        " dimensions[name]=[sum(r['video_results'] for r in rows)/len(rows),rows]\n"
        "Path(a.result).write_text(json.dumps({'identity':json.loads("
        "(run/'identity.json').read_text()),'media_contract_passed':True,'dimensions':dimensions}))\n")
    plan = vbench.read(protocol / "quality.json")
    plan["resource_identity"] = vbench.protocol_resources_identity(protocol)
    write_json(protocol / "quality.json", plan)
    resources = vbench.executable_files_identity(protocol)
    resources.pop("resources.json")
    write_json(protocol / "resources.json", resources)
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    for source, quality in ((baseline, 1), (candidate, 0.995)):
        source.mkdir()
        write_json(source / "config.json", {"quality": quality, "latency": 10})
    return protocol, baseline, candidate, tmp_path / "cache", tmp_path / "round"


def run_fixture(fixture, *, phase="search", attempt="round-1", directory=None):
    protocol, baseline, candidate, cache, output = fixture
    output = directory or output
    output.mkdir(exist_ok=True)
    return evaluate(protocol, candidate, baseline, output, cache,
                    phase=phase, attempt=attempt, launch=execute_trial,
                    deadline=time.monotonic() + 40, python=sys.executable)


def test_full_target_cache_resume_and_independent_final(quality_fixture, tmp_path):
    result = run_fixture(quality_fixture)
    assert result["verdict"] == "PASS"
    assert result["relative_loss_pct"] == pytest.approx(0.5)
    assert result["completed"] == {"videos": 2, "dimensions": 16}
    protocol, baseline, candidate, cache, output = quality_fixture
    receipts = {p: p.stat().st_mtime_ns for p in cache.rglob("execution.json")}
    candidate_receipts = {p: p.stat().st_mtime_ns for p in output.rglob("execution.json")}
    assert run_fixture(quality_fixture) == result
    assert {p: p.stat().st_mtime_ns for p in candidate_receipts} == candidate_receipts
    final = run_fixture(quality_fixture, phase="final", attempt="final-1",
                        directory=tmp_path / "final")
    assert final["verdict"] == "PASS"
    assert final["candidate_identity"] != result["candidate_identity"]
    assert {p: p.stat().st_mtime_ns for p in receipts} == receipts
    assert final["candidate_evidence"] != result["candidate_evidence"]
    with pytest.raises(ValueError, match="another quality execution"):
        run_fixture(quality_fixture, phase="final", attempt="final-1")


@pytest.mark.parametrize("quality,verdict", [(0.99, "PASS"), (0.98, "FAIL"), (1.05, "PASS")])
def test_exact_boundary_and_negative_loss(quality_fixture, quality, verdict):
    write_json(quality_fixture[2] / "config.json", {"latency": 5, "quality": quality})
    assert run_fixture(quality_fixture)["verdict"] == verdict


def test_cache_corruption_and_asset_changes_are_never_accepted(quality_fixture):
    result = run_fixture(quality_fixture)
    cache_manifest = Path(result["baseline_evidence"])
    media = next(cache_manifest.parent.rglob("*.mp4"))
    media.write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence changed"):
        run_fixture(quality_fixture)


def test_unconfirmed_launch_is_not_blindly_reissued(quality_fixture):
    protocol, baseline, candidate, _, output = quality_fixture
    plan = vbench.read(protocol / "quality.json")
    binding = identity(plan, candidate, phase="search", attempt="r1")
    output.mkdir()
    write_json(output / "identity.json", binding)
    (output / "steps/generate-000000").mkdir(parents=True)
    with pytest.raises(ValueError, match="Unconfirmed quality launch"):
        execute(plan, protocol, candidate, output, binding, launch=lambda *a, **k: pytest.fail(),
                deadline=time.monotonic() + 5)


@pytest.mark.parametrize("change", ["missing", "duplicate", "phase", "seed", "score", "receipt"])
def test_offline_assessment_rejects_incomplete_or_mismatched_evidence(quality_fixture, change,
                                                                   monkeypatch):
    result = run_fixture(quality_fixture)
    protocol, _, _, _, _ = quality_fixture
    plan = vbench.read(protocol / "quality.json")
    baseline = Path(result["baseline_evidence"]).parent
    candidate = Path(result["candidate_evidence"]).parent
    binding = result["candidate_identity"]
    if change == "phase":
        binding = {**binding, "phase": "final", "attempt": "final-1"}
    elif change == "seed":
        plan["seeds"] = [999]
    else:
        scored_path = candidate / "steps/score/result.json"
        scored = vbench.read(scored_path)
        if change in ("missing", "duplicate"):
            rows = scored["dimensions"]["scene"][1]
            rows.pop() if change == "missing" else rows.append(rows[0])
        elif change == "score":
            scored["dimensions"].pop("scene")
        else:
            receipt = candidate / "steps/score/execution.json"
            document = vbench.read(receipt)
            document["cleanup_verified"] = False
            write_json(receipt, document)
        write_json(scored_path, scored)
        # Rebind file hashes to ensure shape/coverage validation, not only a digest
        # mismatch, rejects malformed evidence.
        manifest = vbench.read(candidate / "completed.json")
        manifest["evidence"] = {name: sha256(candidate / name) for name in manifest["evidence"]}
        write_json(candidate / "completed.json", manifest)
    monkeypatch.setattr("subprocess.Popen",
                        lambda *a, **k: pytest.fail("offline started a process"))
    assessment = vbench.assess(plan, baseline, candidate, result["baseline_identity"], binding)
    assert assessment["verdict"] == "INCONCLUSIVE"


def test_external_asset_change_prevents_cache_reuse(quality_fixture):
    run_fixture(quality_fixture)
    plan = vbench.read(quality_fixture[0] / "quality.json")
    Path(plan["assets"][0]["path"]).write_bytes(b"other model weights")
    with pytest.raises(ValueError, match="asset changed"):
        run_fixture(quality_fixture)


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable permission semantics")
def test_baseline_execute_bit_change_cannot_hit_previous_cache(quality_fixture, tmp_path):
    entry = quality_fixture[1] / "entry.sh"
    entry.write_text("#!/bin/sh\nexit 0\n")
    entry.chmod(0o755)
    before_bytes = entry.read_bytes()
    before = run_fixture(quality_fixture)
    entry.chmod(0o644)
    after = run_fixture(quality_fixture, attempt="round-2", directory=tmp_path / "round-2")
    assert entry.read_bytes() == before_bytes
    assert (after["baseline_identity"]["source_sha256"]
            != before["baseline_identity"]["source_sha256"])
    assert after["baseline_evidence"] != before["baseline_evidence"]
    assert Path(after["baseline_evidence"]).is_file()


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable permission semantics")
def test_protocol_execute_bit_change_is_rejected_before_launch(quality_fixture):
    run_fixture(quality_fixture)
    protocol, baseline, candidate, cache, output = quality_fixture
    generator = protocol / "adapter/generate.py"
    generator.chmod(generator.stat().st_mode ^ 0o111)
    with pytest.raises(ValueError, match="protocol resources changed"):
        evaluate(protocol, candidate, baseline, output, cache, phase="search", attempt="round-1",
                 launch=lambda *a, **k: pytest.fail("changed mode launched a worker"),
                 deadline=time.monotonic() + 5)


def test_changed_resource_cannot_reuse_cache_by_rewriting_only_resource_ledger(quality_fixture):
    run_fixture(quality_fixture)
    protocol, baseline, candidate, cache, output = quality_fixture
    scorer = protocol / "score.py"
    scorer.write_text(scorer.read_text() + "\n# changed worker\n")
    ledger = vbench.executable_files_identity(protocol)
    ledger.pop("resources.json")
    write_json(protocol / "resources.json", ledger)
    with pytest.raises(ValueError, match="resource identity differs"):
        evaluate(protocol, candidate, baseline, output, cache, phase="search", attempt="round-1",
                 launch=lambda *a, **k: pytest.fail("changed scorer launched a worker"),
                 deadline=time.monotonic() + 5)


@pytest.mark.parametrize("relative", ["generate-000000.json", "steps/score/result.json",
                                     "steps/score/execution.json", "completed.json",
                                     "observations.json"])
def test_wrong_json_shapes_remain_inconclusive_offline(quality_fixture, relative, monkeypatch):
    result = run_fixture(quality_fixture)
    plan = vbench.read(quality_fixture[0] / "quality.json")
    candidate = Path(result["candidate_evidence"]).parent
    write_json(candidate / relative, [])
    if relative != "completed.json":
        manifest = vbench.read(candidate / "completed.json")
        manifest["evidence"][relative] = sha256(candidate / relative)
        write_json(candidate / "completed.json", manifest)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("offline process"))
    assessment = vbench.assess(plan, Path(result["baseline_evidence"]).parent, candidate,
                               result["baseline_identity"], result["candidate_identity"])
    assert assessment["verdict"] == "INCONCLUSIVE"


def test_search_evidence_copied_to_final_has_no_final_identity(quality_fixture, tmp_path):
    result = run_fixture(quality_fixture)
    final = tmp_path / "final"
    final.mkdir()
    shutil.copytree(Path(result["candidate_evidence"]).parent, final / "candidate-quality")
    with pytest.raises((ValueError, FileNotFoundError)):
        run_fixture(quality_fixture, phase="final", attempt="final-1", directory=final)


def test_manual_baseline_side_rejects_different_candidate_before_launch(quality_fixture):
    protocol, baseline, candidate, cache, output = quality_fixture
    with pytest.raises(ValueError, match="same baseline source"):
        evaluate(protocol, candidate, baseline, output, cache, phase="baseline", attempt="manual",
                 launch=lambda *a, **k: pytest.fail("invalid baseline launched a worker"),
                 deadline=time.monotonic() + 5)


@pytest.mark.parametrize("missing", [False, True])
def test_retained_copies_assess_without_original_directories(quality_fixture, tmp_path,
                                                            monkeypatch, missing):
    result = run_fixture(quality_fixture)
    protocol, _, _, cache, output = quality_fixture
    plan = vbench.read(protocol / "quality.json")
    # These are the exact per-attempt copies delivered by evaluate(), not a
    # rewritten scorer fixture. Raw paths/hashes must remain unchanged.
    baseline = output / "baseline-evidence"
    candidate = output / "candidate-evidence"
    assert vbench.inspect_run(plan, candidate, result["candidate_identity"]) == result["candidate"]
    archive = tmp_path / "archive"
    archive.mkdir()
    shutil.copytree(baseline, archive / "baseline")
    shutil.copytree(candidate, archive / "candidate")
    for source in (cache, output):
        destination = source.with_name(source.name + "-unavailable")
        assert source.resolve().is_relative_to(tmp_path.resolve())
        assert destination.resolve().is_relative_to(tmp_path.resolve())
        source.rename(destination)
    candidate = archive / "candidate"
    raw_path = candidate / "steps/score/result.json"
    raw_hash = sha256(raw_path)
    if missing:
        scored = vbench.read(raw_path)
        scored["dimensions"]["scene"][1].pop()
        write_json(raw_path, scored)
        observations = vbench.read(candidate / "observations.json")
        observations["dimensions"]["scene"].pop()
        observations["raw_result_sha256"] = sha256(raw_path)
        write_json(candidate / "observations.json", observations)
        manifest = vbench.read(candidate / "completed.json")
        manifest["evidence"] = {name: sha256(candidate / name) for name in manifest["evidence"]}
        write_json(candidate / "completed.json", manifest)
    monkeypatch.setattr("subprocess.Popen",
                        lambda *a, **k: pytest.fail("retained assessment launched a worker"))
    assessment = vbench.assess(plan, archive / "baseline", candidate,
                               result["baseline_identity"], result["candidate_identity"])
    assert assessment["verdict"] == ("INCONCLUSIVE" if missing else "PASS")
    if not missing:
        assert sha256(raw_path) == raw_hash
        assert sorted(vbench.read(candidate / "observations.json")["dimensions"]["scene"]) == [
            request["id"] for request in plan["requests"]]


def test_upstream_worker_receives_full_target_once_per_dimension(quality_fixture, monkeypatch):
    from inferrsi.benchmark.validators import vbench_worker

    protocol, _, candidate, _, directory = quality_fixture
    directory.mkdir()
    plan = vbench.read(protocol / "quality.json")
    binding = identity(plan, candidate, phase="search", attempt="r1")
    write_json(directory / "identity.json", binding)
    write_json(directory / "metadata.json", plan["metadata"])
    calls = []
    upstream = types.ModuleType("vbench")
    for dimension in vbench.DIMENSIONS:
        module = types.ModuleType("vbench." + dimension)

        def compute(metadata_path, device, submodules, dimension=dimension):
            entries = vbench.read(metadata_path)
            assert len(entries) == plan["prompt_count"]
            assert device == "cpu"
            calls.append(dimension)
            return 0.9, []

        setattr(module, "compute_" + dimension, compute)
        setattr(upstream, dimension, module)
    distributed = types.ModuleType("vbench.distributed")
    distributed.get_world_size = lambda: 1
    utils = types.ModuleType("vbench.utils")
    utils.init_submodules = lambda dimensions, **kwargs: dict.fromkeys(dimensions)
    monkeypatch.setitem(sys.modules, "vbench", upstream)
    monkeypatch.setitem(sys.modules, "vbench.distributed", distributed)
    monkeypatch.setitem(sys.modules, "vbench.utils", utils)
    clip = types.SimpleNamespace(luma=types.SimpleNamespace(shape=(8, 8, 8)),
                                 fps="8/1", display_rotation=None)
    monkeypatch.setattr(vbench_worker, "load_clip", lambda *a: clip)
    scored = vbench_worker.score(protocol, directory)
    assert calls == list(vbench.DIMENSIONS)
    assert scored["identity"] == binding and scored["media_contract_passed"] is True
    distributed.get_world_size = lambda: 2
    with pytest.raises(ValueError, match="one scoring process"):
        vbench_worker.score(protocol, directory)
