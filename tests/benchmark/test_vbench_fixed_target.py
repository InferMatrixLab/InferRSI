"""Protocol properties and real CPU subprocesses; no model-quality claims."""

import importlib
import os
import shutil
import sys
import time
import types
import venv
from argparse import Namespace
from pathlib import Path

import pytest

from inferrsi.apps.workflows.video_quality import prepare
from inferrsi.benchmark.artifacts import sha256, write_json
from inferrsi.benchmark.validators import vbench, vbench_context, vbench_worker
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
def quality_fixture(tmp_path, monkeypatch):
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
        "Path(a.result).write_text(json.dumps({'identity':r['identity'],'inference_device':'cpu'}))\n")
    (adapter / "measure.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "v=json.loads((Path(sys.argv[1])/'config.json').read_text())\n"
        "Path(sys.argv[2]).write_text(json.dumps({'metric':v['latency']}))\n")
    asset = tmp_path / "weights"
    asset.write_bytes(b"synthetic weights")
    cache = tmp_path / "scorer-cache"
    for relative in vbench_context.CACHE_FILES:
        path = cache / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic scorer artifact")
    config = upstream / "vbench/third_party/amt/cfgs/AMT-S.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("# synthetic AMT configuration\n")
    runtime = tmp_path / "runtime-dependency"
    runtime.write_bytes(b"synthetic installed scorer dependency")
    monkeypatch.setattr(vbench_worker, "__file__",
                        str(Path(__file__).parents[1] / "fixtures/vbench_score.py"))
    monkeypatch.delenv("VBENCH_CACHE_DIR", raising=False)
    profile = tmp_path / "profile.json"
    write_json(profile, {"generation": {"steps": 20, "layout": "batch1", "device": "cpu"},
                         "media_contract": make_plan()["media_contract"],
                         "provenance": {"model": "synthetic fixture",
                                        "fixture_runtime": str(runtime)},
                         "assets": [str(asset)], "scorer_cache": str(cache),
                         "device": "cpu", "worker_timeout_seconds": 40})
    protocol = tmp_path / "protocol"
    prepare(Namespace(output=protocol, adapter=adapter, vbench_root=upstream, profile=profile,
                      metadata=None, prompt_count=2, seed_count=1, first_seed=42,
                      selection_seed=19, max_loss_pct=1, scorer_python=Path(sys.executable),
                      scorer_runtime_root=[]))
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
    candidate_receipts = {p: p.stat().st_mtime_ns
                          for p in (output / "candidate-quality").rglob("execution.json")}
    resumed = run_fixture(quality_fixture)
    assert {k: v for k, v in resumed.items() if k != "retained_evidence"} == {
        k: v for k, v in result.items() if k != "retained_evidence"}
    assert len(list((output / "context-probes").glob("*/result.json"))) == 2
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


@pytest.mark.parametrize("device", ["cpu", "cuda:1", "npu:0"])
@pytest.mark.parametrize("lazy_editable", [False, True])
def test_upstream_worker_receives_full_target_once_per_dimension(quality_fixture, monkeypatch,
                                                               lazy_editable, device):
    from inferrsi.benchmark.validators import vbench_device

    protocol, _, candidate, _, directory = quality_fixture
    monkeypatch.setattr(vbench_device, "qualify", lambda plan: None)
    directory.mkdir()
    plan = vbench.read(protocol / "quality.json")
    binding = identity(plan, candidate, phase="search", attempt="r1")
    write_json(directory / "identity.json", binding)
    write_json(directory / "metadata.json", plan["metadata"])
    plan["device"] = device
    plan["generation"]["device"] = device
    write_json(protocol / "quality.json", plan)
    binding = identity(plan, candidate, phase="search", attempt="r1")
    write_json(directory / "identity.json", binding)
    calls = []
    bindings, _ = vbench_context.fixed_bindings(plan, protocol)
    upstream = types.ModuleType("vbench")
    for dimension in vbench.DIMENSIONS:
        module = types.ModuleType("vbench." + dimension)

        def compute(metadata_path, selected, submodules, dimension=dimension):
            if lazy_editable and "lazy_vbench_dependency" not in sys.modules:
                spec = importlib.util.spec_from_file_location("lazy_vbench_dependency", dependency)
                loaded = importlib.util.module_from_spec(spec)
                monkeypatch.setitem(sys.modules, "lazy_vbench_dependency", loaded)
                spec.loader.exec_module(loaded)
            entries = vbench.read(metadata_path)
            assert len(entries) == plan["prompt_count"]
            assert selected == device
            assert submodules == bindings[dimension]
            calls.append(dimension)
            return 0.9, []

        setattr(module, "compute_" + dimension, compute)
        setattr(upstream, dimension, module)
    distributed = types.ModuleType("vbench.distributed")
    distributed.get_world_size = lambda: 1
    utils = types.ModuleType("vbench.utils")
    utils.__file__ = str(protocol / "scorer/vbench/utils.py")
    utils.CACHE_DIR = plan["scorer_cache"]["path"]
    utils.init_submodules = lambda *a, **k: pytest.fail("automatic artifact initialization")
    upstream.utils = utils
    monkeypatch.setitem(sys.modules, "vbench", upstream)
    monkeypatch.setitem(sys.modules, "vbench.distributed", distributed)
    monkeypatch.setitem(sys.modules, "vbench.utils", utils)
    monkeypatch.setattr(sys, "path", list(sys.path))
    if lazy_editable:
        search = protocol.parent / "dependency-site"
        metadata = search / "lazy_fixture-1.0.dist-info"
        metadata.mkdir(parents=True)
        source = protocol.parent / "editable-source"
        source.mkdir()
        dependency = source / "lazy_vbench_dependency.py"
        dependency.write_text("value = 1\n")
        (metadata / "METADATA").write_text("Name: lazy-fixture\nVersion: 1.0\n")
        write_json(metadata / "direct_url.json",
                   {"url": source.as_uri(), "dir_info": {"editable": True}})
        package = protocol.parent / "trusted-inferrsi"
        package.mkdir()
        (package / "__init__.py").write_text("# controlled runtime\n")
        monkeypatch.setattr(vbench_context, "__file__",
                            str(package / "benchmark/validators/vbench_context.py"))
        monkeypatch.setattr(sys, "path", [str(search)])
        monkeypatch.setattr(vbench_context, "imported_paths", lambda: [
            Path(module.__file__) for name, module in tuple(sys.modules.items())
            if name == "lazy_vbench_dependency"])
        monkeypatch.setattr(vbench_context.shutil, "which", lambda name: None)
        plan.pop("scoring_context")
        plan["scoring_context"] = vbench_worker.setup(protocol, plan)[2]
        write_json(protocol / "quality.json", plan)
        binding = identity(plan, candidate, phase="search", attempt="r1")
        write_json(directory / "identity.json", binding)
    else:
        monkeypatch.setattr(vbench_context, "runtime_identity",
                            lambda *a, **k: plan["scoring_context"]["runtime"])
    clip = types.SimpleNamespace(luma=types.SimpleNamespace(shape=(8, 8, 8)),
                                 fps="8/1", display_rotation=None)
    monkeypatch.setattr(vbench_worker, "load_clip", lambda *a: clip)
    scored = vbench_worker.score(protocol, directory)
    assert calls == list(vbench.DIMENSIONS)
    assert scored["identity"] == binding and scored["media_contract_passed"] is True
    assert scored["scoring_context"] == plan["scoring_context"]
    if lazy_editable:
        dependency.write_text("value = 2\n")
        with pytest.raises(ValueError, match="frozen context"):
            vbench_worker.score(protocol, directory)
    distributed.get_world_size = lambda: 2
    with pytest.raises(ValueError, match="one scoring process"):
        vbench_worker.score(protocol, directory)


@pytest.mark.parametrize("change", ["runtime", "artifact", "dino-code", "cache-selector"])
def test_actual_context_drift_cannot_reuse_cached_baseline(quality_fixture, monkeypatch, change):
    result = run_fixture(quality_fixture)
    protocol, baseline, candidate, cache, directory = quality_fixture
    plan = vbench.read(protocol / "quality.json")
    old_receipts = {p: sha256(p) for root in (cache, directory / "candidate-quality")
                    for p in root.rglob("execution.json")}
    if change == "runtime":
        Path(plan["provenance"]["fixture_runtime"]).write_bytes(b"changed installed dependency")
    elif change == "cache-selector":
        other = protocol.parent / "other-cache"
        shutil.copytree(plan["scorer_cache"]["path"], other)
        monkeypatch.setenv("VBENCH_CACHE_DIR", str(other))
    else:
        relative = ("dino_model/facebookresearch_dino_main/hubconf.py" if change == "dino-code"
                    else "clip_model/ViT-B-32.pt")
        (Path(plan["scorer_cache"]["path"]) / relative).write_bytes(b"changed actual scorer input")
    # No protocol, candidate, declared model asset or baseline bytes changed.
    assert vbench.read(protocol / "quality.json") == plan
    assert sha256(plan["assets"][0]["path"]) == plan["assets"][0]["sha256"]
    launches = []

    def launch(argv, *args, **kwargs):
        launches.append(argv)
        return execute_trial(argv, *args, **kwargs)

    with pytest.raises(ValueError, match="probe did not complete|differs from the frozen"):
        evaluate(protocol, candidate, baseline, directory, cache, phase="search", attempt="round-1",
                 launch=launch, deadline=time.monotonic() + 40)
    assert all("--probe" in command for command in launches)
    assert {p: sha256(p) for p in old_receipts} == old_receipts
    # Offline reassessment uses the retained old context, never the live environment.
    assessed = vbench.assess(plan, Path(result["baseline_evidence"]).parent,
                             Path(result["candidate_evidence"]).parent,
                             result["baseline_identity"], result["candidate_identity"])
    assert assessed["verdict"] == "PASS"


@pytest.mark.parametrize("editable", [False, True])
def test_actual_runtime_identity_binds_dependency_and_interpreter_bytes(tmp_path, monkeypatch,
                                                                       editable):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    dependency = runtime / "installed.py"
    dependency.write_bytes(b"version A")
    python = tmp_path / "python"
    python.write_bytes(b"interpreter A")
    search = tmp_path / "empty-search" if editable else runtime
    search.mkdir(exist_ok=True)
    monkeypatch.setattr(sys, "path", [str(search), str(search / "missing.zip")])
    monkeypatch.setattr(sys, "executable", str(python))
    monkeypatch.setattr(vbench_context, "editable_roots", lambda: [runtime] if editable else [])
    monkeypatch.setattr(vbench_context, "imported_paths", lambda: [])
    package = tmp_path / "inferrsi"
    package.mkdir()
    monkeypatch.setattr(vbench_context, "__file__",
                        str(package / "benchmark/validators/vbench_context.py"))
    monkeypatch.setattr(vbench_context.shutil, "which", lambda name: None)
    before = vbench_context.runtime_identity(tmp_path / "protocol", tmp_path / "cache")
    dependency.write_bytes(b"version B")
    after = vbench_context.runtime_identity(tmp_path / "protocol", tmp_path / "cache")
    assert after != before and after["python"] == before["python"]
    python.write_bytes(b"interpreter B")
    assert vbench_context.runtime_identity(tmp_path / "protocol", tmp_path / "cache") != after


def test_unregistered_runtime_source_requires_explicit_root(tmp_path, monkeypatch):
    search, source = tmp_path / "site", tmp_path / "outside-source"
    search.mkdir()
    source.mkdir()
    dependency = source / "lazy.py"
    dependency.write_text("value = 1\n")
    monkeypatch.setattr(sys, "path", [str(search)])
    monkeypatch.setattr(vbench_context, "editable_roots", lambda: [])
    monkeypatch.setattr(vbench_context, "imported_paths", lambda: [dependency])
    monkeypatch.setattr(vbench_context, "__file__",
                        str(search / "inferrsi/benchmark/validators/vbench_context.py"))
    with pytest.raises(ValueError, match="outside qualified runtime roots"):
        vbench_context.runtime_identity(tmp_path / "protocol", tmp_path / "cache")
    actual = vbench_context.runtime_identity(tmp_path / "protocol", tmp_path / "cache",
                                            extra_roots=[source])
    assert str(source) in actual["search_roots"]


def test_imported_paths_does_not_invoke_dynamic_module_attributes(monkeypatch):
    module = types.ModuleType("dynamic_metadata_fixture")

    def missing(name):
        pytest.fail("Runtime metadata scan invoked dynamic module attribute: " + name)

    module.__getattr__ = missing
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "uninitialized_metadata_fixture", None)
    assert isinstance(vbench_context.imported_paths(), list)


def test_scorer_command_isolates_python_and_fixed_artifacts(quality_fixture):
    result = run_fixture(quality_fixture)
    plan = vbench.read(quality_fixture[0] / "quality.json")
    step = Path(result["candidate_evidence"]).parent / "steps/score/execution.json"
    execution = vbench.read(step)
    # The receipt's actual command uses frozen scoring Python and isolated imports.
    command = execution["argv"]
    assert command[0] == plan["scorer_python"]
    assert "-I" in command and "-B" in command


def test_separate_scorer_environment_is_not_shadowed_by_generator_install(tmp_path, monkeypatch):
    generator = tmp_path / "generator-site"
    package = generator / "inferrsi"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# controlled InferRSI package\n")
    (generator / "scoring_dependency.py").write_text("origin = 'generator'\n")
    monkeypatch.setattr(vbench_context, "__file__",
                        str(package / "benchmark/validators/vbench_context.py"))
    scorer_env = tmp_path / "scorer-env"
    venv.EnvBuilder(with_pip=False).create(scorer_env)
    if os.name == "nt":
        python, packages = scorer_env / "Scripts/python.exe", scorer_env / "Lib/site-packages"
    else:
        python = scorer_env / "bin/python"
        packages = scorer_env / f"lib/python{sys.version_info.major}.{sys.version_info.minor}"
        packages /= "site-packages"
    (packages / "scoring_dependency.py").write_text("origin = 'scorer'\n")
    protocol = tmp_path / "protocol"
    protocol.mkdir()
    (protocol / "score.py").write_text(
        "import inferrsi,json,scoring_dependency,sys\nfrom pathlib import Path\n"
        "Path(sys.argv[-1]).write_text(json.dumps({'dependency':scoring_dependency.origin,"
        "'inferrsi_file':inferrsi.__file__,'search_path':sys.path}))\n")
    step = tmp_path / "step"
    command = vbench_context.scorer_command(protocol, ("--result", "{result}"),
                                            python=str(python), scratch=tmp_path / "scratch")
    receipt = execute_trial(command, protocol, step, time.monotonic() + 30, None,
                            include_cleanup=True)
    assert receipt["returncode"] == 0 and receipt["cleanup_verified"] is True
    result = vbench.read(step / "result.json")
    assert result["dependency"] == "scorer"
    assert Path(result["inferrsi_file"]) == package / "__init__.py"
    assert generator.resolve() not in {Path(p).resolve() for p in result["search_path"]}


def test_missing_fixed_artifact_fails_without_downloading(quality_fixture):
    protocol = quality_fixture[0]
    plan = vbench.read(protocol / "quality.json")
    (Path(plan["scorer_cache"]["path"]) / vbench_context.CACHE_FILES[0]).unlink()
    with pytest.raises(ValueError, match="missing artifacts"):
        vbench_context.fixed_bindings(plan, protocol)


def test_download_guard_allows_local_hostname_but_blocks_network_and_fetchers(monkeypatch):
    guards = []
    monkeypatch.setattr(sys, "addaudithook", guards.append)
    vbench_context.block_implicit_downloads()
    guards[0]("socket.gethostname", ())
    for event, arguments in (("socket.connect", ()), ("urllib.Request", ()),
                             ("subprocess.Popen", ("wget",))):
        with pytest.raises(RuntimeError):
            guards[0](event, arguments)


def test_prepare_reports_missing_viclip_vocab_before_worker(quality_fixture, monkeypatch):
    protocol = quality_fixture[0]
    plan = vbench.read(protocol / "quality.json")
    missing = Path(plan["scorer_cache"]["path"]) / "ViCLIP/bpe_simple_vocab_16e6.txt.gz"
    missing.unlink()
    monkeypatch.setattr("inferrsi.harness.executor.trials.external.execute_trial",
                        lambda *a, **k: pytest.fail("missing vocab launched qualification"))
    root = protocol.parent
    with pytest.raises(ValueError) as error:
        prepare(Namespace(output=root / "new-protocol", adapter=root / "adapter",
                          vbench_root=root / "upstream", profile=root / "profile.json",
                          metadata=None, prompt_count=2, seed_count=1, first_seed=42,
                          selection_seed=19, max_loss_pct=1, scorer_python=Path(sys.executable),
                          scorer_runtime_root=[]))
    assert str(missing) in str(error.value)
    assert "missing artifacts" in str(error.value)
    assert not (root / "new-protocol").exists()


@pytest.mark.parametrize("missing", [False, True])
def test_pinned_upstream_viclip_import_resolves_vocab(tmp_path, monkeypatch, missing):
    fixture = Path(__file__).parents[1] / "fixtures/vbench-viclip"
    source = fixture / "simple_tokenizer.py.txt"
    assert sha256(source) == vbench.read(fixture / "provenance.json")["fixture_sha256"]
    root = tmp_path / "scorer"
    for name in ("vbench", "vbench.third_party", "vbench.third_party.ViCLIP"):
        path = root.joinpath(*name.split("."))
        path.mkdir(parents=True, exist_ok=True)
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, module)
    shutil.copyfile(source, root / "vbench/third_party/ViCLIP/simple_tokenizer.py")
    cache = tmp_path / "cache"
    vocab = cache / "ViCLIP/bpe_simple_vocab_16e6.txt.gz"
    vocab.parent.mkdir(parents=True)
    if not missing:
        vocab.write_bytes(b"import-only placeholder; tokenizer is not instantiated")
    utils = types.ModuleType("vbench.utils")
    utils.CACHE_DIR = str(cache)
    monkeypatch.setitem(sys.modules, "vbench.utils", utils)
    for name in ("ftfy", "regex"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    name = "vbench.third_party.ViCLIP.simple_tokenizer"
    monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, name)
    guards, fetches = [], []
    monkeypatch.setattr(sys, "addaudithook", guards.append)
    vbench_context.block_implicit_downloads()

    def fetch(argv, *args, **kwargs):
        fetches.append(argv)
        guards[0]("subprocess.Popen", (argv[0],))

    monkeypatch.setattr("subprocess.run", fetch)
    if missing:
        with pytest.raises(RuntimeError, match="frozen media decoders"):
            importlib.import_module(name)
        assert len(fetches) == 1 and fetches[0][0] == "wget"
        assert fetches[0][-1] == str(vocab.parent)
    else:
        module = importlib.import_module(name)
        assert Path(module.SimpleTokenizer.__init__.__defaults__[0]) == vocab
        assert not fetches
