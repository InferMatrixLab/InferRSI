"""Conditional empty color means are audited missing scores, never fabricated zeros."""

from collections import Counter
from types import SimpleNamespace

import pytest

from inferrsi.benchmark.artifacts import write_json
from inferrsi.benchmark.validators import vbench, vbench_color, vbench_worker
from tests.benchmark.test_vbench_fixed_target import make_plan


def fake_color(videos):
    module = SimpleNamespace()
    module.load_video = lambda path: videos[path]
    module.check_generate = lambda color, target, predictions: (
        sum(x is not None for x in predictions), sum(x is True for x in predictions))

    def color(metadata):
        rows = []
        for entry in vbench.read(metadata):
            if "color" not in entry["dimension"]:
                continue
            for path in entry["video_list"]:
                frames = module.load_video(path)
                eligible, correct = module.check_generate("blue", "umbrella", frames)
                if eligible:
                    rows.append({"video_path": path, "video_results": correct / eligible})
        return [sum(row["video_results"] for row in rows) / len(rows), rows]

    module.color = color
    module.compute_color = lambda metadata, *args: color(metadata)
    return module


def test_gate_preparation_requires_decoders_before_generating_media(tmp_path, monkeypatch):
    monkeypatch.setattr(vbench_worker.shutil, "which", lambda *a: None)
    with pytest.raises(ValueError, match="require ffmpeg and ffprobe"):
        vbench_worker.setup(tmp_path, {"quality_mode": "gates"})


def test_observer_preserves_macro_mean_and_handles_only_final_empty_mean(tmp_path):
    metadata = tmp_path / "metadata.json"
    write_json(metadata, [{"dimension": ["color"], "video_list": ["one", "two"]}])
    module = fake_color({"one": [True] + [None] * 15, "two": [False] * 16})
    original = module.load_video, module.check_generate
    result, coverage = vbench_color.score(module, metadata, "cpu", {})
    assert result[0] == 0.5  # Per-video ratios, not pooled frame counts (1/17).
    assert len(vbench_color.validate(result, coverage, {"one": "1", "two": "2"},
                                     Counter({"1": 1, "2": 1}))) == 2
    assert (module.load_video, module.check_generate) == original
    module = fake_color({"one": [None] * 16, "two": [None] * 16})
    result, coverage = vbench_color.score(module, metadata, "cpu", {})
    assert result == [None, []]
    assert coverage["excluded"] == ["one", "two"]
    assert len(vbench_color.validate(result, coverage, {"one": "1", "two": "2"},
                                     Counter({"1": 1, "2": 1}))) == 2
    module.load_video = lambda *a: 1 / 0
    with pytest.raises(ZeroDivisionError):
        vbench_color.score(module, metadata, "cpu", {})


def test_worker_omits_uncovered_dimensions_and_continues_after_empty_color(tmp_path, monkeypatch):
    plan = make_plan(metadata=[{"prompt_en": "p", "dimension": ["color", "scene"]}],
                     prompt_count=1, allow_missing_dimensions=True)
    plan.update(device="cpu", scoring_context={"fixture": True})
    protocol, directory = tmp_path / "protocol", tmp_path / "run"
    write_json(protocol / "quality.json", plan)
    write_json(directory / "identity.json", {"fixture_identity": "candidate"})
    path = str(directory / plan["requests"][0]["media"])
    write_json(directory / "metadata.json", [{"prompt_en": "p", "dimension": ["color", "scene"],
                                               "video_list": [path]}])
    color = fake_color({path: [None] * 16})
    calls = []

    def scene(*args):
        calls.append("scene")
        return [0.9, [{"video_path": path, "video_results": 0.9}]]

    modules = [color if name == "color" else SimpleNamespace(compute_scene=scene)
               for name in vbench.DIMENSIONS]
    monkeypatch.setattr(vbench_worker, "setup", lambda *a: (
        modules, {name: {} for name in vbench.DIMENSIONS}, plan["scoring_context"]))
    monkeypatch.setattr(vbench_worker, "load_clip", lambda *a: None)
    monkeypatch.setattr(vbench_worker, "_contract_errors", lambda *a: [])
    monkeypatch.setattr(vbench_color, "audited", lambda module: module is color)
    result = vbench_worker.score(protocol, directory)
    assert calls == ["scene"]
    assert result["dimension_status"]["color"] == "no_eligible_videos"
    assert result["dimension_status"]["imaging_quality"] == "not_in_target"
    assert result["dimensions"]["color"] == [None, []]
    assert vbench.aggregate(plan, result["dimensions"])["available_dimensions"] == ["scene"]
    monkeypatch.setattr(vbench_color, "audited", lambda *a: False)
    with pytest.raises(ValueError, match="Unsupported conditional-color"):
        vbench_worker.score(protocol, directory)
