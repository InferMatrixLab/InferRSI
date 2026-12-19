"""Numeric output gates on actual arrays; no model-quality calibration claim."""

import json
import math
import sys
from dataclasses import asdict, replace

import pytest

from inferrsi.benchmark.validators import vbench_context, video
from inferrsi.benchmark.validators import video_rules as rules


@pytest.fixture
def arrays():
    np = pytest.importorskip("numpy")
    pytest.importorskip("skimage")
    reference = np.random.default_rng(9).integers(64, 160, (3, 16, 16, 3), dtype=np.uint8)
    return np, reference


@pytest.fixture
def gates():
    return rules.OutputGates(45, 0.995, 0.2, 0.25, "uint8")


def test_pixel_accept_requires_both_bounds_and_all_frames(arrays, gates):
    _, reference = arrays
    report = rules.measure_pair(reference, reference.copy(), gates)
    assert rules.assess_pair(report, gates)["verdict"] == "PASS"
    assert all(f["psnr_db"] == "inf" for f in report["frames"])
    tiny = rules.measure_pair(reference, reference + 1, gates)
    assert rules.assess_pair(tiny, gates)["verdict"] == "PASS"
    for metric, value in (("psnr_db", 30), ("ssim", 0.98)):
        altered = rules.measure_pair(reference, reference, gates)
        altered["frames"][-1][metric] = value
        assert rules.assess_pair(altered, gates)["verdict"] == "CONTINUE"


@pytest.mark.parametrize("defect", ["black", "blur", "style"])
def test_defects_override_pixel_acceptance(arrays, gates, defect):
    np, reference = arrays
    candidate = (np.zeros_like(reference) if defect == "black" else
                 np.full_like(reference, 112) if defect == "blur" else reference + 80)
    permissive = replace(gates, min_psnr_db=0, min_ssim=0)
    result = rules.assess_pair(rules.measure_pair(reference, candidate, permissive), permissive)
    assert result["verdict"] == "FAIL"
    assert any(defect in d if defect != "style" else "appearance_shift" in d
               for d in result["defects"])


def test_pre_encoding_observation_catches_nan_shape_and_dtype(arrays, gates):
    np, reference = arrays
    contract = video.MediaContract(width=16, height=16, frames=3, fps="8/1")
    assert rules.observation_errors(rules.observe_output(reference), contract, gates) == []
    candidate = reference.astype(np.float32)
    candidate[0, 0, 0, 0] = np.nan
    assert rules.observation_errors(rules.observe_output(candidate), contract, gates) == [
        "nonfinite_output", "output_dtype"]
    assert rules.observation_errors(rules.observe_output(reference[:1]), contract, gates) == [
        "output_shape"]
    with pytest.raises(ValueError, match="Generator must report"):
        rules.observation_errors(None, contract, gates)


def test_flat_reference_and_rgb_color_change(arrays, gates):
    np, _ = arrays
    reference = np.full((1, 8, 8, 3), 100, dtype=np.uint8)
    report = rules.measure_pair(reference, reference, gates)
    assert report["frames"][0]["sharpness_ratio"] is None
    assert rules.assess_pair(report, gates)["verdict"] == "PASS"
    candidate = reference.copy()
    candidate[..., 0] = 120
    assert rules.assess_pair(rules.measure_pair(reference, candidate, gates), gates)[
        "verdict"] == "CONTINUE"


@pytest.mark.parametrize("field,value", [("min_psnr_db", None), ("min_ssim", 1.1),
                                         ("min_sharpness_ratio", -1),
                                         ("max_style_distance", float("nan")),
                                         ("output_dtype", None)])
def test_gates_require_explicit_valid_task_bounds(gates, field, value):
    with pytest.raises(ValueError):
        replace(gates, **{field: value})


def test_flat_reference_requires_explicit_null_and_exact_frame_index(gates):
    frame = {"index": 0, "black": False, "psnr_db": "inf", "ssim": 1,
             "style_distance": 0, "sharpness_ratio": None}
    report = {"version": rules.VERSION, "frames": [frame], "black_video": False}
    assert rules.assess_pair(report, gates)["verdict"] == "PASS"
    frame["index"] = False
    with pytest.raises(ValueError, match="unordered"):
        rules.assess_pair(report, gates)
    frame["index"] = 0
    del frame["sharpness_ratio"]
    with pytest.raises(ValueError, match="Missing"):
        rules.assess_pair(report, gates)


def test_malformed_measurements_cannot_pass(gates):
    with pytest.raises(ValueError):
        rules.assess_pair({"version": rules.VERSION, "frames": [None]}, gates)


@pytest.mark.parametrize("change", [None, "fps", "shape", "rotation", "size"])
def test_rgb_decode_preserves_all_frames_and_checks_contract(arrays, monkeypatch, change):
    np, reference = arrays
    contract = video.MediaContract(width=16, height=16, frames=3, fps="8/1")
    stream = {"nb_read_frames": "3", "height": 16, "width": 16, "avg_frame_rate": "8/1"}
    if change == "fps":
        stream["avg_frame_rate"] = "7/1"
    if change == "shape":
        stream["width"] = 8
    if change == "rotation":
        stream["side_data_list"] = [{"side_data_type": "Display Matrix"}]
    raw = reference.tobytes()[:-1] if change == "size" else reference.tobytes()
    calls = []

    def run(argv):
        calls.append(argv)
        return json.dumps({"streams": [stream]}).encode() if argv[0] == "ffprobe" else raw

    monkeypatch.setattr(video, "_run", run)
    if change:
        with pytest.raises(ValueError):
            rules.load_rgb("video.mp4", contract)
    else:
        assert np.array_equal(rules.load_rgb("video.mp4", contract), reference)
        assert "-noautorotate" in calls[1] and "rgb24" in calls[1]


@pytest.mark.parametrize("same_file", [True, False])
def test_screen_decodes_only_distinct_inputs(arrays, gates, tmp_path, monkeypatch, same_file):
    _, reference = arrays
    reference[1] = 64  # Flat reference has no relative sharpness.
    reference[2] = 0
    candidate = reference.copy() if same_file else reference + 1
    expected = rules.measure_pair(reference, candidate, gates)
    ref = tmp_path / "reference.mp4"
    ref.write_bytes(b"reference")
    other = ref if same_file else tmp_path / "candidate.mp4"
    if not same_file:
        other.write_bytes(b"candidate")
    contract = video.MediaContract(width=16, height=16, frames=3, fps="8/1")
    protocol = {"output_gates": asdict(gates), "media_contract": asdict(contract)}
    (tmp_path / "quality.json").write_text(json.dumps(protocol))
    observation = rules.observe_output(reference)
    result = tmp_path / "observation.json"
    result.write_text(json.dumps({"output_observation": observation}))
    output = tmp_path / "screen.json"
    loads = []

    def load(path, request):
        assert request == contract
        loads.append(path)
        return reference if path == ref else candidate

    monkeypatch.setattr(vbench_context, "block_implicit_downloads", lambda: None)
    monkeypatch.setattr(rules, "load_rgb", load)
    monkeypatch.setattr(sys, "argv", [
        "screen.py", "--protocol", str(tmp_path), "--reference", str(ref),
        "--candidate", str(other), "--reference-result", str(result),
        "--candidate-result", str(result), "--result", str(output)])
    rules.main()
    actual = json.loads(output.read_text())
    assert loads == ([ref] if same_file else [ref, other])
    assert actual == {**expected, "reference_sha256": rules.sha256(ref),
                      "candidate_sha256": rules.sha256(other), "gates": asdict(gates),
                      "output_observations": [observation, observation]}


def test_self_screen_still_checks_black_and_blur(arrays, gates):
    _, frames = arrays
    strict = replace(gates, min_sharpness_ratio=1.01)
    report = rules.measure_pair(frames, frames, strict)
    assert rules.assess_pair(report, strict)["reason"] == "output_defect"
    frames[:] = 0
    black = rules.measure_pair(frames, frames, gates)
    assert rules.assess_pair(black, gates)["defects"] == ["black_video"]


def test_rgb_extremes_use_wide_arithmetic_and_larger_first_grid_cell(arrays, gates):
    np, _ = arrays
    reference = np.zeros((1, 7, 9, 3), dtype=np.uint8)
    reference[0, 0, 0] = 255
    candidate = reference.copy()
    candidate[0, 0, 0, :2] = 0
    frame, = rules.measure_pair(reference, candidate, gates)["frames"]
    assert frame["psnr_db"] == pytest.approx(10 * math.log10(7 * 9 * 3 / 2))
    assert frame["sharpness_ratio"] == pytest.approx(1 / 9)
    assert frame["style_distance"] == pytest.approx(1 / (4 * 5))
