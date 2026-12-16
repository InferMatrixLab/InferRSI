"""Offline decision agreement, including reference labels for both shortcuts."""

import json
import sys
from copy import deepcopy

import pytest

from tools.experiments.video_gate_replay import main, replay

PIXELS = {"verdict": "PASS", "reason": "pixel_similarity", "defects": []}
CONTINUE = {"verdict": "CONTINUE", "reason": "requires_vbench", "defects": []}


def reject(*defects):
    return {"verdict": "FAIL", "reason": "output_defect", "defects": list(defects),
            "black_frames": []}


def case(name, first, last, total):
    return {"id": name, "screens": {"b": last, "a": first},
            "reference": None if total is None else {
                "target_id": "study", "candidate_id": name, "request_ids": ["a", "b"],
                "max_loss_pct": 1, "baseline_total": 0.8, "candidate_total": total,
                "comparison_dimensions": ["temporal_style", "imaging_quality"]}}


def study(*rows):
    return {"target": {"target_id": "study", "max_loss_pct": 1, "frames": 3,
                       "baseline_total": 0.8,
                       "requests": [{"id": "a", "dimensions": ["temporal_style"]},
                                    {"id": "b", "dimensions": ["imaging_quality"]}]},
            "candidates": list(rows)}


def test_both_shortcuts_and_fallback_have_separate_denominators():
    report = replay(study(
        case("proxy", reject("blurred_frame:2", "blurred_frame:0"),
             reject("appearance_shift_frame:1"), 0.792),
        case("fast", PIXELS, PIXELS, 0.79199),
        case("scored", CONTINUE, PIXELS, 0.83),
        case("missing", PIXELS, PIXELS, None),
        case("same", PIXELS, PIXELS, 0.8),
        case("loss", reject("blurred_frame:0"), PIXELS, 0.6),
    ))
    assert report["diagnostic_only"]
    assert report["counts"] == {"reject_vs_pass": 1, "accept_vs_fail": 1, "agree": 2,
                                "unscored": 1, "fallback": 1}
    assert report["by_route"] == {"reject": {"PASS": 1, "FAIL": 1}, "vbench": {"PASS": 1},
                                  "pixels": {"FAIL": 1, "PASS": 1, "INCONCLUSIVE": 1}}
    proxy, fast, fallback, missing, *_ = report["candidates"]
    assert fallback["action"] == "no_shortcut"
    assert proxy["first_reject"] == "a"  # frozen order, independent of JSON map order
    assert proxy["reference"] == {"verdict": "PASS", "relative_loss_pct": 1.0}
    assert proxy["affected"]["a"] == {"flagged_frames": {"blurred_frame": [0, 2]},
                                      "hard": [], "scored_dimensions": ["temporal_style"]}
    assert proxy["affected"]["b"]["flagged_frames"] == {"appearance_shift_frame": [1]}
    assert proxy["action"] == fast["action"] == "review_disagreement"
    assert missing["action"] == "need_reference"


@pytest.mark.parametrize("hard", ["black_video", "nonfinite_output", "output_shape",
                                  "output_dtype", "unknown", "blurred_frame:invalid"])
@pytest.mark.parametrize("total", [None, 0.95])
def test_later_hard_defect_wins_even_with_a_high_score(hard, total):
    row = case("mixed", reject("blurred_frame:0"), reject(hard), total)
    result = replay(study(row))["candidates"][0]
    assert result["action"] == "hard_reject"
    assert result["affected"]["b"]["hard"] == [hard]


@pytest.mark.parametrize(("key", "value"), [
    ("target_id", "other"), ("candidate_id", "other"), ("request_ids", ["b", "a"]),
    ("request_ids", ["a"]), ("comparison_dimensions", ["temporal_style"]),
    ("comparison_dimensions", ["temporal_style", "temporal_style", "imaging_quality"]),
    ("max_loss_pct", 2), ("baseline_total", 0.81), ("candidate_total", float("nan")),
    ("candidate_total", False), ("verdict", "INCONCLUSIVE"), ("verdict", "FAIL"),
])
def test_mismatched_or_invalid_reference_is_never_a_label(key, value):
    row = case("mismatch", PIXELS, PIXELS, 0.8)
    row["reference"][key] = value
    with pytest.raises(ValueError):
        replay(study(row))


@pytest.mark.parametrize("screen", [
    reject(), reject("blurred_frame:3"), reject("blurred_frame:0", "blurred_frame:0"),
    {**PIXELS, "defects": ["black_video"]}, {**CONTINUE, "verdict": "PASS"},
])
def test_inconsistent_screen(screen):
    with pytest.raises(ValueError):
        replay(study(case("bad", PIXELS, screen, 0.9)))


def test_contract_error_text_is_never_interpreted_as_a_frame_alert():
    screen = {**reject("blurred_frame:1"), "contract_errors": ["blurred_frame:1"]}
    report = replay(study(case("invalid", screen, PIXELS, 0.8)))
    assert report["candidates"][0]["action"] == "hard_reject"


def test_black_frames_can_hide_behind_a_proxy_and_a_passing_aggregate():
    single = {**reject("blurred_frame:1"), "black_frames": [1]}
    whole = reject("black_video", "blurred_frame:1")
    report = replay(study(case("one", single, CONTINUE, 0.799),
                          case("all", whole, CONTINUE, 0.82)))
    assert report["counts"] == {"reject_vs_pass": 2}
    assert all(row["action"] == "hard_reject" for row in report["candidates"])
    assert report["candidates"][0]["affected"]["a"]["hard"] == ["black_frame:1"]


def test_no_duplicate_candidates_or_missing_shadow_screens():
    row = case("incomplete", reject("black_video"), PIXELS, 0.8)
    with pytest.raises(ValueError):
        replay(study(row, deepcopy(row)))
    del row["screens"]["b"]
    with pytest.raises(ValueError):
        replay(study(row))


def test_cli_json_and_duplicate_keys(tmp_path, monkeypatch, capsys):
    path = tmp_path / "study.json"
    monkeypatch.setattr(sys, "argv", ["replay", str(path)])
    payload = json.dumps(study(case("ok", PIXELS, PIXELS, 0.8)))
    path.write_text(payload, encoding="utf-8")
    main()
    assert json.loads(capsys.readouterr().out)["counts"] == {"agree": 1}
    path.write_text(payload.replace('"frames":', '"frames": 4, "frames":'), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not capsys.readouterr().out
