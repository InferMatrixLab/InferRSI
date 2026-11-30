import json

import pytest

from examples.omni_video_hot_reload.benchmark import _summarize, _validate_binding


def test_rejects_a_late_receipt_for_the_same_artifact():
    original = [{"rank": 0, "instance": "worker-0", "weights": "layout-0"}]
    stale = [{**original[0], "activation_id": "old", "artifact_sha256": "same"}]

    with pytest.raises(RuntimeError, match="stale activation"):
        _validate_binding(stale, original, "new", "same")


def test_rejects_worker_replacement_after_activation():
    original = [{"rank": 0, "instance": "worker-0", "weights": "layout-0"}]
    replaced = [
        {**original[0], "weights": "layout-1", "activation_id": "new", "artifact_sha256": "same"}
    ]

    with pytest.raises(RuntimeError, match="Worker or weight layout changed"):
        _validate_binding(replaced, original, "new", "same")


def _write_trial(directory, name, *, digest="candidate", pixels="frames", setup=1.0):
    (directory / f"{name}.json").write_text(
        json.dumps(
            {
                "artifact_sha256": digest,
                "setup_s": setup,
                "startup_s": setup,
                "samples": [
                    {"frames_sha256": pixels, "e2e_s": 2.0, "elapsed_since_submit_s": setup + 2.0}
                ],
            }
        ),
        encoding="utf-8",
    )


def test_compares_only_matching_candidates_and_reports_parity(tmp_path):
    _write_trial(tmp_path, "baseline-A")
    for candidate in "BCD":
        _write_trial(tmp_path, f"hot-{candidate}", digest=candidate)
        _write_trial(tmp_path, f"fresh-{candidate}", digest=candidate, setup=11.0)
    _write_trial(tmp_path, "fresh-D", digest="D", pixels="different", setup=11.0)

    report = _summarize(tmp_path)
    assert report["median_setup_saved_s"] == 10.0
    assert report["pairs"][0]["exact_baseline_parity"] is True
    assert report["pairs"][2]["exact_candidate_parity"] is False

    _write_trial(tmp_path, "fresh-D", digest="another-candidate")
    with pytest.raises(ValueError, match="different candidate artifacts"):
        _summarize(tmp_path)
