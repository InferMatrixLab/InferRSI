import json
from dataclasses import asdict

import pytest

from examples.omni_video_hot_reload import adjacent
from examples.omni_video_hot_reload.benchmark import _summarize, _validate_binding
from examples.omni_video_hot_reload.variants import LADDER, candidate_digest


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


def test_adjacent_pairs_preserve_order_and_reuse_only_the_middle_version():
    groups = adjacent._groups()
    assert len(groups) == 22
    assert len(groups["hot"]) == 28
    assert [block.version for block in groups["hot"]] == list("ABBABCCBCDDCDEEDEFFEFGGFGHHG")
    assert [len(group) for group in list(groups.values())[1:]] == [1, 2, 1] * 7
    assert LADDER["H"][0] == LADDER["G"][0]


def test_adjacent_requires_full_operator_coverage_and_graph_replay():
    warm = {
        "rank": 0,
        "block_forwards": 90,
        "operator_calls": {"self_gate": 90, "ffn_gate": 90},
        "graph": {"graphs": 1, "replays": 3, "captures": 1, "eager_calls": 0},
        "graph_enabled": True,
    }
    adjacent._validate_warm([warm], "ladder-C")
    incomplete = warm | {"operator_calls": {"self_gate": 90, "ffn_gate": 89}}
    with pytest.raises(RuntimeError, match="missed at least one replacement operator"):
        adjacent._validate_warm([incomplete], "ladder-C")

    measured = warm | {
        "graph": warm["graph"] | {"replays": 6},
        "dit_calls": 3,
        "dit_s": 0.4,
    }
    adjacent._validate_replay([warm], [measured])
    fallback = measured | {"graph": measured["graph"] | {"eager_calls": 1}}
    with pytest.raises(RuntimeError, match="only replays"):
        adjacent._validate_replay([warm], [fallback])


def test_adjacent_summary_separates_lifecycle_from_ordered_video_performance(tmp_path):
    def write(name, data):
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")

    artifacts = {version: candidate_digest(spec[0]) for version, spec in LADDER.items()}
    groups = adjacent._groups()
    for mode in ("hot", "fresh"):
        last = None
        for block in groups["hot"]:
            if block.version != last:
                activation = f"{mode}-{block.number}"
                last = block.version
            duration = 1.0 if block.version == "B" else 2.0
            write(
                block.file_name(mode),
                {
                    "block": asdict(block),
                    "artifact_sha256": artifacts[block.version],
                    "activation_id": activation,
                    "block_s": 3.0 if mode == "hot" else 4.0,
                    "samples": [
                        {
                            "seed": seed,
                            "frames_sha256": f"seed-{seed}",
                            "dit_s": duration,
                            "inference_s": duration,
                            "e2e_s": duration,
                        }
                        for seed in adjacent.SEEDS
                    ],
                },
            )
    for name in groups:
        write(f"{name}-completed", {"elapsed_s": 5.0, "idle_wait_s": 0.25})

    summary = adjacent._summarize(tmp_path, artifacts)
    assert summary["saved_s"] == 100
    assert summary["pairs"]["AB"]["window_saved_s"] == 4
    assert summary["pairs"]["AB"]["hot"]["BA"]["dit_s"]["saved_s"] == 1
    assert all(
        summary["pairs"]["AB"]["improvement_exceeds_control_in_both_orders_and_modes"].values()
    )
    assert summary["exact_rgb8"] is True

    row = adjacent._read(tmp_path, "fresh-02-B")
    row["samples"][1]["frames_sha256"] = "changed"
    write("fresh-02-B", row)
    summary = adjacent._summarize(tmp_path, artifacts)
    assert summary["exact_rgb8"] is False
    assert not any(
        summary["pairs"]["AB"]["improvement_exceeds_control_in_both_orders_and_modes"].values()
    )
