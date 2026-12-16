"""Offline integrity checks for the two H3 panel visits and frozen search reports."""

import json
import runpy
from pathlib import Path

import pytest

BUNDLE = Path(__file__).resolve().parents[2] / "evidence/h3-dit-iteration-b300"
REPLAY = runpy.run_path(str(BUNDLE / "validator/replay.py"))


def read(path):
    return json.loads((BUNDLE / path).read_text(encoding="utf-8"))


@pytest.fixture
def panel():
    lines = (BUNDLE / "results/trials.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [r for r in map(json.loads, lines) if r["study"] == "panel"]
    return rows, read("results/summary.json"), read("validator/sha256.json")


def test_independent_replay(panel):
    assert REPLAY["check"](BUNDLE)["trials"] >= 32
    assert REPLAY["validate"](*panel) == {
        "trials": 32,
        "dispatches": 10,
        "cold_starts": 16,
        "reused": 2,
    }


def resident(panel, label):
    return next(
        r for r in panel[0] if r["visit"] == 1 and r["mode"] == "resident" and r["label"] == label
    )


@pytest.mark.parametrize(
    ("label", "event", "key", "value"),
    [
        ("starter", "snapshot", "at", float("inf")),
        ("patch-a", "queued", "sha256", "0" * 64),
        ("patch-a", "queued", "epoch", "0" * 32),
        ("duplicate", "result_reused", "origin", "wrong-job"),
        ("wrong", "rollback", "ranks", [True, False]),
        ("partial", "numerical_gate", "size", 4096),
        ("starter", "block_gate", "witnesses", []),
        ("starter", "block_gate", "cosine", 0.2),
        ("final", "cold_start", "event", "result_reused"),
        ("final", "completed", "seed", 1101),
    ],
)
def test_event_tampering_fails(panel, label, event, key, value):
    target = next(e for e in resident(panel, label)["events"] if e["event"] == event)
    target[key] = value
    with pytest.raises(ValueError):
        REPLAY["validate"](*panel)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("order", "BA"),
        ("trial", 1),
        ("seed", 1101),
        ("baseline_ms", 0),
        ("candidate_ms", float("nan")),
        ("cosine", 0.5),
        ("rel_l2", 0.1),
    ],
)
def test_final_timing_tampering_fails(panel, key, value):
    resident(panel, "final")["report"]["rows"][0][key] = value
    with pytest.raises(ValueError):
        REPLAY["validate"](*panel)


def test_reject_missing_attempt_and_changed_summary(panel):
    summary = panel[1]["panel"][0]
    summary["ratio"] *= 2
    with pytest.raises(ValueError, match="ratio"):
        REPLAY["validate"](*panel)
    summary["ratio"] /= 2
    panel[0].remove(resident(panel, "wrong"))
    with pytest.raises(ValueError, match="missing attempt"):
        REPLAY["validate"](*panel)


def test_detect_reuse_with_different_measurements(panel):
    # Reorder the two durations without changing the per-size median or score.
    a, b = resident(panel, "duplicate")["report"]["rows"][:2]
    a["candidate_ms"], b["candidate_ms"] = b["candidate_ms"], a["candidate_ms"]
    with pytest.raises(ValueError, match="reuse"):
        REPLAY["validate"](*panel)


def test_reject_internally_consistent_but_unpaired_final_seed(panel):
    row = resident(panel, "final")
    for event in (row["events"][0], row["events"][-1]):
        event["seed"] += 1
    for sample in row["report"]["rows"]:
        sample["seed"] += 1
    with pytest.raises(ValueError, match="unpaired"):
        REPLAY["validate"](*panel)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("devices", "not-the-same"),
        ("selected", "starter"),
        ("final_score", 100),
        ("finished_at", 1),
        ("startup_s", -5),
    ],
)
def test_crosscheck_panel_summary(panel, key, value):
    panel[1]["panel"][0]["resident"][key] = value
    with pytest.raises(ValueError):
        REPLAY["validate"](*panel)


def test_search_sources_and_supplemental_checks():
    import hashlib

    data = (BUNDLE / "results/trials.jsonl").read_text(encoding="utf-8")
    rows = [r for r in map(json.loads, data.splitlines()) if r["study"] == "search"]
    assert len(rows) == 8
    summary = read("results/summary.json")["search"]
    for row in rows:
        mode, label = row["mode"], row["label"]
        if label != "final":
            path = BUNDLE / "patch" / f"{mode}-{label}.py.txt"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["candidate_sha256"]
            continue
        assert row["candidate_sha256"] == summary[mode]["winner"]
        assert row["score"] == summary[mode]["final_score"]
        seed = row["events"][0]["seed"]
        secondary = read("results/crossover.json")[mode]
        assert secondary["devices"] != summary[mode]["timeline"][0]["gpus"]
        replay = secondary["report"]
        REPLAY["score"]({**row, "report": replay, "score": replay["score"]}, seed, True)
        audit = read(f"results/layers/{mode}/comparison.json")
        assert audit["source"] == row["candidate_sha256"]
        assert audit["seed"] not in (seed, 1101)
        assert set(audit["lengths"]).isdisjoint(REPLAY["SIZES"])
        for rank in (0, 1):
            ref = read(f"results/layers/starter/rank-{rank}.json")
            test = read(f"results/layers/{mode}/rank-{rank}.json")
            assert ref["rank"] == test["rank"] == rank
            assert test["source"] == audit["source"] and ref["source"] == audit["reference"]
            assert ref["seed"] == test["seed"] == audit["seed"]
            assert len(ref["observations"]) == len(test["observations"]) == 100
            assert [(x["length"], x["layer"]) for x in test["observations"]] == [
                (n, i) for n in audit["lengths"] for i in range(50)
            ]
            assert all(
                x["sha256"] == y["sha256"]
                for x, y in zip(ref["observations"], test["observations"])
            )


@pytest.mark.parametrize("field", ["winner", "final_score", "search_s", "missing"])
def test_reject_incomplete_or_misreported_search(field):
    summary = read("results/summary.json")
    raw = (BUNDLE / "results/trials.jsonl").read_text(encoding="utf-8")
    rows = list(map(json.loads, raw.splitlines()))
    if field == "missing":
        rows = [row for row in rows if row["study"] != "search"]
    else:
        summary["search"]["resident"][field] = 0
    with pytest.raises(ValueError):
        REPLAY["check_search"](rows, summary)


def test_replay_checks_retained_bytes(tmp_path):
    import shutil

    root = tmp_path / "study"
    shutil.copytree(BUNDLE, root)
    with (root / "patch/cold-round-1.py.txt").open("ab") as file:
        file.write(b" ")
    with pytest.raises(ValueError, match="changed file"):
        REPLAY["check"](root)


def test_paired_timing_sensitivity():
    sensitivity = runpy.run_path(str(BUNDLE / "validator/sensitivity.py"))["sensitivity"]
    swap = read("results/crossover.json")
    reports = {mode: entry["report"] for mode, entry in swap.items()}
    result = sensitivity(reports)
    assert result["observed_pct"] == pytest.approx(
        100 * (reports["resident"]["score"] / reports["cold"]["score"] - 1)
    )
    assert result["p2_5_pct"] == pytest.approx(-0.59, abs=0.005)
    assert result["p97_5_pct"] == pytest.approx(2.10, abs=0.005)

    # Index resampling must retain the same pairs across both arms.
    identical = sensitivity({"cold": reports["cold"], "resident": reports["cold"]}, draws=200)
    assert all(delta == 0 for delta in identical.values())


@pytest.mark.parametrize("field", ["seed", "order", "trial", "n", "missing"])
def test_sensitivity_refuses_unpaired_or_partial_finals(field):
    sensitivity = runpy.run_path(str(BUNDLE / "validator/sensitivity.py"))["sensitivity"]
    reports = {mode: v["report"] for mode, v in read("results/crossover.json").items()}
    if field == "missing":
        reports["resident"]["rows"].pop()
    else:
        reports["resident"]["rows"][0][field] = None
    with pytest.raises(ValueError, match="unpaired|incomplete"):
        sensitivity(reports)
