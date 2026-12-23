import json
import math
import random
import string
from pathlib import Path

import pytest

from inferrsi.benchmark.artifacts import sha256
from inferrsi.benchmark.validators.ranking import assess, evaluator_identity, score
from inferrsi.harness.evaluator import inspect_project_step

DATASET = "ranking-fixture-v1"
CONDITIONS = {"prompts": "sha256:1", "beam_width": 10, "sid_tokens": 3}
CATALOG = ["t", "x", *(f"o{j}" for j in range(9))]
RANKS = Path(__file__).parents[1] / "fixtures/ranking/minionerec_ranks.json"


def rows(n, hit=lambda i: i % 5 == 0):
    """n one-target rows of 10 items; the target is first where hit(i), else it is missing."""
    return [{"id": i, "targets": ["t"],
             "items": ["t" if hit(i) else "x", *(f"o{j}" for j in range(9))]} for i in range(n)]


def run(tmp_path, ref, cand, plan=(), used=CONDITIONS, catalog=CATALOG, **split):
    """ref and cand: {split: rows}. The bounds are for these tests; campaigns freeze their own."""
    known = tmp_path / "items.txt"
    # Like the MiniOneRec item file: semantic ID, title, item number. Only the first is read.
    known.write_text("".join(f"{item}\ttitle {n}\t{n}\n" for n, item in enumerate(catalog)) + "\n")
    paths = {"ref": {}, "cand": {}}
    for side, splits, conditions in (("ref", ref, CONDITIONS), ("cand", cand, used)):
        for name, data in splits.items():
            paths[side][name] = tmp_path / f"{side}-{name}.json"
            paths[side][name].write_text(json.dumps({"conditions": conditions, "rows": data}))
    frozen = {"dataset": DATASET, "evaluator_identity": evaluator_identity(), "splits": {s: {
        "gate": "ndcg@10", "reported": ["hr@10", "hr@5"], "max_loss_pct": 3,
        "rows": len(ref[s]), "items_per_row": 10, "conditions": CONDITIONS,
        "catalog_sha256": sha256(known), "reference_sha256": sha256(paths["ref"][s]),
        **split} for s in ref}, **dict(plan)}
    report = assess(frozen, dict.fromkeys(ref, known), paths["ref"], paths["cand"])
    json.dumps(report["splits"], allow_nan=False)
    assert report["quality_passed"] is {"PASS": True, "FAIL": False, "INCONCLUSIVE": None}[
        report["verdict"]]
    return report


def test_scores():
    items = ["a", "b", "c", "d"]
    assert score(items, ["c"], "hr@2") == 0 and score(items, ["c"], "hr@3") == 1
    assert score(items, ["c"], "ndcg@3") == 1 / math.log2(4)
    assert score(items, ["a", "d", "z"], "recall@4") == 2 / 3
    assert score(items, ["a", "b"], "ndcg@4") == 1
    assert score(["a", "a", "b"], ["a"], "recall@3") == 1
    # The item after a repeated one keeps rank 3; moving it up would score 0.63, not 0.5.
    assert score(["x", "x", "b"], ["b"], "ndcg@3") == 1 / math.log2(4) == 0.5


def test_verdict_uses_the_measured_loss(tmp_path):
    ref = {"a": rows(1000)}  # 200 hits
    lost = {"a": rows(1000, lambda i: i % 5 == 0 and i >= 50)}  # 190 hits: 5% lost
    assert run(tmp_path, ref, ref, max_loss_pct=0)["verdict"] == "PASS"
    # Losing exactly the bound passes. In binary floats this loss is 5.000000000000004.
    report = run(tmp_path, ref, lost, max_loss_pct=5)
    assert report["verdict"] == "PASS" and report["relative_loss_pct"] == {"a": 5}
    report = run(tmp_path, ref, lost, max_loss_pct=4.9999)
    assert report["verdict"] == "FAIL"
    assert report["splits"]["a"]["reason"] == "relative_loss_exceeds_gate"


def test_every_split_must_pass(tmp_path):
    ref = {"a": rows(1000), "b": rows(1000)}
    # A large gain on a does not pay for a loss on b.
    mixed = {"a": rows(1000, lambda i: i % 5 < 2), "b": rows(1000, lambda i: i % 5 == 0 and i > 99)}
    report = run(tmp_path, ref, mixed)
    assert report["verdict"] == "FAIL"
    assert report["relative_loss_pct"] == {"a": -100, "b": 10}


def test_a_fail_beats_missing_evidence_which_beats_a_pass(tmp_path):
    ref = {"a": rows(100), "b": rows(100)}
    none = rows(100, lambda i: False)
    report = run(tmp_path, ref, {"a": none, "b": rows(99)})
    assert report["verdict"] == "FAIL"
    assert report["relative_loss_pct"] == {"a": 100, "b": None}
    assert run(tmp_path, ref, {"a": rows(100), "b": rows(99)})["verdict"] == "INCONCLUSIVE"
    assert run(tmp_path, ref, {"a": rows(100)})["verdict"] == "INCONCLUSIVE"


def test_reported_metrics_do_not_decide(tmp_path):
    ref = {"a": rows(1000)}
    lower = {"a": [{**r, "items": r["items"][1:] + r["items"][:1]} for r in rows(1000)]}
    report = run(tmp_path, ref, lower, gate="hr@10")
    assert report["splits"]["a"]["metrics"]["hr@5"]["relative_loss_pct"] == 100
    assert report["verdict"] == "PASS"
    assert run(tmp_path, ref, lower)["verdict"] == "FAIL"  # ndcg@10 sees the lower rank
    # A zero reference score is invalid evidence for the gate only.
    report = run(tmp_path, lower, ref, gate="hr@10")
    assert report["splits"]["a"]["metrics"]["hr@5"]["relative_loss_pct"] is None
    assert report["verdict"] == "PASS"
    assert run(tmp_path, lower, ref, gate="hr@5")["verdict"] == "INCONCLUSIVE"


def test_a_shared_semantic_id_is_one_item(tmp_path):
    # Catalog items 0 and 1 are different items with one semantic ID.
    shared = "<a_1><b_2><c_3>"
    catalog = [shared, shared, "x", *(f"o{j}" for j in range(9))]
    ref = {"a": [{**r, "targets": [shared], "items": [shared, *r["items"][1:]]} for r in rows(100)]}
    # The repeated x keeps rank 2. Ranks 3 and 4 stand for items 0 and 1. Even if item 1 is the
    # true one, the hit counts at rank 3: 0.5. An item lookup would give 1/log2(5), 0.43.
    again = {"a": [{**r, "items": ["x", "x", shared + "\n", shared, *r["items"][4:]]}
                   for r in ref["a"]]}
    split = run(tmp_path, ref, again, catalog=catalog)["splits"]["a"]
    assert split["metrics"]["ndcg@10"]["reference"] == 1
    assert split["metrics"]["ndcg@10"]["candidate"] == 0.5
    assert split["candidate"]["invalid_item_rate"] == 0
    assert split["candidate"]["repeated_item_rate"] == 0.2


def test_invalid_and_repeated_items_are_misses_and_are_reported(tmp_path):
    bad = {"a": [{**r, "items": ["title 0", "", "o1", "o1", *r["items"][4:]]} for r in rows(100)]}
    report = run(tmp_path, {"a": rows(100)}, bad)
    assert report["verdict"] == "FAIL"
    assert report["splits"]["a"]["candidate"] == {
        "sha256": sha256(tmp_path / "cand-a.json"),
        "invalid_item_rate": 0.2, "repeated_item_rate": 0.1}


@pytest.mark.parametrize("break_it", [
    lambda c: c[:99], lambda c: [*c, c[0]], lambda c: [*c[:99], {**c[99], "id": 100}],
    lambda c: [{**r, "items": r["items"][:9]} for r in c],
    lambda c: [{**r, "items": "abc"} for r in c], lambda c: [{**r, "targets": ["o1"]} for r in c],
    lambda c: [{"id": r["id"]} for r in c], lambda c: "text",
], ids=["missing row", "repeated row", "other row", "short list", "no list", "other target",
        "no items", "no rows"])
def test_broken_evidence_is_inconclusive(tmp_path, break_it):
    report = run(tmp_path, {"a": rows(100)}, {"a": break_it(rows(100))})
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["splits"]["a"]["reason"] == "incomplete_or_invalid_quality_evidence"


@pytest.mark.parametrize("change", [
    {"reference_sha256": "0"}, {"catalog_sha256": "0"}, {"rows": 101},
    {"used": {**CONDITIONS, "beam_width": 5}},
    {"plan": {"evaluator_identity": {"validators/ranking.py": "0"}}}])
def test_changed_inputs_are_inconclusive(tmp_path, change):
    ref = {"a": rows(100)}
    assert run(tmp_path, ref, ref)["verdict"] == "PASS"
    assert run(tmp_path, ref, ref, **change)["verdict"] == "INCONCLUSIVE"


def test_unusable_references_are_inconclusive(tmp_path):
    zero = {"a": rows(100, lambda i: False)}
    assert run(tmp_path, zero, {"a": rows(100)})["verdict"] == "INCONCLUSIVE"
    foreign = {"a": [{**r, "targets": ["y"], "items": ["y", *r["items"][1:]]} for r in rows(100)]}
    assert run(tmp_path, foreign, foreign)["verdict"] == "INCONCLUSIVE"


@pytest.mark.parametrize("change, detail", [
    *(({"max_loss_pct": bound}, "max_loss_pct must be a number")
      for bound in (None, "3", True, -1, 100, float("nan"))),
    ({"gate": "hr"}, "is not hr@K"), ({"gate": "mrr@10"}, "is not hr@K"),
    ({"gate": "ndcg@11"}, "more items than a row holds"), ({"rows": 0}, "positive integers"),
    ({"conditions": {}}, "Freeze the split's inputs")], ids=str)
def test_an_unusable_split_plan_is_inconclusive(tmp_path, change, detail):
    same = {"a": rows(100)}
    split = run(tmp_path, same, same, **change)["splits"]["a"]
    assert split["verdict"] == "INCONCLUSIVE" and detail in split["detail"]


def test_a_missing_bound_is_inconclusive(tmp_path):
    same = {"a": rows(100)}
    frozen = run(tmp_path, same, same)["plan"]
    del frozen["splits"]["a"]["max_loss_pct"]
    split = run(tmp_path, same, same, plan=frozen)["splits"]["a"]
    assert split["verdict"] == "INCONCLUSIVE" and split["detail"] == "KeyError: 'max_loss_pct'"


@pytest.mark.parametrize("plan", [{"splits": {}}, {"dataset": ""}], ids=str)
def test_a_plan_without_splits_or_dataset_is_refused(tmp_path, plan):
    with pytest.raises(ValueError):
        run(tmp_path, {"a": rows(100)}, {"a": rows(100)}, plan=plan)


@pytest.mark.parametrize("bound", [None, {
    "metric": "quality_passed", "comparator": "equal", "limit": 1, "unit": "boolean"}])
@pytest.mark.parametrize("candidate, status, reason", [
    (rows(100), "completed", None),
    (rows(100, lambda i: False), "candidate_failure", "candidate_check_rejected"),
    # Missing evidence must reach the missing-evidence branch, not a rejection.
    (rows(99), "infrastructure_failure", "missing_boolean_quality_evidence"),
], ids=["pass", "fail", "inconclusive"])
def test_report_maps_onto_the_project_harness(tmp_path, bound, candidate, status, reason):
    result = tmp_path / "execution/quality-candidate/result.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps(run(tmp_path, {"a": rows(100)}, {"a": candidate})))
    checked = inspect_project_step(
        tmp_path, {"quality_key": "quality_passed", "metric_key": "unused",
                   "quality_benchmark": DATASET, "quality_bound": bound},
        {"id": "quality-candidate", "phase": "quality", "side": "candidate"},
        {"status": "completed"})
    assert (checked["status"], checked.get("reason")) == (status, reason)


def test_planted_faults_on_the_minionerec_baseline_ranks(tmp_path):
    """The faults, row counts and losses of issue #1855, on the ranks of a full saved run."""
    fillers = [f"o{j}" for j in range(50)]
    ref, moved, wrong = {}, {}, {}
    for name, ranks in json.loads(RANKS.read_text())["splits"].items():
        rng = random.Random(0)
        ref[name], moved[name], wrong[name] = [], [], []
        for i, code in enumerate("".join(ranks)):
            items = list(fillers)
            if code != ".":
                items[string.ascii_letters.index(code)] = "t"
            row = {"id": i, "targets": ["t"], "items": items}
            ref[name].append(row)
            moved[name].append({**row, "items": items[10:] + items[:10]}
                               if rng.random() < 0.1 else row)
            wrong[name].append({**row, "items": items[:10] + [f"wrong{j}" for j in range(40)]})
    assert {name: len(data) for name, data in ref.items()} == {
        "Office_Products": 4866, "Industrial_and_Scientific": 4533}
    frozen = {"catalog": ["t", *fillers], "gate": "ndcg@50", "reported": ["hr@10", "hr@50"],
              "items_per_row": 50, "max_loss_pct": 4}
    assert run(tmp_path, ref, ref, **frozen)["verdict"] == "PASS"
    for fault, losses in ((moved, (6.87, 4.34)), (wrong, (11.27, 13.63))):
        report = run(tmp_path, ref, fault, **frozen)
        assert [s["verdict"] for s in report["splits"].values()] == ["FAIL", "FAIL"]
        assert list(report["relative_loss_pct"].values()) == pytest.approx(losses, abs=0.005)
