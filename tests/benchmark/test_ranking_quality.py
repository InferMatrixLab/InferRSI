import io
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
    return [{"id": i, "targets": ["t"],
             "items": ["t" if hit(i) else "x", *(f"o{j}" for j in range(9))]} for i in range(n)]


def rows_with_target_at(ranks, n):
    fillers = [f"o{j}" for j in range(9)]
    return [{"id": i, "targets": ["t"],
             "items": [*fillers[:rank - 1], "t", *fillers[rank - 1:]] if rank else ["x", *fillers]}
            for i, rank in enumerate([*ranks, *[None] * (n - len(ranks))])]


def run(tmp_path, ref, cand, plan=(), used=CONDITIONS, ref_used=CONDITIONS, catalog=CATALOG,
        **split):
    known = tmp_path / "items.txt"
    semantic_id_title_number = (f"{item}\ttitle {n}\t{n}\n" for n, item in enumerate(catalog))
    known.write_text("".join(semantic_id_title_number) + "\n")
    paths = {"ref": {}, "cand": {}}
    for side, splits, conditions in (("ref", ref, ref_used), ("cand", cand, used)):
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


def test_an_item_after_a_repeated_one_keeps_its_rank():
    assert score(["x", "x", "b"], ["b"], "ndcg@3") == 1 / math.log2(4) == 0.5


def test_no_loss_passes_a_zero_bound(tmp_path):
    same = {"a": rows(1000)}
    assert run(tmp_path, same, same, max_loss_pct=0)["verdict"] == "PASS"


@pytest.mark.parametrize("gate", ["hr@10", "recall@10", "ndcg@10"])
@pytest.mark.parametrize("n, ref, cand", [
    (22, [1] * 20, [1] * 19), (1000, [1] * 200, [1] * 190), (22, [2] * 20, [2] * 19),
], ids=["19 of 20 hits in 22 rows", "190 of 200 hits in 1000 rows", "19 of 20 hits at rank 2"])
def test_a_loss_equal_to_the_bound_passes_and_a_lower_bound_fails(tmp_path, gate, n, ref, cand):
    ref, cand = ({"a": rows_with_target_at(ranks, n)} for ranks in (ref, cand))
    report = run(tmp_path, ref, cand, gate=gate, max_loss_pct=5)
    assert report["verdict"] == "PASS" and report["relative_loss_pct"] == {"a": 5}
    report = run(tmp_path, ref, cand, gate=gate, max_loss_pct=4.9999)
    assert report["verdict"] == "FAIL"
    assert report["splits"]["a"]["reason"] == "relative_loss_exceeds_gate"


def test_a_loss_just_above_the_bound_fails(tmp_path):
    ref, cand = ({"a": rows_with_target_at([1] * hits, 40)} for hits in (30, 29))
    assert run(tmp_path, ref, cand, max_loss_pct=3.33333333)["verdict"] == "FAIL"
    assert run(tmp_path, ref, cand, max_loss_pct=3.33333334)["verdict"] == "PASS"


def test_ndcg_equal_to_the_bound_through_other_ranks_passes(tmp_path):
    three_hits_at_rank_7_equal_one_at_rank_1 = [1] * 18 + [7] * 3
    ref, cand = ({"a": rows_with_target_at(ranks, 22)}
                 for ranks in ([1] * 20, three_hits_at_rank_7_equal_one_at_rank_1))
    report = run(tmp_path, ref, cand, max_loss_pct=5)
    assert report["verdict"] == "PASS" and report["relative_loss_pct"] == {"a": 5}


def test_a_gain_on_one_split_does_not_pay_for_a_loss_on_another(tmp_path):
    ref = {"a": rows(1000), "b": rows(1000)}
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
    assert run(tmp_path, ref, lower, gate="ndcg@10")["verdict"] == "FAIL"


def test_a_zero_reference_score_is_invalid_evidence_for_the_gate_only(tmp_path):
    ref = {"a": rows(1000)}
    lower = {"a": [{**r, "items": r["items"][1:] + r["items"][:1]} for r in rows(1000)]}
    report = run(tmp_path, lower, ref, gate="hr@10")
    assert report["splits"]["a"]["metrics"]["hr@5"]["relative_loss_pct"] is None
    assert report["verdict"] == "PASS"
    assert run(tmp_path, lower, ref, gate="hr@5")["verdict"] == "INCONCLUSIVE"


def test_two_catalog_items_with_one_semantic_id_hit_at_its_first_rank(tmp_path):
    shared = "<a_1><b_2><c_3>"
    catalog = [shared, shared, "x", *(f"o{j}" for j in range(9))]
    ref = {"a": [{**r, "targets": [shared], "items": [shared, *r["items"][1:]]} for r in rows(100)]}
    shared_id_at_ranks_3_and_4 = {"a": [
        {**r, "items": ["x", "x", shared + "\n", shared, *r["items"][4:]]} for r in ref["a"]]}
    split = run(tmp_path, ref, shared_id_at_ranks_3_and_4, catalog=catalog)["splits"]["a"]
    assert split["metrics"]["ndcg@10"]["reference"] == 1
    assert split["metrics"]["ndcg@10"]["candidate"] == 1 / math.log2(3 + 1)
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
    lambda c: [c[0], {**c[1], "id": True}, *c[2:]], lambda c: [c[0], {**c[1], "id": 1.0}, *c[2:]],
], ids=["missing row", "repeated row", "other row", "short list", "no list", "other target",
        "no items", "no rows", "id true for 1", "id 1.0 for 1"])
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


@pytest.mark.parametrize("planned, used, verdict", [
    (True, True, "PASS"), (True, 1, "INCONCLUSIVE"), (0, False, "INCONCLUSIVE"),
    (1, 1.0, "INCONCLUSIVE"), ([{"top_k": 1}], [{"top_k": True}], "INCONCLUSIVE"),
    (float("nan"), float("nan"), "INCONCLUSIVE")], ids=str)
def test_conditions_are_compared_with_their_json_types(tmp_path, planned, used, verdict):
    same = {"a": rows(100)}
    frozen = {**CONDITIONS, "setting": planned}
    for side in ("used", "ref_used"):
        sides = {"used": frozen, "ref_used": frozen, side: {"setting": used, **CONDITIONS}}
        assert run(tmp_path, same, same, conditions=frozen, **sides)["verdict"] == verdict


@pytest.mark.parametrize("name", ["items.txt", "ref-a.json", "cand-a.json"])
def test_hash_and_scores_come_from_one_read_of_each_file(tmp_path, monkeypatch, name):
    same = {"a": rows(100)}
    expected = run(tmp_path, same, same)
    replaced, original, reads = tmp_path / name, Path.open, []

    def replace_after_first_read(path, *args, **kwargs):
        if path != replaced or reads:
            return original(path, *args, **kwargs)
        with original(path, "rb") as stream:
            reads.append(stream.read())
        with original(path, "wb") as stream:
            stream.write(b"{}")
        return io.BytesIO(reads[0])

    monkeypatch.setattr(Path, "open", replace_after_first_read)
    report = assess(expected["plan"], {"a": tmp_path / "items.txt"},
                    {"a": tmp_path / "ref-a.json"}, {"a": tmp_path / "cand-a.json"})
    assert reads and report == expected and report["verdict"] == "PASS"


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
    *(({"conditions": conditions}, "conditions must be an object")
      for conditions in ({}, [], ["beam_width"], "beam_width 10", None))], ids=str)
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


@pytest.mark.parametrize("plan, detail", [
    ({"splits": {"a": {}}}, "dataset must"), ({"dataset": "", "splits": {"a": {}}}, "dataset must"),
    ({"dataset": DATASET}, "splits must"), ({"dataset": DATASET, "splits": {}}, "splits must"),
    ({"dataset": DATASET, "splits": ["a"]}, "splits must")], ids=str)
def test_a_plan_without_splits_or_dataset_is_refused(plan, detail):
    with pytest.raises(ValueError, match=detail):
        assess(plan, {}, {}, {})


@pytest.mark.parametrize("bound", [None, {
    "metric": "quality_passed", "comparator": "equal", "limit": 1, "unit": "boolean"}])
@pytest.mark.parametrize("candidate, status, reason", [
    (rows(100), "completed", None),
    (rows(100, lambda i: False), "candidate_failure", "candidate_check_rejected"),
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
