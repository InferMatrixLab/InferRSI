"""Audit mixed author snapshots without minting grants, item IDs or new observations."""

import json
from copy import deepcopy

import pytest

from tests.knowledge.test_eligibility import END, NOW
from tests.knowledge.test_lifecycle_inputs import commit, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tests.knowledge.test_record_contract import DEADLINE, action, edge, key, record
from tools.knowledge.lifecycle_inputs import RECORDS, Tree
from tools.knowledge.lifecycle_records import Records


def snapshot(*rows):
    for row in rows:
        put(RECORDS + row["id"] + ".json", row)
    return Records.load(Tree.load(commit()))


def test_legacy_rows_and_materials_are_traceable_without_fabricating_stable_ids(repo):
    row = record()
    row.pop("when")
    row.update(schema_version=1, claims=[], recommendations=["a", "a"],
               validation_plan=["check", "check"], downstream_impact=["diffusion"],
               translations={"a/b~c": {"title": "a"}}, skill_documents={"original": "a.md"})
    other = dict(row, id=record("source")["id"], claims=[{"description": "fact"}])
    records = snapshot(row, other)
    report = records.inventory(NOW)
    legacy = report[key(row)[0]]
    assert len(legacy["items"]) == 2
    assert [item["pointer"] for item in legacy["items"]] == [
        "/recommendations/0", "/recommendations/1"
    ]
    for item in legacy["items"]:
        assert item["id"] is None and item["reasons"] == ["legacy_unreviewed"]
        assert item["purpose"] == "action"
    assert len(legacy["sha256"]) == 64
    assert legacy["materials"] == [
        "/validation_plan/0", "/validation_plan/1", "/skill_documents/original",
        "/translations/a~1b~0c", "/downstream_impact/0",
    ]
    assert report[key(other)[0]]["items"][0]["purpose"] == "unknown"
    assert records.inventory(NOW) == report


def test_irrelevant_target_unknowns_do_not_hide_deadlines_or_imply_authorization(repo):
    row, basis = record(), record("basis")
    row["claims"] = []
    row["recommendations"] = [action(edge(basis))]
    basis["claims"][0]["review"].update(evidence="source", recheck_by=DEADLINE)
    records = snapshot(row, basis)
    for ref in key(row)[0], key(basis)[0]:
        clean, = records.inventory(NOW)[ref]["items"]
        assert clean["reasons"] == [] and "deliver" not in clean
        expired, = records.inventory(END)[ref]["items"]
        assert expired["reasons"] == ["expired"]
        changed, = records.inventory(NOW, changed_urls={basis["sources"][0]["url"]})[ref]["items"]
        assert changed["reasons"] == ["upstream_change"]
    assert expired["affected_actions"] == [edge(row, "audit")]
    assert expired["sources"] == ["/sources/0"]
    assert records.inventory(NOW)[ref]["items"] == [clean]


def test_audit_does_not_promote_observations_or_assume_measurements(repo):
    row = record()
    source = row["claims"][0]
    source.update(use="observation")
    source["review"].update(evidence="source", recheck_by=DEADLINE)
    row["recommendations"] = [action(edge(row))]
    row["claims"].append(dict(deepcopy(source), id="speed", use="effect"))
    row["claims"].append(dict(deepcopy(source), id="unverified", use="mechanism"))
    del row["claims"][2]["review"]["evidence"]
    items = snapshot(row).inventory(END)[key(row)[0]]["items"]
    assert items[0]["reasons"] == [] and items[0]["purpose"] == "observation"
    assert items[1]["reasons"] == ["expired", "missing_measurement"]
    assert items[2]["reasons"] == ["unverified_source", "expired"]
    assert items[3]["reasons"] == ["expired"]


def test_audit_reuses_build_and_transition_checks(repo):
    row, basis = record(), record("basis")
    row["recommendations"] = [action(edge(basis))]
    with pytest.raises(ValueError, match="unresolved claim"):
        snapshot(row)
    previous = snapshot(row, basis)
    row["recommendations"] = [action(edge(row))]
    current = snapshot(row, basis)
    with pytest.raises(ValueError, match="unreviewed dependency"):
        current.check_against(previous)
    put(RECORDS + "nested/README.md", b"Unexpected")
    with pytest.raises(ValueError, match="Unexpected"):
        snapshot(row, basis)


def test_review_only_follows_used_sources_and_retains_replacement_edges(repo):
    row, old, latest = record(), record("old"), record("latest")
    row["claims"] = []
    row["recommendations"] = [action(edge(old))]
    row["recommendations"][0]["review"]["state"] = "disputed"
    old["claims"][0]["review"].update(state="superseded", replaced_by=edge(latest))
    latest["claims"][0]["review"]["evidence"] = "source"
    latest["sources"].append(dict(latest["sources"][0], id="other", url="https://example.org/b"))
    latest.update(validation_plan=[], limitations=["not scoped to the item"])
    records = snapshot(row, old, latest)
    report = records.inventory(NOW, changed_urls={"https://example.org/b"})
    retired, = report[key(old)[0]]["items"]
    assert retired["replaced_by"] == edge(latest) and retired["next"] == "check_references"
    assert retired["affected_actions"] == [edge(row, "audit")]
    assert report[key(row)[0]]["items"][0]["reasons"] == ["disputed", "retired_basis"]
    assert report[key(latest)[0]]["items"][0]["reasons"] == ["unscoped_limits"]
    assert report[key(latest)[0]]["materials"] == []


def measurement(name, description, trial="1", arm="base", locator="results#1"):
    row = record(name)
    row["claims"][0].update(use="observation", description=description)
    row["sources"][0].update(url=f"https://example.org/{name}", locator=locator,
                             content_sha256="a" * 64,
                             trial={"project": "org/engine", "session": "7",
                                    "id": trial, "arm": arm})
    return row


def test_original_sample_is_shared_across_citations_rounding_and_derivations(repo):
    rows = [measurement("paper", "15.80%"), measurement("chart", "15.8%"),
            measurement("summary", "Another aggregation of the same samples"),
            measurement("candidate", "15.8%", arm="candidate", locator="results#2"),
            measurement("rerun", "15.8%", trial="2", locator="results#3")]
    records = snapshot(*rows)
    report = records.trials()
    assert not report["unconfirmed"] and report == records.trials()
    first, second = report["groups"]
    assert (first["id"], second["id"]) == ("1", "2")
    base, candidate = first["arms"]
    assert base["arm"] == "base" and candidate["arm"] == "candidate"
    assert {use["ref"] for use in base["citations"]} == {key(row)[0] for row in rows[:3]}
    assert second["arms"][0]["citations"] == [dict(edge(rows[-1]), pointer="/sources/0")]


def test_uncertain_source_and_disputed_trial_attribution_cannot_increase_repetitions(repo):
    original = measurement("paper", "15.8%")
    alias = measurement("alias", "15.8%", trial="2")
    conflict = measurement("conflict", "15.9%")
    conflict["sources"][0]["content_sha256"] = "b" * 64
    missing = measurement("unattributed", "15.8%")
    del missing["sources"][0]["trial"]
    other = measurement("commit", "15.8%")
    del other["sources"][0]["trial"], other["sources"][0]["content_sha256"]
    report = snapshot(original, alias, conflict, missing, other).trials()
    assert not report["groups"]
    reasons = [item["reason"] for item in report["unconfirmed"]]
    assert reasons.count("conflicting_attribution") == 3
    assert reasons.count("missing_identity_or_pin") == 2


@pytest.mark.parametrize("mutation", [
    lambda s: s.pop("content_sha256"),
    lambda s: s.update(trial=None),
    lambda s: s["trial"].pop("arm"),
    lambda s: s["trial"].update(status="open"),
    lambda s: s["trial"].update(arm=[]),
    lambda s: s["trial"].update(id=" 1"),
    lambda s: s["trial"].update(session=""),
])
def test_explicit_trial_requires_exact_identity_and_original_content_pin(mutation):
    row = measurement("bad", "15.8%")
    mutation(row["sources"][0])
    with pytest.raises(ValueError, match="trial"):
        Records.from_files({RECORDS + row["id"] + ".json": json.dumps(row).encode()})


def test_impact_retains_consumers_across_narrowing_reorder_and_removal(repo):
    row, basis = record(), record("basis")
    row["recommendations"] = [action(edge(basis))]
    basis["claims"].append(dict(deepcopy(basis["claims"][0]), id="second"))
    before = snapshot(row, basis)
    basis["claims"].reverse()
    ordered = snapshot(row, basis)
    assert ordered.impact(before) == []
    basis["claims"][1]["when"] = {"hardware": ["910B"]}
    narrowed = snapshot(row, basis)
    narrowed.check_against(before)
    impact, = narrowed.impact(before)
    assert impact["id"] == "kv" and impact["consumers"] == [edge(row, "audit")]
    assert impact["before"]["revision"] != impact["after"]["revision"]
    assert impact["before"]["purpose"] == impact["after"]["purpose"] == "mechanism"
    assert not impact["grant_changed"] and not impact["limits_changed"]
    grants = narrowed.impact(narrowed, {key(basis)[0]})
    assert len(grants) == 2 and all(entry["grant_changed"] for entry in grants)
    row["recommendations"] = []
    basis["limitations"] = ["Record-wide caution"]
    after = snapshot(row, basis)
    delta = after.impact(narrowed)
    assert [entry["id"] for entry in delta if entry["limits_changed"]] == ["kv", "second"]
    assert delta[0]["consumers"] == [edge(row, "audit")]
    assert delta[-1]["id"] == "audit" and delta[-1]["after"] is None
