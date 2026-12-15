"""Default Find and Read project only scoped text from currently permitted pins."""

import json
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256

import pytest

from inferrsi.knowledge.atomic.channels import ChannelRegistry
from inferrsi.knowledge.atomic.decision_cards import DecisionSource
from inferrsi.knowledge.atomic.decision_view import DecisionReader, RecordPin
from inferrsi.knowledge.atomic.json import stable_json
from inferrsi.knowledge.atomic.knowledge_find import (
    Corpus,
    Document,
    find,
    load_documents,
    pinned_find_source,
    rank,
)
from inferrsi.knowledge.atomic.ranking_policy import DEFAULT_RANKING_POLICY
from tests.knowledge.test_eligibility import END, NOW, TARGET, report
from tests.knowledge.test_record_contract import DEADLINE, action, edge, key, record, snapshot


def authority(*rows):
    index = snapshot(*rows)
    sources = {}
    pins = []
    for row in rows:
        ref = key(row)[0]
        raw = json.dumps(row, indent=2, ensure_ascii=False).encode()
        sources[ref] = raw
        verified = frozenset(item.revision for item in index.values() if item.key[0] == ref)
        pins.append(RecordPin(ref, f"rev-{len(pins)}", sha256(raw).hexdigest(), verified))

    def authorized(generation, pin):
        return sources.get(pin.ref) if generation == "G1" else None

    return DecisionReader("G1", tuple(pins), authorized), sources


def shared():
    row, basis = record(), record("basis")
    row["claims"] = []
    basis["claims"][0]["description"] = "Unselected raw source text"
    row["title"] = row["summary"] = "Stale recommendation (15.80%)"
    row["recommendations"] = [
        dict(action(edge(basis)), id=letter, text=text, limitations=["单次验证，不能外推"])
        for letter, text in (("a", "检视分片"), ("b", "Stale 15.80%"), ("c", "Check cache."))
    ]
    row["recommendations"][1]["review"]["recheck_by"] = DEADLINE
    row["validation_plan"] = ["Inject stale step 15.80%"]
    row["downstream_impact"] = "Inject stale impact 15.80%"
    row["skill_documents"] = {"translated": "Inject stale skill 15.80%"}
    return row, basis


def read(reader, row, *, purpose="action", target=TARGET, as_of=END, **options):
    return reader.read(key(row)[0], target=target, purpose=purpose, as_of=as_of, **options)


def test_receipt_time_keeps_the_exact_byte_budget_until_the_deadline():
    row, basis = shared()
    reader, _ = authority(row, basis)
    whole = END - timedelta(seconds=1)
    exact = read(reader, row, as_of=whole)
    last = read(reader, row, as_of=END - timedelta(microseconds=1), max_bytes=len(exact.body))
    assert last.body == exact.body
    assert last.receipt["sha256"] == sha256(exact.body).hexdigest()
    assert [item["id"] for item in last.receipt["delivered"]] == ["a", "b", "c"]
    expired = read(reader, row, as_of=END, max_bytes=len(exact.body))
    assert [item["id"] for item in expired.receipt["delivered"]] == ["a", "c"]
    assert expired.receipt["as_of"] == DEADLINE


def test_shared_projection_verifies_actual_bytes_once_per_source_and_never_copies_extras():
    row, basis = shared()
    reader, sources = authority(row, basis)
    result = read(reader, row)
    view = json.loads(result.body)
    assert [i["id"] for i in view["items"]] == ["a", "c"]
    assert view["warnings"] == [{"ref": key(row)[0], "id": "b", "reasons": ["expired"]}]
    assert "15.80%" not in result.body.decode() and b"Unselected" not in result.body
    assert result.body == stable_json(view)
    assert view["items"][0]["limitations"] == ["单次验证，不能外推"]
    assert view["items"][1]["pointer"] == "/recommendations/2"
    support, = view["items"][1]["requires"]
    assert support["ref"] == key(basis)[0]
    assert support["item_revision"] == snapshot(basis)[key(basis)].revision
    assert support["evidence"][0]["commit"] == "a" * 40
    assert support["when"] == [basis["when"], {"backend": "ascend"}]
    receipt = result.receipt
    assert receipt["binding"]["target_sha256"] == sha256(stable_json(TARGET)).hexdigest()
    assert receipt["binding"]["revision"] == "rev-0"
    assert receipt["as_of"] == DEADLINE
    assert receipt["bytes"] == len(result.body) > len(result.body.decode())
    assert receipt["sha256"] == sha256(result.body).hexdigest()
    assert receipt["sources"] == [pin.identity() for pin in reader.pins]
    for source in receipt["sources"]:
        assert source["sha256"] == sha256(sources[source["ref"]]).hexdigest()
    assert result.matches(read(reader, row))
    assert not replace(result, body=b"fake").matches(read(reader, row))
    forged = deepcopy(receipt)
    forged["delivered"][0]["id"] = "b"
    assert not replace(result, receipt=forged).matches(read(reader, row))


def test_direct_read_only_opens_reachable_pins_once_and_renews_grants():
    row, basis = shared()
    reader, sources = authority(record("unrelated"), row, basis)
    opened = []

    def checked(generation, pin):
        opened.append(pin.ref)
        return sources.get(pin.ref)

    reader = replace(reader, open_record=checked)
    assert read(reader, row).receipt["delivered"]
    assert opened == [key(row)[0], key(basis)[0]]
    opened.clear()
    assert read(reader, record("missing")) is None and not opened
    del sources[key(row)[0]]
    assert read(reader, row) is None
    assert opened == [key(row)[0]]
    with pytest.raises(ValueError, match="Duplicate Record pin"):
        read(replace(reader, pins=reader.pins * 2), row)


def test_complete_original_requires_authority_for_transitive_edges():
    row, disputed, basis, latest = map(record, ("old", "disputed", "basis", "latest"))
    basis["claims"][0]["review"].update(state="superseded", replaced_by=edge(latest))
    disputed["recommendations"] = [action(edge(basis))]
    disputed["recommendations"][0]["review"].update(state="disputed")
    row["recommendations"] = [action(edge(row))]
    row["recommendations"][0]["review"].update(
        state="superseded", replaced_by=edge(disputed, "audit"),
    )
    reader, sources = authority(row, disputed, basis, latest)
    assert reader.allows_original(key(row)[0])
    del sources[key(latest)[0]]
    for dependent in (row, disputed, basis):
        assert not reader.allows_original(key(dependent)[0])
    assert read(reader, disputed) is None
    assert read(reader, row, purpose="mechanism").receipt["delivered"]


def test_full_item_and_its_limits_are_indivisible_even_at_utf8_budget_boundaries():
    row, basis = shared()
    row["recommendations"] = row["recommendations"][:1]
    reader, _ = authority(row, basis)
    original = read(reader, row)
    size = len(original.body)
    for budget in (0, len("检视分片".encode()), size - 1, size, size + 1):
        result = read(reader, row, max_bytes=budget)
        assert result.receipt["bytes"] == len(result.body) <= budget
        if budget < size:
            assert result.body == b"" and not result.receipt["delivered"]
            assert result.receipt["omitted"] == 1
        else:
            assert result.body == original.body
    for bad in (True, -1, 0.5):
        with pytest.raises(ValueError, match="budget"):
            read(reader, row, max_bytes=bad)


def test_read_requires_unchanged_binding_and_renews_permission_and_time():
    row, basis = shared()
    reader, sources = authority(row, basis)
    corpus = Corpus(reader.documents(target=TARGET, purpose="action", as_of=NOW))
    hit, = find("cache", corpus, pin_material=True, explain=True)["items"]
    binding = hit["decision_receipt"]["binding"]
    assert [i["id"] for i in hit["decision_view"]["items"]] == ["a", "b", "c"]
    assert "read_args" not in hit and "material_read_args" not in hit
    hit["decision_receipt"]["delivered"].clear()
    assert find("cache", corpus)["items"][0]["decision_receipt"]["delivered"]
    assert "15.80%" not in read(reader, row, registered=binding).body.decode()
    for changes in ({"purpose": "effect"}, {"target": dict(TARGET, hardware="910B")}):
        with pytest.raises(ValueError, match="Repeat Find"):
            read(reader, row, registered=binding, **changes)
    for change in ({"generation": "G2"}, {"revision": "rev-1"}, {"policy_version": True}):
        with pytest.raises(ValueError, match="Repeat Find"):
            read(reader, row, registered=dict(binding, **change))
    assert read(replace(reader, generation="G2"), row, registered=binding) is None
    sources.pop(key(basis)[0])
    assert read(reader, row, registered=binding) is None
    assert reader.documents(target=TARGET, purpose="action", as_of=NOW) == []
    sources.clear()
    assert read(reader, row) is None


def test_mixed_permissions_hide_a_dependency_before_scoring_without_losing_other_actions():
    row, basis = shared()
    row["recommendations"].append(
        dict(action(), id="standalone", text="Independent", evidence_refs=["source"]),
    )
    reader, sources = authority(row, basis)
    del sources[key(basis)[0]]
    corpus = Corpus(reader.documents(target=TARGET, purpose="action", as_of=NOW))
    assert not rank("cache stale 检视", corpus)[2]
    result = find("independent", corpus, explain=True)
    assert [i["id"] for i in result["items"][0]["decision_view"]["items"]] == ["standalone"]
    assert b"15.80%" not in stable_json(result) and b"basis" not in stable_json(result)
    assert read(reader, row).receipt["sources"] == [reader.pins[0].identity()]


def test_rank_then_filter_for_both_pinned_and_direct_mixed_search():
    old, new, basis = record("old"), record("new"), record("basis")
    old["title"] = "Shards Shards Shards"
    new["summary"] = "Shards"
    for row in (old, new):
        row["recommendations"] = [action(edge(basis))]
    old["recommendations"][0]["review"]["recheck_by"] = DEADLINE
    reader, _ = authority(old, new, basis)
    case = Document("case", "case", "approved", None, "Case", "", {"body": "shards"})
    corpus = Corpus([*reader.documents(target=TARGET, purpose="action", as_of=END), case])
    expected = [corpus.documents[row[2]].identity for row in rank("shards", corpus)[2]]
    assert expected[0] == old["id"]
    assert set(expected[1:]) == {new["id"], "case"}

    def render(document, score, tokens, cards):
        assert document.kind == "case"
        return document.view(score=score)

    for limit in (1, 2):
        result = find("shards", corpus, limit=limit, explain=True, decision_cards=True,
                      render=render)
        source = pinned_find_source("shards", corpus, limit=limit, explain=True,
                                    ranking_policy=DEFAULT_RANKING_POLICY, render=render)
        tokens, expanded, ranked = source.rank()
        pinned = source.project(tokens, expanded, len(ranked), ranked[:limit])
        for actual in (pinned, result):
            assert [h["id"] for h in actual["items"]] == expected[1:1 + limit]
            assert actual["warnings"] == [{
                "ref": key(old)[0], "id": "audit", "reasons": ["expired"],
            }]
            assert actual["matched"] == 2
            assert actual["candidates_scanned"] == limit + 1
            assert b"material_read_args" not in stable_json(actual)


@pytest.mark.parametrize("limit", [1, 2])
def test_find_scans_past_unreadable_material_and_only_warns_through_the_last_slot(limit):
    old, new, tail, basis = (record(name) for name in ("old", "new", "tail", "basis"))
    for row in (old, new, tail):
        row["recommendations"] = [action(edge(basis))]
    for row in (old, tail):
        row["recommendations"][0]["review"]["recheck_by"] = DEADLINE
    old["title"] = "Shards"
    new["summary"] = "Shards"
    reader, sources = authority(old, new, tail, basis)
    unreadable = Document("missing", "case", "approved", None, "Shards", "",
                          {"title": "shards shards shards"}, qualified="checkout:missing")
    docs = reader.documents(target=TARGET, purpose="action", as_of=END, clock=lambda: END)
    corpus = Corpus([unreadable, *docs])
    assert [corpus.documents[r[2]].identity for r in rank("shards", corpus)[2]] == [
        "missing", old["id"], new["id"], tail["id"],
    ]

    displayed = find("shards", corpus, limit=1)
    assert displayed["items"][0]["unreadable"]
    assert displayed["candidates_scanned"] == 1 and "warnings" not in displayed

    omitted = [{"id": "prior"}]
    result = find("shards", corpus, limit=limit, pin_material=True, unreadable_hits=omitted)
    assert [hit["id"] for hit in omitted] == ["prior", "missing"]
    assert [hit["id"] for hit in result["items"]] == [new["id"]]
    assert result["matched"] == 2
    assert result["warnings"] == [
        {"ref": key(row)[0], "id": "audit", "reasons": ["expired"]}
        for row in (old, tail)[:limit]
    ]
    assert result["candidates_scanned"] == (3 if limit == 1 else 4)

    # This pin supports a warning only. The selected action remains available.
    del sources[key(old)[0]]
    with pytest.raises(ValueError, match="Repeat Find"):
        find("shards", corpus, limit=limit, pin_material=True, unreadable_hits=[])


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("change", ["expired", "revoked"])
def test_mixed_find_checks_earlier_hits_after_rendering_the_last_preview(pinned, change):
    row, basis = shared()
    row["title"] = "Cache"
    reader, sources = authority(row, basis)
    clock = [NOW]
    docs = reader.documents(target=TARGET, purpose="action", as_of=NOW, clock=lambda: clock[0])
    case = Document("slow", "case", "approved", None, "Case", "", {"body": "cache"})
    corpus = Corpus([*docs, case])
    ordered = [corpus.documents[r[2]].identity for r in rank("cache", corpus)[2]]
    assert ordered == [row["id"], case.identity]

    def render(document, score, tokens, cards):
        assert document is case
        if change == "revoked":
            del sources[key(basis)[0]]
        else:
            clock[0] = END
        return document.view(score=score)

    with pytest.raises(ValueError, match="Repeat Find"):
        if pinned:
            source = pinned_find_source("cache", corpus, limit=2, explain=True,
                                        ranking_policy=DEFAULT_RANKING_POLICY, render=render)
            tokens, expanded, ranked = source.rank()
            source.project(tokens, expanded, len(ranked), ranked)
        else:
            find("cache", corpus, limit=2, render=render)


def test_find_rechecks_warning_only_results_after_external_lookup(monkeypatch):
    row, basis = shared()
    row["recommendations"] = row["recommendations"][1:2]
    reader, sources = authority(row, basis)
    corpus = Corpus(reader.documents(target=TARGET, purpose="action", as_of=END, clock=lambda: END))

    def lookup(*args, **kwargs):
        del sources[key(basis)[0]]
        return []

    monkeypatch.setattr("inferrsi.knowledge.atomic.channels.search_channels", lookup)
    registry = ChannelRegistry([object()], declared_backend="ascend")
    with pytest.raises(ValueError, match="Repeat Find"):
        find("stale", corpus, registry=registry)
    assert key(basis)[0] not in sources


def test_find_reopens_shared_sources_once_and_dates_all_hits_after_the_last_open():
    row, basis = shared()
    other = record("other")
    other["recommendations"] = [dict(action(edge(basis)), text="Cache")]
    reader, sources = authority(row, other, basis)
    clock, opened = [NOW], []
    expire = False

    def checked(generation, pin):
        opened.append(pin.ref)
        if expire and len(opened) == 3:
            clock[0] = END
        return sources[pin.ref]

    reader = replace(reader, open_record=checked)
    corpus = Corpus(reader.documents(
        target=TARGET, purpose="action", as_of=NOW, clock=lambda: clock[0],
    ))
    opened.clear()
    hits = find("cache", corpus, limit=2)["items"]
    assert {hit["id"] for hit in hits} == {row["id"], other["id"]}
    assert len(opened) == 3 and set(opened) == set(sources)
    opened.clear()
    expire = True
    with pytest.raises(ValueError, match="Repeat Find"):
        find("cache", corpus, limit=2)
    assert clock[0] == END
    assert len(opened) == 3 and set(opened) == set(sources)


def test_deferred_find_retries_when_the_last_action_or_its_warning_disappears():
    row, basis = shared()
    row["recommendations"] = row["recommendations"][1:2]
    reader, sources = authority(row, basis)
    clock = [NOW]

    def ranked():
        corpus = Corpus(reader.documents(
            target=TARGET, purpose="action", as_of=clock[0], clock=lambda: clock[0],
        ))
        source = pinned_find_source(
            "stale", corpus, limit=1, explain=True, ranking_policy=DEFAULT_RANKING_POLICY,
            render=None,
        )
        tokens, expanded, matches = source.rank()
        return matches, lambda: source.project(tokens, expanded, len(matches), matches)

    hits, project = ranked()
    assert len(hits) == 1
    clock[0] = END
    with pytest.raises(ValueError, match="Record changed during Find. Repeat Find"):
        project()
    hits, warnings = ranked()
    assert hits == []
    assert warnings()["warnings"] == [{"ref": key(row)[0], "id": "b", "reasons": ["expired"]}]
    del sources[key(basis)[0]]
    with pytest.raises(ValueError, match="Record changed during Find. Repeat Find"):
        warnings()


def test_dispute_keeps_two_citations_but_not_advice_or_raw_review():
    row, basis = shared()
    row["recommendations"] = row["recommendations"][:1]
    claim = basis["claims"][0]
    claim["review"].update(state="disputed", reason="Private reviewer detail")
    basis["sources"].append(dict(basis["sources"][0], id="contrary", commit="b" * 40))
    claim["evidence_refs"].append("contrary")
    reader, _ = authority(row, basis)
    result = read(reader, row)
    view = json.loads(result.body)
    assert not view["items"]
    warning, = view["warnings"]
    assert warning["reasons"] == ["disputed"]
    assert [source["commit"] for source in warning["evidence"]] == ["a" * 40, "b" * 40]
    assert b"Private" not in result.body and b"Unselected" not in result.body
    assert "检视" not in result.body.decode()


def test_effect_question_on_a_historical_observation_identifies_the_measurement_gap():
    row = report()
    row["claims"][0]["limitations"] = ["Only a single warm request. No quality comparison."]
    reader, _ = authority(row)
    old = json.loads(read(reader, row, purpose="observation").body)
    assert old["items"][0]["restrictions"] == ["historical_only"]
    assert old["items"][0]["limitations"] == row["claims"][0]["limitations"]
    assert "15.80%" in old["items"][0]["text"]
    for purpose in ("effect", "quality"):
        result = read(reader, row, target=dict(TARGET, engine_version="0.30.0"), purpose=purpose)
        assert not result.receipt["delivered"]
        assert b"15.80%" not in result.body and b"missing_measurement" in result.body


def test_unscoped_record_qualifiers_cannot_be_silently_lost_from_a_dependency():
    row, basis = shared()
    basis["limitations"] = ["Do not generalize", "Another 15.80%"]
    reader, _ = authority(row, basis)
    result = read(reader, row)
    assert not result.receipt["delivered"]
    assert b"unscoped_limits" in result.body and b"15.80%" not in result.body


def test_no_raw_projection_without_authority_and_no_substitution_under_the_same_pin():
    row = record()
    doc, = load_documents(kinds=("record",), records=[row])
    assert not find("cache", Corpus([doc]))["items"]
    with pytest.raises(ValueError, match="scoped"):
        doc.view(score=1, read_args=("read", key(row)[0], "--material"))
    with pytest.raises(ValueError, match="scoped"):
        DecisionSource(key(row)[0], "rev-0", "record", None, "record.json", row).project()
    reader, sources = authority(row)
    sources[key(row)[0]] += b" "
    with pytest.raises(ValueError, match="pin"):
        read(reader, row, purpose="mechanism")
