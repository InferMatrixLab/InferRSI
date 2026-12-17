"""Session replay rechecks the original authorized sources at delivery time."""

import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic import knowledge_find, knowledge_operations, source_catalog
from inferrsi.knowledge.atomic.delivery import assemble_context_text
from inferrsi.knowledge.atomic.json import stable_json
from inferrsi.knowledge.atomic.knowledge_operations import (
    KnowledgeReader,
    service_body,
    service_resources,
)
from inferrsi.knowledge.atomic.ranking_policy import DEFAULT_RANKING_POLICY
from inferrsi.knowledge.atomic.read_contract import DecisionQuery
from tests.knowledge.test_decision_view import authority, shared
from tests.knowledge.test_eligibility import END, NOW, TARGET
from tests.knowledge.test_record_contract import DEADLINE, action, edge, key, record

QUERY = DecisionQuery(TARGET, "action")
OPTIONS = {"kinds": ("record",), "decision": QUERY, "limit": 1, "explain": True}


@pytest.fixture
def clock(monkeypatch):
    current = [NOW]
    monkeypatch.setattr(knowledge_operations, "_now", lambda: current[0])
    for module in (knowledge_operations, source_catalog):
        monkeypatch.setattr(module, "knowledge_records", lambda **kwargs: [])
    return current


def test_direct_and_ranked_contexts_resolve_the_same_current_view_and_budget(clock):
    row, basis = shared()
    auth, _ = authority(row, basis)
    reader = KnowledgeReader(decisions=auth)
    hit, = reader.find("cache", **OPTIONS)["items"]
    ref = key(row)[0]
    pins = {ref: "rev-0"}
    options = dict(cue="cache", limit=1, decision=QUERY,
                   registered={ref: deepcopy(hit["decision_receipt"])})
    clock[0] = END
    expected = reader.read_decision(ref, revision=pins[ref], decision=QUERY)
    body = stable_json(expected["decision_view"])
    assert [i["id"] for i in expected["decision_view"]["items"]] == ["a", "c"]
    assert [w["id"] for w in expected["decision_view"]["warnings"]] == ["b"]
    for budget in (len(body), len(body) - 1, 1, 100_000):
        direct = reader.collect(ids=[ref], revisions=pins, decision=QUERY, context_bytes=budget)
        packed = reader.pack_find_hits([hit], context_bytes=budget, **options)
        assert packed["items"] == direct["items"]
        assert packed["contexts"] == direct["contexts"]
        assert packed["context_bytes"] == direct["context_bytes"] <= budget
        assert all(needle not in stable_json((direct, packed))
                   for needle in (b"15.80%", b"Unselected", b"record.json"))
        if budget == 1:
            assert not packed["contexts"] and packed["context_bytes"] == 0
            assert packed["context_omissions"][0]["reason"] == "context_limit"
            continue
        ctx, = packed["contexts"]
        actual = ctx["content"].encode()
        assert actual == assemble_context_text(packed["contexts"]).encode()
        assert len(actual) == ctx["content_bytes"] == packed["context_bytes"]
        receipt = ctx["decision_receipt"]
        assert sha256(actual).hexdigest() == receipt["sha256"]
        explicit = reader.read_decision(ref, revision=pins[ref], decision=QUERY, max_bytes=budget)
        assert actual == stable_json(explicit["decision_view"])
        assert receipt == explicit["decision_receipt"]
        if budget < len(body):
            assert receipt["omitted"] == 1 and len(json.loads(actual)["items"]) == 2
        else:
            assert actual == body and not receipt["omitted"]


def test_collect_refuses_changed_hit_scope_original_or_expired_authority(clock):
    row, basis = shared()
    auth, sources = authority(row, basis)
    reader = KnowledgeReader(decisions=auth)
    hit, = reader.find("cache", **OPTIONS)["items"]
    ref = key(row)[0]
    options = dict(cue="cache", limit=1, decision=QUERY, context_bytes=100_000,
                   registered={ref: deepcopy(hit["decision_receipt"])})
    for changes in ({"decision": None}, {"registered": {}}, {"revisions": {ref: "old"}},
                    {"decision": replace(QUERY, purpose="effect")},
                    {"decision": replace(QUERY, target=dict(TARGET, hardware="910B"))}):
        with pytest.raises(ValueError, match="registered|Repeat Find"):
            reader.pack_find_hits([hit], **{**options, **changes})
    for field, value in (("authority", "store"), ("material_ref", ref), ("kind", "skill")):
        with pytest.raises(ValueError, match="Repeat Find"):
            reader.pack_find_hits([{**hit, field: value}], **options)
    forged = deepcopy(hit)
    forged["decision_view"]["items"][0]["text"] = "unreviewed"
    with pytest.raises(ValueError, match="registered receipt"):
        reader.pack_find_hits([forged], **options)
    with pytest.raises(ValueError, match="registered"):
        reader.pack_find_hits([{"material_ref": ref}], **options)
    with pytest.raises(ValueError, match="Repeat Find"):
        other = KnowledgeReader(decisions=replace(auth, generation="G2"))
        other.pack_find_hits([hit], **options)
    direct = dict(ids=[ref], revisions={ref: "rev-0"}, decision=QUERY, context_bytes=100_000)
    for kwargs in ({"material": True}, {"decision_cards": {ref: None}}):
        with pytest.raises(ValueError, match="raw"):
            reader.collect(**direct, **kwargs)
    assert reader.collect(**dict(direct, revisions={ref: "old"}))["no_match"]
    with pytest.raises(ValueError, match="unavailable"):
        reader.read_decision(ref, revision="old", decision=QUERY)
    sources.pop(key(basis)[0])
    with pytest.raises(ValueError, match="Repeat Find"):
        reader.pack_find_hits([hit], **options)
    assert not reader.collect(ids=[ref], decision=QUERY)["items"]


@pytest.mark.parametrize("mode", ["collect", "pack", "warning", "still_current"])
def test_final_context_rechecks_after_later_entries(clock, monkeypatch, mode):
    row, basis = shared()
    if mode == "warning":
        row["recommendations"] = row["recommendations"][1:2]
        row["recommendations"][0]["review"]["state"] = "disputed"
    auth, sources = authority(row, basis)
    legacy = dict(record("legacy"), schema_version=1, claims=[], recommendations=["Check layout"])
    monkeypatch.setattr(knowledge_operations, "knowledge_records", lambda **kwargs: [legacy])
    reader = KnowledgeReader(decisions=auth)
    ref, other = key(row)[0], key(legacy)[0]
    options = {"decision": QUERY, "context_bytes": 100_000}
    if mode == "pack":
        hit, = reader.find("cache", **OPTIONS)["items"]
        reader.records()
        raw = reader.read(other)
        ordinary = {"material_ref": other, "revision": raw.revision, "body_resource": "record.json"}
        original = knowledge_operations.candidate_contexts

        def pack(*args):
            result = original(*args)
            clock[0] = END
            return result

        monkeypatch.setattr(knowledge_operations, "candidate_contexts", pack)
        with pytest.raises(ValueError, match="Repeat Find"):
            reader.pack_find_hits([hit, ordinary], cue="cache", limit=2, **options,
                                  registered={ref: hit["decision_receipt"]})
    else:
        original = reader._read

        def read(qualified, revision):
            assert qualified == other
            if mode == "warning":
                del sources[key(basis)[0]]
            elif mode == "still_current":
                clock[0] = NOW.replace(hour=1, microsecond=1)
            else:
                clock[0] = END
            return original(qualified, revision)

        monkeypatch.setattr(reader, "_read", read)
        if mode == "still_current":
            result = reader.collect(ids=[ref, other], **options)
            context = result["contexts"][0]
            expected = reader.read_decision(
                ref, revision="rev-0", decision=QUERY, max_bytes=options["context_bytes"],
            )
            assert clock[0] != NOW
            assert context["decision_receipt"] == expected["decision_receipt"]
            assert context["content"].encode() == stable_json(expected["decision_view"])
            return
        with pytest.raises(ValueError, match="Repeat Find"):
            reader.collect(ids=[ref, other], **options)
    assert clock[0] == END or key(basis)[0] not in sources


@pytest.mark.parametrize("legacy_first", [True, False])
def test_pack_preserves_mixed_find_order_and_accounts_for_every_byte(clock, monkeypatch,
                                                                   legacy_first):
    row, basis = shared()
    auth, _ = authority(row, basis)
    reader = KnowledgeReader(decisions=auth)
    hit, = reader.find("cache", **OPTIONS)["items"]
    legacy = dict(record("legacy"), schema_version=1, claims=[], recommendations=["Check layout"])
    monkeypatch.setattr(knowledge_operations, "knowledge_records", lambda **kwargs: [legacy])
    reader = KnowledgeReader(decisions=auth)
    ref, other = key(row)[0], key(legacy)[0]
    reader.records()
    raw = reader.read(other)
    ordinary = {"material_ref": other, "revision": raw.revision, "body_resource": "record.json"}
    hits = [ordinary, hit] if legacy_first else [hit, ordinary]
    order = [other, ref] if legacy_first else [ref, other]
    options = dict(cue="cache", limit=2, decision=QUERY, registered={ref: hit["decision_receipt"]})
    clock[0] = END
    result = reader.pack_find_hits(hits, context_bytes=100_000, **options)
    contexts = result["contexts"]
    assert [ctx["ref"] for ctx in contexts] == order
    assert result["context_bytes"] == sum(ctx["content_bytes"] for ctx in contexts)
    assert b"15.80%" not in stable_json(result)
    assert raw.content["record.json"] in assemble_context_text(contexts).encode()
    budget = contexts[0]["content_bytes"]
    result = reader.pack_find_hits(hits, context_bytes=budget, **options)
    assert result["context_bytes"] == budget
    assert [ctx["ref"] for ctx in result["contexts"]] == order[:1]
    omission, = result["context_omissions"]
    assert omission["reason"] == "context_limit" and omission["ref"] == order[1]


@pytest.mark.parametrize("service", [True, False])
def test_read_rechecks_expiry_and_receipts_without_replaying_find_bytes(clock, tmp_path, service):
    row, basis = shared()
    auth, sources = authority(row, basis, record("irrelevant"))
    reader = KnowledgeReader(decisions=auth)
    destination = tmp_path / "session" if service else None
    hit, = reader.find("cache", retained_source=destination, **OPTIONS)["items"]
    assert "material_read_args" not in hit and "matched" not in hit
    assert [i["id"] for i in hit["decision_view"]["items"]] == ["a", "b", "c"]
    if service:
        retained = {p.parent.name: p.read_bytes() for p in destination.glob("*/*")}
        assert retained == {r["id"]: sources[key(r)[0]] for r in (row, basis)}
        assert not list(destination.rglob("record.json"))
    receipt = deepcopy(hit["decision_receipt"])
    options = dict(decision=QUERY, registered=receipt,
                   retained_source=destination / hit["id"] if service else None)
    clock[0] = END
    view, context = reader.read_hit(hit, **options)
    assert [i["id"] for i in view["decision_view"]["items"]] == ["a", "c"]
    assert b"15.80%" not in stable_json((view, context))
    assert b"Unselected" not in stable_json(context)
    body = context["content"].encode()
    assert body == stable_json(view["decision_view"])
    assert sha256(body).hexdigest() == context["decision_receipt"]["sha256"]
    assert context["content_bytes"] == len(body) == view["decision_receipt"]["bytes"]
    assert context["decision_receipt"]["sources"] == receipt["sources"]
    assert context["decision_receipt"]["as_of"] == DEADLINE != receipt["as_of"]
    short, trace = reader.read_hit(hit, **options, max_bytes=1)
    assert short["status"] == "over_budget" and short["decision_view"] is None
    assert trace["content_bytes"] == 0 and trace["content"] == ""
    for kwargs in ({"resource": "record.json"}, {"byte_range": (0, 40)}):
        with pytest.raises(ValueError, match="raw"):
            reader.read_hit(hit, **options, **kwargs)
    for changes in ({"decision": None}, {"registered": None},
                    {"decision": replace(QUERY, target=dict(TARGET, hardware="910B"))},
                    {"decision": replace(QUERY, purpose="effect")}):
        with pytest.raises(ValueError, match="registered|Repeat Find"):
            reader.read_hit(hit, **{**options, **changes})
    with pytest.raises(ValueError, match="Repeat Find"):
        KnowledgeReader(decisions=replace(auth, generation="G2")).read_hit(hit, **options)
    forged = deepcopy(hit)
    forged["decision_receipt"]["binding"]["revision"] = "other"
    with pytest.raises(ValueError, match="registered"):
        reader.read_hit(forged, **options)
    sources.pop(key(basis)[0])
    with pytest.raises(ValueError, match="unavailable"):
        reader.read_hit(hit, **options)


@pytest.mark.parametrize("service", [True, False])
def test_hit_samples_time_after_renewing_the_last_grant(clock, tmp_path, service):
    row, basis = shared()
    auth, _ = authority(row, basis)
    root = tmp_path / "snapshot" if service else None
    hit, = KnowledgeReader(decisions=auth).find("cache", retained_source=root, **OPTIONS)["items"]

    def reopen(generation, pin):
        raw = auth.open_record(generation, pin)
        if pin.ref == key(basis)[0]:
            clock[0] = END
        return raw

    reader = KnowledgeReader(decisions=replace(auth, open_record=reopen))
    view, context = reader.read_hit(
        hit, decision=QUERY, registered=hit["decision_receipt"],
        retained_source=root / hit["id"] if service else None,
    )
    assert view["decision_receipt"]["as_of"] == DEADLINE
    assert [i["id"] for i in json.loads(context["content"])["items"]] == ["a", "c"]


def test_replay_uses_only_approved_snapshot_even_if_live_sources_disappear(clock, tmp_path):
    row, basis = shared()
    auth, _ = authority(row, basis)
    root = tmp_path / "snapshot"
    hit, = KnowledgeReader(decisions=auth).find("cache", retained_source=root, **OPTIONS)["items"]
    options = dict(decision=QUERY, registered=hit["decision_receipt"],
                   retained_source=root / hit["id"])
    granted = set(auth.pins)
    original = replace(
        auth, authorize_retained=lambda generation, pin: generation == "G1" and pin in granted,
        open_record=lambda *_: pytest.fail("Read must not look up a new installation"),
    )
    replay = KnowledgeReader(decisions=original)
    view, _ = replay.read_hit(hit, **options)
    assert view["decision_receipt"] == hit["decision_receipt"]
    granted.remove(auth.pins[1])
    with pytest.raises(ValueError, match="unavailable"):
        replay.read_hit(hit, **options)


@pytest.mark.parametrize("damage", ["missing", "same-commit", "symlink"])
def test_invalid_retained_basis_withholds_only_dependent_actions(clock, tmp_path, damage):
    row, basis = shared()
    row["recommendations"].append(
        dict(action(), id="independent", text="Check layout", evidence_refs=["source"]),
    )
    auth, sources = authority(row, basis)
    reader = KnowledgeReader(decisions=auth)
    root = tmp_path / "snapshot"
    hit, = reader.find("cache", retained_source=root, **OPTIONS)["items"]
    path = root / basis["id"] / "reviewed.json"
    path.chmod(0o600)
    if damage == "same-commit":
        # The same parsed Record and upstream commit with a different byte digest.
        path.write_bytes(sources[key(basis)[0]] + b" ")
    else:
        path.rename(tmp_path / "other")
        if damage == "symlink":
            try:
                path.symlink_to(tmp_path / "other")
            except OSError:
                pytest.skip("Creating symlinks unavailable on this host")
    view, _ = reader.read_hit(hit, decision=QUERY, registered=hit["decision_receipt"],
                              retained_source=root / hit["id"])
    assert [i["id"] for i in view["decision_view"]["items"]] == ["independent"]
    assert "basis" not in json.dumps(view)


def test_retained_warning_keeps_its_replacement_pin_without_delivering_it(clock, tmp_path):
    row, old, latest, other = map(record, ("layout", "old", "latest", "other"))
    row["recommendations"] = [action(edge(row)), dict(action(edge(old)), id="dispute")]
    row["recommendations"][1]["review"]["state"] = "disputed"
    old["claims"][0]["review"].update(state="superseded", replaced_by=edge(latest))
    # An unrelated edge in the very same source must not expand the snapshot.
    old["claims"].append(dict(old["claims"][0], id="unused", review=dict(
        old["claims"][0]["review"], replaced_by=edge(other),
    )))
    latest["claims"][0]["description"] = "Replacement body is private"
    auth, sources = authority(row, old, latest, other)
    reader = KnowledgeReader(decisions=auth)
    root = tmp_path / "snapshot"
    hit, = reader.find("shards", retained_source=root, **OPTIONS)["items"]
    receipt = hit["decision_receipt"]
    options = dict(decision=QUERY, registered=receipt)
    direct = reader.read_hit(hit, **options)
    warning, = direct[0]["decision_view"]["warnings"]
    assert warning["id"] == "dispute" and warning["reasons"] == ["disputed", "retired_basis"]
    assert reader.read_hit(hit, retained_source=root / row["id"], **options) == direct
    assert direct[0]["decision_receipt"] == receipt
    assert receipt["sources"] == [pin.identity() for pin in auth.pins[:3]]
    assert {p.name for p in root.iterdir()} == {r["id"] for r in (row, old, latest)}
    assert b"Replacement body is private" not in stable_json((hit, direct))
    short, _ = reader.read_hit(hit, **options, max_bytes=receipt["bytes"] - 1)
    assert short["decision_receipt"]["omitted"] == 1
    assert short["decision_receipt"]["sources"] == [auth.pins[0].identity()]
    del sources[key(latest)[0]]
    reduced = reader.read_hit(hit, retained_source=root / row["id"], **options)
    assert reduced == reader.read_hit(hit, **options)
    assert not reduced[0]["decision_view"]["warnings"]
    assert reduced[0]["decision_receipt"]["sources"] == [auth.pins[0].identity()]


def test_service_filters_before_limit_and_retains_only_selected_bases(clock, tmp_path):
    old, first, second, basis = (record(k) for k in ("old", "first", "second", "basis"))
    for row in (old, first, second):
        row["recommendations"] = [action(edge(basis))]
    old["title"] = "Shards Shards Shards"
    old["recommendations"][0]["review"]["recheck_by"] = DEADLINE
    auth, _ = authority(old, first, second, basis)
    clock[0] = END
    reader = KnowledgeReader(decisions=auth)
    for limit in (1, 2):
        root = tmp_path / str(limit)
        result = reader.find("shards", retained_source=root, **{**OPTIONS, "limit": limit})
        assert result["matched"] == 2 and len(result["items"]) == limit
        assert result["candidates_scanned"] == limit + 1
        assert result["warnings"][0]["ref"] == key(old)[0]
        ids = {item["id"] for item in result["items"]}
        assert ids <= {first["id"], second["id"]}
        assert {path.name for path in root.iterdir()} == ids | {basis["id"]}


@pytest.mark.parametrize("service", [False, True])
@pytest.mark.parametrize("change", ["digest", "deadline", "revoked", "warning"])
def test_find_refuses_changed_inputs_between_ranking_and_publication(
    clock, tmp_path, service, change,
):
    row, basis = shared()
    if change == "warning":
        for item in row["recommendations"]:
            item["review"]["recheck_by"] = DEADLINE
        clock[0] = END
    auth, sources = authority(row, basis)
    root = tmp_path / "session" if service else None
    reader = KnowledgeReader(decisions=auth)
    source = reader.find_source(
        "cache", backend=None, repo=None, tier=None, scenario=None, revisions=None,
        ranking_policy=DEFAULT_RANKING_POLICY, retained_source=root, **OPTIONS,
    )
    tokens, expanded, ranked = source.rank()
    if change == "deadline":
        clock[0] = END
    elif change == "digest":
        sources[key(basis)[0]] += b" "
    else:
        if change == "warning":
            assert not ranked
        sources.pop(key(basis)[0])
    with pytest.raises(ValueError, match="Repeat Find"):
        source.project(tokens, expanded, len(ranked), ranked[:1])
    assert not list(tmp_path.iterdir())


def test_service_rechecks_deadlines_after_staging_before_a_second_publish_attempt(
    clock, tmp_path, monkeypatch,
):
    auth, _ = authority(*shared())
    reader = KnowledgeReader(decisions=auth)
    root = tmp_path / "session"
    original = Path.rename

    def publish(path, destination):
        if clock[0] == NOW:
            error = PermissionError("temporary lock")
            error.winerror = 32
            raise error
        return original(path, destination)

    def wait(delay):
        clock[0] = END

    monkeypatch.setattr(Path, "rename", publish)
    monkeypatch.setattr(knowledge_operations, "sleep", wait)
    with pytest.raises(ValueError, match="Repeat Find"):
        reader.find("cache", retained_source=root, **OPTIONS)
    assert clock[0] == END
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("winerror,attempts,success", [
    (5, 2, True), (32, 4, True), (32, 4, False), (None, 1, False),
])
def test_service_publication_retries_only_transient_windows_locks(
    clock, tmp_path, monkeypatch, winerror, attempts, success,
):
    auth, sources = authority(*shared())
    root = tmp_path / "session"
    original = Path.rename
    calls = []

    def publish(path, destination):
        if destination.name != root.name or not destination.parent.samefile(root.parent):
            return original(path, destination)
        calls.append(path)
        assert not root.exists()
        assert {f.read_bytes() for f in path.glob("*/*")} == set(sources.values())
        if success and len(calls) == attempts:
            return original(path, destination)
        error = PermissionError("test lock")
        error.winerror = winerror
        raise error

    monkeypatch.setattr(Path, "rename", publish)
    monkeypatch.setattr(knowledge_operations, "sleep", lambda _: None)
    reader = KnowledgeReader(decisions=auth)
    if success:
        assert reader.find("cache", retained_source=root, **OPTIONS)["items"]
        assert list(tmp_path.iterdir()) == [root]
    else:
        with pytest.raises(PermissionError, match="test lock"):
            reader.find("cache", retained_source=root, **OPTIONS)
        assert not list(tmp_path.iterdir())
    assert len(calls) == attempts and len(set(calls)) == 1


@pytest.mark.parametrize("mode", ["local", "retained", "by_value"])
@pytest.mark.parametrize("advance_on", [1, 2])
def test_managed_read_samples_time_after_both_grants(clock, tmp_path, mode, advance_on):
    row, basis = shared()
    base, _ = authority(row, basis)
    base = replace(base, by_value=mode == "by_value")
    # Both the independent witness and the live read must reopen the same deep snapshot.
    root = tmp_path / ("campaign/" * 30) / "snapshot" if mode != "local" else None
    hit, = KnowledgeReader(decisions=base).find("cache", retained_source=root, **OPTIONS)["items"]
    if base.by_value:
        del hit["decision_view"]
    reads = []

    def reopen(generation, pin):
        raw = base.open_record(generation, pin)
        if pin.ref == key(basis)[0]:
            reads.append(pin.ref)
            if len(reads) == advance_on:
                clock[0] = END
        return raw

    reader = KnowledgeReader(decisions=replace(base, open_record=reopen))
    view, context = reader.verified_decision_hit(
        hit, decision=QUERY, registered=hit["decision_receipt"], max_bytes=100_000,
        retained_source=root / hit["id"] if root else None,
    )
    assert len(reads) == 2 and clock[0] == END
    receipt = view["decision_receipt"]
    assert receipt["as_of"] == DEADLINE
    assert [i["id"] for i in view["decision_view"]["items"]] == ["a", "c"]
    assert [w["id"] for w in view["decision_view"]["warnings"]] == ["b"]
    assert context["decision_receipt"] == receipt
    assert context["content"].encode() == stable_json(view["decision_view"])
    assert context["content_bytes"] == receipt["bytes"] == len(context["content"].encode())
    assert ("sha256" in receipt) is not base.by_value


def test_managed_read_rejects_grant_lost_during_independent_check(clock):
    row, basis = shared()
    base, _ = authority(row, basis)
    hit, = KnowledgeReader(decisions=base).find("cache", **OPTIONS)["items"]
    reads = []

    def revoke(generation, pin):
        if pin.ref == key(basis)[0]:
            reads.append(pin.ref)
            if len(reads) == 2:
                return None
        return base.open_record(generation, pin)

    reader = KnowledgeReader(decisions=replace(base, open_record=revoke))
    with pytest.raises(ValueError, match="differs|unavailable"):
        reader.verified_decision_hit(
            hit, decision=QUERY, registered=hit["decision_receipt"], max_bytes=100_000,
        )
    assert len(reads) == 2


def test_legacy_paths_never_reintroduce_reviewed_material(clock, tmp_path, monkeypatch):
    row, basis = shared()
    auth, sources = authority(row, basis)
    legacy = dict(row, schema_version=1, recommendations=["cache"], title="cache")
    for module in (knowledge_operations, source_catalog):
        monkeypatch.setattr(module, "knowledge_records", lambda **kwargs: [legacy])
    reader = KnowledgeReader(decisions=auth)
    assert reader.record(row["id"]) is None and not reader.records()
    # An unqualified ID plus the legacy launcher must not reopen the old package.
    # Keep real ownership resolution independent of the developer's installed Skills.
    monkeypatch.setattr(knowledge_find, "installed_skill_root", lambda: tmp_path)
    with pytest.raises(ValueError, match="Unknown identity"):
        reader.read_hit({"id": row["id"], "material_ref": row["id"], "revision": "old",
                         "material_read_args": ["--installed-library"]})
    for fn in (service_body, service_resources):
        with pytest.raises(ValueError, match="decision"):
            fn(row)
    assert reader.find("cache", kinds=("record",))["no_match"]
    assert reader.find("cache", repo="other", **OPTIONS)["no_match"]
    assert reader.find("cache", backend="cuda", **OPTIONS)["no_match"]
    assert reader.find("cache", include_package=False, **OPTIONS)["no_match"]
    sources.clear()
    assert reader.find("cache", **OPTIONS)["no_match"]
    assert reader.find("cache", retained_source=tmp_path / "session", **OPTIONS)["no_match"]
