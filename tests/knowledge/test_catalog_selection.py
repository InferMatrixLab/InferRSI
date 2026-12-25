import json
import os
import shutil
from importlib.resources import files
from pathlib import Path

import pytest

from inferrsi.apps.workflows.catalog_selection import (
    prepare_catalog_selection,
    select_catalog_evidence,
)
from inferrsi.knowledge.catalog_selection import (
    CatalogSelection,
    SelectionError,
    compare_conditions,
)
from inferrsi.knowledge.knowledge_find import load_documents


def skill(root, name, body="", metadata=None):
    folder = root / name
    folder.mkdir(exist_ok=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Test {name}\n---\n{body}", encoding="utf-8"
    )
    if metadata:
        (folder / "metadata.json").write_text(json.dumps(metadata))
    return folder


def selection(ref, **extra):
    return {"ref": ref, "reason": "Relevant mechanism", "questions": [], **extra}


def test_explicit_checkout_does_not_require_legacy_package_records(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "inferrsi.knowledge.catalog_selection.installed_skill_root",
        lambda: tmp_path / "unpackaged-library",
    )

    def unexpected_package_access(**_options):
        pytest.fail("An explicit checkout must work without the packaged legacy records")

    monkeypatch.setattr(
        "inferrsi.knowledge.catalog.knowledge_records", unexpected_package_access,
    )
    skill(tmp_path, "checkout-procedure", "The checkout procedure body.")
    catalog = CatalogSelection(skill_root=tmp_path)
    scope = {"kinds": ("skill",)}

    snapshot = catalog.snapshot(**scope)
    card, = snapshot["cards"]
    assert card["ref"] == "checkout:checkout-procedure" and card["revision"]
    chosen = selection(card["ref"], layer="L1", revision=card["revision"])
    delivered = catalog.complete(snapshot["snapshot_id"], [chosen], expansion_depth=0, **scope)
    decision, = delivered["decision_cards"]
    assert decision["status"] == "partial" and decision["card_bytes"] > 0
    assert decision["revision"] == card["revision"]
    context, = delivered["contexts"]
    body, = context["resources"]
    assert body["content"].encode("utf-8") == (tmp_path / body["path"]).read_bytes()

    fallback = catalog.find_fallback("checkout procedure", snapshot["snapshot_id"], **scope)
    hit, = fallback["items"]
    assert hit["read_args"][1] == card["ref"]
    assert hit["read_args"][-2:] == ["--skill-root", str(tmp_path)]


def test_catalog_l1_uses_remaining_selected_bytes(tmp_path):
    from inferrsi.apps.workflows.catalog_selection import confirm_catalog_evidence
    from inferrsi.knowledge.catalog_selection import encoded

    note = "仅限固定输入"
    metadata = json.dumps({"limitations": [note]}, ensure_ascii=False)
    owner = skill(tmp_path, "alpha")
    (owner / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: Alpha\nmetadata:\n  inferrsi: |\n"
        f"    {metadata}\n---\nRead the original procedure. [Extra](../extra/SKILL.md)\n",
        encoding="utf-8",
    )
    skill(tmp_path, "extra", "Separately budgeted expansion.")
    skill(tmp_path, "beta", "Second selected procedure.")
    ref = "checkout:alpha"
    catalog = CatalogSelection(skill_root=tmp_path)
    scope = {"kinds": ("skill",)}
    snapshot = catalog.snapshot(**scope)
    pin = next(c["revision"] for c in snapshot["cards"] if c["ref"] == ref)
    selected = [selection(ref), selection("checkout:beta")]

    def complete(selections, **options):
        return catalog.complete(snapshot["snapshot_id"], selections, **scope, **options)

    default = complete(selected)
    assert "decision_cards" not in default and "decision_card_bytes" not in (
        default["retrieval"]["assembly"])
    base = default["retrieval"]["assembly"]["content_bytes"]
    expanded = default["retrieval"]["assembly"]["expansion_bytes"]
    assert expanded == default["contexts"][2]["content_bytes"] > 0
    assert [c["ref"] for c in default["contexts"]] == [ref, "checkout:beta", "checkout:extra"]
    request = [selection(ref, layer="L1", revision=pin), selected[1]]
    first = complete(request)
    projected, = first["decision_cards"]
    assert projected["ref"] == ref and projected["revision"] == pin
    assert projected["source_resource"] == projected["body_resource"] == "alpha/SKILL.md"
    assert projected["card"]["declared"]["limitations"] == [note]
    size = len(encoded(projected["card"]))
    assert size == projected["card_bytes"] and size > len(encoded(projected["card"]).decode())
    exact = complete(request, context_bytes=base + size, expansion_bytes=expanded)
    small = complete(request, context_bytes=base + size - 1, expansion_bytes=expanded + size)
    assert exact["contexts"] == small["contexts"] == default["contexts"]
    assert exact["judgments"] == small["judgments"] == default["judgments"]
    assert exact["decision_cards"] == first["decision_cards"]
    assert exact["retrieval"]["assembly"]["content_bytes"] == base + size
    assert exact["retrieval"]["assembly"]["decision_card_bytes"] == size
    assert small["retrieval"]["assembly"]["content_bytes"] == base
    assert small["retrieval"]["assembly"]["decision_card_bytes"] == 0
    omitted, = small["decision_cards"]
    assert omitted["status"] == "over_budget" and "card" not in omitted
    assert omitted["ref"] == ref and omitted["revision"] == pin
    assert small["omissions"] == [{"ref": ref, "revision": pin, "scope": "decision_card",
                                   "reason": "over_budget", "required_bytes": size,
                                   "available_bytes": size - 1}]
    assert exact["retrieval"]["assembly"]["expansion_bytes"] == expanded
    assert small["retrieval"]["assembly"]["expansion_bytes"] == expanded
    no_expansion = complete(request, context_bytes=base + size + 1, expansion_bytes=0)
    assert no_expansion["decision_cards"] == exact["decision_cards"]
    assert no_expansion["contexts"] == default["contexts"][:2]
    assert no_expansion["retrieval"]["assembly"]["expansion_bytes"] == 0
    assert no_expansion["retrieval"]["assembly"]["content_bytes"] == base + size
    assert all(i["agent_read"] == i["adopted"] == "unknown" for i in exact["retrieval"]["items"])
    assessment = dict(ref=ref, revision=pin, path="alpha/SKILL.md", quote=note,
                      claim="Pilot evidence", reason="Source procedure", verdict="unknown",
                      missing=[], validation_step="Replay original procedure")
    with pytest.raises(ValueError, match="quote"):
        confirm_catalog_evidence(exact, [assessment])
    confirmed = confirm_catalog_evidence(exact, [{**assessment, "quote": "original procedure"}])
    assert confirmed["assessments"][0]["source_verification_upgraded"] is False
    unavailable = complete(request, context_bytes=1)
    assert unavailable["decision_cards"] == [{"ref": ref, "revision": pin,
                                              "status": "base_unavailable"}]
    entry, card = [item for item in unavailable["omissions"] if item["ref"] == ref]
    assert entry["scope"] == "entry" and entry["required_bytes"] > entry["available_bytes"] == 1
    assert card == {"ref": ref, "revision": pin, "scope": "decision_card",
                    "reason": "base_unavailable"}
    assert unavailable["retrieval"]["assembly"]["decision_card_bytes"] == 0


def test_catalog_l1_ancestor_license_separates_reader_pins(tmp_path):
    from inferrsi.knowledge.knowledge_operations import KnowledgeReader

    library = Path(files("inferrsi.knowledge").joinpath("data", "skill_library"))
    shutil.copytree(library / "workflows/governance/claim-contract", tmp_path / "claim-contract")
    license_file = tmp_path / "LICENSE"
    license_file.write_text("Ancestor license")
    ref = "checkout:claim-contract"
    ordinary = KnowledgeReader(skill_root=tmp_path)
    legacy_pin = ordinary.read(ref).revision
    catalog = CatalogSelection(skill_root=tmp_path)
    scope = {"kinds": ("skill",)}
    snapshot = catalog.snapshot(**scope)
    card, = snapshot["cards"]
    pin = card["revision"]
    assert pin != legacy_pin

    def complete(revision):
        requested = selection(ref, layer="L1", revision=revision)
        return catalog.complete(snapshot["snapshot_id"], [requested], **scope)

    assert ordinary.read_decision_card(ref, revision=legacy_pin)["card"]["revision"] == legacy_pin
    assert complete(pin)["decision_cards"][0]["card"]["revision"] == pin
    refused = ordinary.read_decision_card(ref, revision=pin)
    assert refused["status"] == "unavailable_revision" and "card" not in refused
    with pytest.raises(SelectionError) as error:
        complete(legacy_pin)
    assert error.value.code == "revision_mismatch"
    license_file.write_text("Amended ancestor license")
    assert ordinary.read(ref).revision == legacy_pin
    with pytest.raises(SelectionError) as error:
        complete(pin)
    assert error.value.code == "stale_snapshot"


@pytest.fixture
def catalog_case(tmp_path):
    root = tmp_path / "library"
    root.mkdir()
    cases = skill(root, "pilot") / "cases"
    cases.mkdir()
    source = Path(files("inferrsi.knowledge").joinpath("data", "skill_library", "casebooks",
                  "inference", "inference-optimization-casebook", "cases"))
    filename = "admission-drain-occupancy.json"
    path = cases / filename
    shutil.copyfile(source / filename, path)
    original = json.loads(path.read_text(encoding="utf-8"))
    shutil.copyfile(source / original["content"], cases / original["content"])
    return root, path, original


def test_catalog_l1_case_original_finding_and_reorder_cli(tmp_path, capsys, catalog_case):
    from inferrsi.apps.cli import main

    root, path, original = catalog_case
    args = ["catalog-select", "decode occupancy", "--skill-root", str(root), "--kinds", "case",
            "--expansion-depth", "0", "--context-bytes", "100000"]
    ref = "checkout:case.admission-drain-occupancy"
    pointer = "case.json#/findings/0"

    def query(*options):
        assert main([*args, *options]) == 0
        return json.loads(capsys.readouterr().out)

    def read(snapshot, finding):
        snapshot_id = snapshot["snapshot_id"]
        chosen, = snapshot["prompt"]["catalog"]["cards"]
        request = selection(ref, layer="L1", revision=chosen["revision"], finding=finding)
        answer = tmp_path / "selection.json"
        answer.write_text(json.dumps({"snapshot_id": snapshot_id, "selections": [request]}))
        return query("--selection", str(answer))["decision_cards"][0]

    initial = query()
    first = read(initial, pointer)
    assert first["source_resource"] == "case.json"
    assert first["body_resource"] == original["content"]
    assert first["card"]["declared"]["finding"] == original["findings"][0]
    original["findings"][0]["id"] = "original-observation"
    original["findings"].reverse()
    path.write_text(json.dumps(original), encoding="utf-8")
    fresh = query()
    assert fresh["snapshot_id"] != initial["snapshot_id"]
    stale = selection(ref, layer="L1", revision=first["revision"], finding=pointer)
    for snapshot, code in ((initial, "stale_snapshot"), (fresh, "revision_mismatch")):
        with pytest.raises(SelectionError) as error:
            CatalogSelection(skill_root=root).complete(
                snapshot["snapshot_id"], [stale], kinds=("case",),
            )
        assert error.value.code == code
    last = read(fresh, "id:original-observation")
    assert last["revision"] != first["revision"]
    assert last["card"]["atom"]["pointer"] == "case.json#/findings/2"
    assert last["card"]["declared"]["finding"] == original["findings"][2]


@pytest.mark.parametrize("entrypoint", ["apps", "cli"])
@pytest.mark.parametrize("selector", [
    "case.json#/findings/999", "id:duplicate",
    pytest.param("case.json#/findings/" + "9" * 5000, id="oversized-pointer"),
])
def test_catalog_l1_invalid_finding_preserves_other_deliveries(catalog_case, selector, entrypoint,
                                                             tmp_path, capsys):
    root, path, original = catalog_case
    for finding in original["findings"][:2]:
        finding["id"] = "duplicate"
    path.write_text(json.dumps(original), encoding="utf-8")
    case_ref = "checkout:case.admission-drain-occupancy"
    skill_ref = "checkout:pilot"

    def choose(prompt):
        snapshot = prompt["catalog"]
        pins = {card["ref"]: card["revision"] for card in snapshot["cards"]}
        return {"snapshot_id": snapshot["snapshot_id"], "selections": [
            selection(case_ref, layer="L1", revision=pins[case_ref], finding=selector),
            selection(skill_ref, layer="L1", revision=pins[skill_ref]),
        ]}

    if entrypoint == "apps":
        result = select_catalog_evidence(
            CatalogSelection(skill_root=root), "decode occupancy", choose, model="test",
            kinds=("case", "skill"), token_budget=2000000, read_options={"expansion_depth": 0},
        )
    else:
        from inferrsi.apps.cli import main

        args = ["catalog-select", "decode occupancy", "--skill-root", str(root), "--kinds",
                "case,skill", "--token-budget", "2000000", "--expansion-depth", "0"]
        assert main(args) == 0
        answer = choose(json.loads(capsys.readouterr().out)["prompt"])
        answer_file = tmp_path / "selection.json"
        answer_file.write_text(json.dumps(answer), encoding="utf-8")
        assert main([*args, "--selection", str(answer_file)]) == 0
        result = json.loads(capsys.readouterr().out)
    case_body, skill_body = result["contexts"]
    assert [case_body["ref"], skill_body["ref"]] == [case_ref, skill_ref]
    omitted, delivered = result["decision_cards"]
    identity = {"ref": case_ref, "revision": case_body["revision"], "finding": selector}
    reason = "unknown_or_ambiguous_finding"
    assert omitted == {**identity, "status": "unavailable", "reason": reason}
    assert result["omissions"] == [{**identity, "scope": "decision_card", "reason": reason}]
    assert delivered["card"]["ref"] == skill_ref
    assembly = result["retrieval"]["assembly"]
    assert assembly["decision_card_bytes"] == delivered["card_bytes"]
    assert assembly["content_bytes"] == (
        case_body["content_bytes"] + skill_body["content_bytes"] + delivered["card_bytes"]
    )


def test_catalog_l1_installed_package_skill_and_record(legacy_records):
    from inferrsi.knowledge.knowledge_operations import KnowledgeReader

    catalog = CatalogSelection()
    scope = {"kinds": ("skill", "record")}
    snapshot = catalog.snapshot(**scope)
    wanted = {"ascend-device-health", "xdit.cuda.diffusion.parallelism_freshness_and_topology"}
    chosen = [card for card in snapshot["cards"] if card["id"] in wanted]
    assert {card["id"] for card in chosen} == wanted
    requests = [selection(card["ref"], layer="L1", revision=card["revision"]) for card in chosen]
    result = catalog.complete(snapshot["snapshot_id"], requests, context_bytes=2000000,
                              expansion_depth=0, **scope)
    for card, item in zip(chosen, result["decision_cards"], strict=True):
        assert item["ref"] == card["ref"] and item["ref"].startswith("package:")
        assert item["revision"] == card["revision"] and item["card"]["atom"]["kind"] == card["kind"]
        original = KnowledgeReader().read_decision_card(card["ref"], revision=card["revision"])
        assert item == original
        if card["kind"] == "record":
            assert item["card"]["declared"]["verification"]["locally_verified"] is False


def test_catalog_l1_rejects_delivery_from_different_owner(catalog, monkeypatch):
    scope = {"kinds": ("skill",)}
    snapshot = catalog.snapshot(**scope)
    original_context = catalog._context

    def wrong_owner(reader, ref, revision, available, bundle, **options):
        result = original_context(reader, ref, revision, available, bundle, **options)
        result[0]["ref"] = "store:alpha"
        return result

    monkeypatch.setattr(catalog, "_context", wrong_owner)
    with pytest.raises(SelectionError) as error:
        catalog.complete(snapshot["snapshot_id"], [selection("checkout:alpha", layer="L1")],
                         **scope)
    assert error.value.code == "revision_mismatch"


def test_catalog_l1_projects_the_actual_body_bundle(
    tmp_path, tmp_path_factory, monkeypatch, legacy_records,
):
    from inferrsi.knowledge import decision_cards
    from inferrsi.knowledge.knowledge_operations import Bundle, KnowledgeReader
    from inferrsi.knowledge.knowledge_store import KnowledgeStore

    library = tmp_path / "library"
    library.mkdir()
    skill(library, "beta", "Inspect the source.")
    catalog = CatalogSelection(skill_root=library)
    store = KnowledgeStore(tmp_path_factory.mktemp("store"), skill_root=library)
    source = catalog._reader().read("checkout:beta")
    candidate = {**source.metadata, "id": "beta-copy", "state": "candidate"}
    store.create(Bundle(candidate, source.content, source.dependencies))
    catalog.store = store
    refs = ["checkout:beta", "store:beta-copy",
            "package:xdit.cuda.diffusion.parallelism_freshness_and_topology"]
    snapshot = catalog.snapshot(kinds=("skill", "record"))
    latest, body_bundles, projected = {}, {}, []
    original_read = KnowledgeReader._read
    original_context = catalog._context
    original_project = decision_cards.project_decision_card

    def track_read(reader, ref, revision):
        bundle = original_read(reader, ref, revision)
        if revision is not None:
            latest[ref] = bundle
        return bundle

    def track_body(reader, ref, revision, available, bundle, **options):
        result = original_context(reader, ref, revision, available, bundle, **options)
        if result[0] is not None:
            assert latest[ref] is bundle
            body_bundles[ref] = bundle
        return result

    def project(resolved, **options):
        ref, bundle = resolved
        assert ref == options["reference"]
        assert bundle is body_bundles[ref]
        projected.append(ref)
        return original_project(resolved, **options)

    monkeypatch.setattr(KnowledgeReader, "_read", track_read)
    monkeypatch.setattr(catalog, "_context", track_body)
    monkeypatch.setattr(decision_cards, "project_decision_card", project)
    result = catalog.complete(snapshot["snapshot_id"], [selection(ref, layer="L1") for ref in refs],
                              kinds=("skill", "record"), expansion_depth=0, context_bytes=2000000)
    assert [item["ref"] for item in result["decision_cards"] if "card" in item] == refs
    assert projected == refs


@pytest.fixture
def catalog(tmp_path):
    skill(tmp_path, "alpha", "Alpha [beta](../beta/SKILL.md) [web](https://example.org)")
    skill(tmp_path, "beta", "Beta [alpha](../alpha/SKILL.md) [lost](missing.md)")
    return CatalogSelection(skill_root=tmp_path)


def test_complete_catalog_and_cross_directory_reads(legacy_records):
    catalog = CatalogSelection()
    snapshot = catalog.snapshot()
    assert sum(snapshot["counts"].values()) == len(load_documents())
    assert {"case", "skill", "record"} == set(snapshot["counts"])
    assert not any(c["id"].startswith("task-") for c in snapshot["cards"])
    chosen = [
        next(c for c in snapshot["cards"] if c["kind"] == kind)
        for kind in ("skill", "case", "record")
    ]
    result = catalog.complete(
        snapshot["snapshot_id"],
        [selection(c["ref"]) for c in chosen],
        context_bytes=1000000,
        expansion_depth=0,
    )
    assert len(result["contexts"]) == 3
    assert not result["omissions"]
    assert all(c["resources"] for c in result["contexts"])
    assert all(i["agent_read"] == "unknown" for i in result["retrieval"]["items"])


def test_keyword_preview_reports_multibyte_truncation(catalog):
    tags = ["界" * 134]
    (catalog.skill_root / "alpha" / "metadata.json").write_text(json.dumps({"tags": tags}))
    cards = {card["id"]: card for card in catalog.snapshot(kinds=("skill",))["cards"]}
    assert cards["alpha"]["keywords"] == "界" * 133
    assert cards["alpha"]["preview_truncated"]["keywords"] is True
    assert cards["beta"]["preview_truncated"]["keywords"] is False


def test_exhausted_entry_budgets_report_projected_bytes(catalog, legacy_records):
    snapshot = catalog.snapshot()
    alpha, beta = "checkout:alpha", "checkout:beta"
    record = "package:vllm.common.llm.bounded_serving_measurement"
    selected = [selection(ref) for ref in (alpha, record)]
    full = catalog.complete(snapshot["snapshot_id"], [*selected, selection(beta)],
                            expansion_depth=0, context_bytes=1000000)
    sizes = {c["ref"]: c["content_bytes"] for c in full["contexts"]}
    result = catalog.complete(snapshot["snapshot_id"], selected, context_bytes=sizes[alpha],
                              expansion_bytes=0)
    assert [c["ref"] for c in result["contexts"]] == [alpha]
    omitted = {o["ref"]: o for o in result["omissions"] if o["scope"] == "entry"}
    for ref in (record, beta):
        assert omitted[ref]["reason"] == "context_limit"
        assert omitted[ref]["available_bytes"] == 0
        assert omitted[ref]["required_bytes"] == sizes[ref]
    assert omitted[beta]["via"]["from"] == alpha


def test_selection_validation_and_empty(catalog):
    snapshot = catalog.snapshot(kinds=("skill",))
    assert catalog.complete(snapshot["snapshot_id"], [], kinds=("skill",))["contexts"] == []
    with pytest.raises(SelectionError, match="qualified"):
        catalog.complete(snapshot["snapshot_id"], [selection("alpha")], kinds=("skill",))
    with pytest.raises(SelectionError) as error:
        catalog.complete(snapshot["snapshot_id"], [selection("checkout:outside")], kinds=("skill",))
    assert error.value.code == "outside_snapshot"
    with pytest.raises(SelectionError, match="Repeated"):
        catalog.complete(
            snapshot["snapshot_id"], [selection("checkout:alpha")] * 2, kinds=("skill",)
        )


def test_plain_selection_requires_matching_explicit_revision(catalog):
    scope = {"kinds": ("skill",)}
    snapshot = catalog.snapshot(**scope)
    alpha, beta = snapshot["cards"]
    with pytest.raises(SelectionError) as error:
        catalog.complete(
            snapshot["snapshot_id"], [selection(alpha["ref"], revision=beta["revision"])],
            **scope,
        )
    assert error.value.code == "revision_mismatch"
    result = catalog.complete(
        snapshot["snapshot_id"], [selection(alpha["ref"], revision=alpha["revision"])],
        expansion_depth=0, **scope,
    )
    delivered, = result["contexts"]
    assert delivered["revision"] == alpha["revision"]


def test_stale_required_resource_and_selection(catalog):
    dependency = catalog.skill_root / "alpha" / "required.md"
    dependency.write_text("first")
    snapshot = catalog.snapshot()
    dependency.write_text("second")
    with pytest.raises(SelectionError) as error:
        catalog.complete(snapshot["snapshot_id"], [selection("checkout:alpha")])
    assert error.value.code == "stale_snapshot"


@pytest.mark.parametrize("change", ["same_stat", "add", "remove"])
def test_cached_snapshot_detects_unselected_resource_changes(catalog, change):
    resource = catalog.skill_root / "beta" / "LICENSE"
    resource.write_text("first")
    snapshot = catalog.snapshot(kinds=("skill",))
    if change == "same_stat":
        before = resource.stat()
        resource.write_text("other")
        os.utime(resource, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif change == "add":
        (resource.parent / "new.md").write_text("new dependency")
    else:
        resource.unlink()
    with pytest.raises(SelectionError) as error:
        catalog.complete(snapshot["snapshot_id"], [selection("checkout:alpha")],
                         kinds=("skill",), expansion_depth=0)
    assert error.value.code == "stale_snapshot"


def test_cached_snapshot_detects_new_owner_and_scope_changes(catalog):
    old = catalog.snapshot(kinds=("skill",))
    skill(catalog.skill_root, "gamma", "New owner")
    current = catalog.snapshot(kinds=("skill",))
    assert current["snapshot_id"] != old["snapshot_id"]
    assert "checkout:gamma" in {c["ref"] for c in current["cards"]}
    assert catalog.snapshot(kinds=("case",))["cards"] == []


@pytest.mark.parametrize("name", ["observation.pyc", ".DS_Store", "__pycache__/notes.txt"])
def test_explicit_case_resources_are_checked_even_with_incidental_names(catalog, name):
    cases = catalog.skill_root / "beta" / "cases"
    resource = cases / name
    resource.parent.mkdir(parents=True)
    resource.write_text("first observation")
    record = {
        "id": "case.explicit", "kind": "case", "state": "historical_observation",
        "content": name, "sources": [{"type": "unknown"}], "applicability": [],
        "limitations": [], "attribution": "fixture",
    }
    (cases / "explicit.json").write_text(json.dumps(record))
    snapshot = catalog.snapshot()
    card = next(c for c in snapshot["cards"] if c["ref"] == "checkout:case.explicit")
    assert "unreadable" not in card
    resource.write_text("other observation")
    with pytest.raises(SelectionError) as error:
        catalog.complete(snapshot["snapshot_id"], [selection("checkout:alpha")],
                         expansion_depth=0)
    assert error.value.code == "stale_snapshot"


def test_authored_record_symlink_target_changes_are_not_cached(
    tmp_path, monkeypatch, legacy_records,
):
    import shutil

    from inferrsi.knowledge import catalog as records
    from inferrsi.knowledge import knowledge_find, knowledge_operations

    package = tmp_path / "package"
    library = package / "knowledge" / "data" / "skill_library"
    shutil.copytree(knowledge_find.installed_skill_root(), library)
    path = library / "records" / "xdit.cuda.diffusion.parallelism_freshness_and_topology.json"
    target = tmp_path / "external-record.json"
    target.write_bytes((legacy_records / path.name).read_bytes())
    path.unlink()
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    for module in (records, knowledge_find, knowledge_operations):
        monkeypatch.setattr(module, "files", lambda _: package)
    catalog = CatalogSelection()
    snapshot = catalog.snapshot(kinds=("record",))
    record = json.loads(target.read_text())
    record["summary"] += " Changed external source."
    target.write_text(json.dumps(record))
    current = catalog.snapshot(kinds=("record",))
    assert current["snapshot_id"] != snapshot["snapshot_id"]
    assert current == CatalogSelection().snapshot(kinds=("record",))
    with pytest.raises(SelectionError) as error:
        catalog.complete(snapshot["snapshot_id"], [], kinds=("record",))
    assert error.value.code == "stale_snapshot"


def test_source_changes_during_delivery_reject_cached_snapshot(catalog, monkeypatch):
    snapshot = catalog.snapshot(kinds=("skill",))
    original = catalog._context

    def changing_read(*args, **options):
        result = original(*args, **options)
        (catalog.skill_root / "beta" / "NOTICE").write_text("changed during read")
        return result

    monkeypatch.setattr(catalog, "_context", changing_read)
    with pytest.raises(SelectionError) as error:
        catalog.complete(snapshot["snapshot_id"], [selection("checkout:alpha")],
                         kinds=("skill",), expansion_depth=0)
    assert error.value.code == "stale_snapshot"


def test_source_changes_during_build_are_not_published(catalog, monkeypatch):
    original = catalog._build

    def changing_build(**scope):
        result = original(**scope)
        skill(catalog.skill_root, "gamma", "Added during build")
        return result

    monkeypatch.setattr(catalog, "_build", changing_build)
    with pytest.raises(SelectionError) as error:
        catalog.snapshot(kinds=("skill",))
    assert error.value.code == "stale_snapshot"


def test_cached_snapshot_checks_store_revisions(catalog):
    import tempfile
    from pathlib import Path

    from inferrsi.knowledge.knowledge_operations import Bundle
    from inferrsi.knowledge.knowledge_store import KnowledgeStore

    source = catalog._reader().read("checkout:beta")
    metadata = {**source.metadata, "id": "stored-beta", "state": "candidate"}
    with tempfile.TemporaryDirectory() as directory:
        catalog.store = KnowledgeStore(Path(directory), skill_root=catalog.skill_root)
        initial = catalog.snapshot(kinds=("skill",))
        revision = catalog.store.create(Bundle(metadata, source.content, source.dependencies))
        snapshot = catalog.snapshot(kinds=("skill",))
        assert snapshot["snapshot_id"] != initial["snapshot_id"]
        content = {**source.content, "beta/SKILL.md": source.content["beta/SKILL.md"] + b" new"}
        catalog.store.update(Bundle(metadata, content, source.dependencies), expected=revision,
                             reason="updated source", evidence=[])
        with pytest.raises(SelectionError) as error:
            catalog.complete(snapshot["snapshot_id"], [selection("store:stored-beta")],
                             kinds=("skill",))
        assert error.value.code == "stale_snapshot"


def test_returned_prompt_and_context_do_not_poison_later_reads(catalog):
    snapshot = catalog.snapshot(kinds=("skill",))
    expected = snapshot["snapshot_id"]
    snapshot["cards"][0]["revision"] = "caller-modified"
    snapshot["references"].clear()
    result = catalog.complete(expected, [selection("checkout:alpha")], kinds=("skill",))
    result["contexts"][0]["sources"][0]["note"] = "caller-modified"
    assert catalog.snapshot(kinds=("skill",))["snapshot_id"] == expected
    again = catalog.complete(expected, [selection("checkout:alpha")], kinds=("skill",))
    assert "caller-modified" not in json.dumps(again)


def test_expansion_cycles_limits_and_required_budget(catalog):
    snapshot = catalog.snapshot()
    result = catalog.complete(
        snapshot["snapshot_id"], [selection("checkout:alpha")], expansion_depth=5
    )
    assert [c["ref"] for c in result["contexts"]] == ["checkout:alpha", "checkout:beta"]
    reasons = {p.get("stop") for p in result["retrieval"]["assembly"]["paths"]}
    assert {"external_pointer", "unresolved", "cycle_or_duplicate"} <= reasons
    result = catalog.complete(
        snapshot["snapshot_id"], [selection("checkout:alpha")], expansion_items=0
    )
    assert len(result["contexts"]) == 1
    assert any(p.get("stop") == "item_budget" for p in result["retrieval"]["assembly"]["paths"])
    result = catalog.complete(
        snapshot["snapshot_id"], [selection("checkout:alpha")], context_bytes=1
    )
    assert result["contexts"] == []
    assert result["omissions"]
    result = catalog.complete(
        snapshot["snapshot_id"], [selection("checkout:alpha")], expansion_bytes=1
    )
    assert len(result["contexts"]) == 1
    assert result["omissions"]


@pytest.mark.parametrize(
    "declared,task,purpose,verdict",
    [
        ({"dtype": "BF16"}, {"dtype": "bf16"}, "conclusion", "match"),
        ({}, {"dtype": "bf16"}, "conclusion", "unknown"),
        ({"dtype": "bf16"}, {"dtype": None}, "conclusion", "unknown"),
        ({"dtype": "W8A8"}, {"dtype": "BF16"}, "conclusion", "conflict"),
        ({"dtype": "W8A8"}, {"dtype": "BF16"}, "method", "analogue"),
        ({"engine_version": ">=1.0"}, {"engine_version": "1.1"}, "conclusion", "unknown"),
        ({"hardware": "Measured on NPU"}, {"hardware": "NPU"}, "conclusion", "unknown"),
        ({"dtype": ["bf16", "fp16"]}, {"dtype": "fp16"}, "conclusion", "match"),
        ({"backend": "common"}, {"backend": "ascend"}, "method", "unknown"),
    ],
)
def test_condition_rules(declared, task, purpose, verdict):
    assert compare_conditions(declared, task, purpose=purpose)["verdict"] == verdict


@pytest.mark.parametrize("field", ["engine_version", "dependency_version"])
def test_only_literal_release_versions_produce_match_or_conflict(field):
    for ambiguous in ("1.4.x", "1.X", "1.*", ">=1.4", "latest", "1.0-2.0"):
        for source, task in [(ambiguous, "1.4.2"), ("1.4.2", ambiguous)]:
            assert compare_conditions({field: source}, {field: task})["verdict"] == "unknown"
    assert compare_conditions({field: "1.4.2"}, {field: "1.4.3"})["verdict"] == "conflict"
    for exact in ("1.4.2", "v1.4.2-rc.1", "2.6.0+cu124"):
        assert compare_conditions({field: exact}, {field: exact})["verdict"] == "match"


@pytest.mark.parametrize("field", ["engine_version", "dependency_version"])
@pytest.mark.parametrize(("source", "actual", "verdict"), [
    (["2.x", "1.4.2"], "1.4.2", "match"),
    (["1.4.2", "2.x"], "2.3.0", "unknown"),
    (["1.4.2", "2.3.0"], "2.4.0", "conflict"),
    (["1.4.2", "2.x"], "2.x", "unknown"),
    ([], "1.4.2", "unknown"),
])
def test_version_list_membership(field, source, actual, verdict):
    result = compare_conditions({field: source}, {field: actual})
    assert result["verdict"] == result["comparisons"][0]["result"] == verdict
    assert result["missing"] == ([field] if verdict == "unknown" else [])


def test_record_backend_agrees_in_card_and_judgment(legacy_records):
    catalog = CatalogSelection()
    ref = "package:vllm_omni.ascend.diffusion.qwen_image_21_eager_t2i"
    scope = {"kinds": ("record",)}
    snapshot = catalog.snapshot(**scope)
    card = next(card for card in snapshot["cards"] if card["ref"] == ref)
    assert card["conditions"]["backend"] == "ascend"
    for backend, purpose, verdict in (("cuda", "conclusion", "conflict"),
                                      ("cuda", "method", "analogue"),
                                      ("ascend", "conclusion", "match")):
        result = catalog.complete(snapshot["snapshot_id"], [selection(ref, purpose=purpose)],
                                  conditions={"backend": backend}, expansion_depth=0, **scope)
        judgment, = result["judgments"]
        assert judgment["verdict"] == verdict
        assert judgment["comparisons"][0]["locator"] == "backend"
        assert judgment["verification"]["locally_verified"] is False


@pytest.mark.parametrize("sidecar", [False, True])
def test_flat_skill_backend_in_scope_and_judgment(tmp_path, sidecar):
    folder = skill(tmp_path, "alpha", metadata={"backend": "ascend"} if sidecar else None)
    if not sidecar:
        core = folder / "SKILL.md"
        core.write_text(core.read_text().replace("name: alpha", "name: alpha\nbackend: ascend"))
    scope = {"kinds": ("skill",), "backend": "ascend"}
    catalog = CatalogSelection(skill_root=tmp_path)
    snapshot = catalog.snapshot(**scope)
    card, = snapshot["cards"]
    assert card["conditions"]["backend"] == "ascend"
    result = catalog.complete(snapshot["snapshot_id"], [selection(card["ref"])],
                              conditions={"backend": "cuda"}, **scope)
    judgment, = result["judgments"]
    assert judgment["verdict"] == "conflict"
    locator = "metadata.json#backend" if sidecar else "SKILL.md#backend"
    assert judgment["comparisons"][0]["locator"] == locator


def test_cache_scan_error_uses_current_reader_inputs(catalog, monkeypatch):
    from pathlib import Path

    unrelated = catalog.skill_root / "scratch.log"
    unrelated.write_bytes(b"unregistered")
    scope = {"kinds": ("skill",)}
    old = catalog.snapshot(**scope)
    read_bytes = Path.read_bytes

    def denied(path):
        if path == unrelated:
            raise PermissionError("unreadable unregistered file")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", denied)
    assert catalog.complete(old["snapshot_id"], [selection("checkout:alpha")],
                            expansion_depth=0, **scope)["contexts"]
    note = catalog.skill_root / "alpha" / "amendment.md"
    note.write_text("updated material")
    with pytest.raises(SelectionError) as err:
        catalog.complete(old["snapshot_id"], [selection("checkout:alpha")], **scope)
    assert err.value.code == "stale_snapshot"


def test_optional_link_parse_failure_preserves_neighbors_and_fallback(catalog):
    path = catalog.skill_root / "alpha" / "SKILL.md"
    path.write_text(path.read_text() + "\n[unfinished link](https://[draft)")
    scope = {"kinds": ("skill",)}
    snapshot = catalog.snapshot(**scope)
    result = catalog.complete(snapshot["snapshot_id"], [selection("checkout:alpha")], **scope)
    assert {item["ref"] for item in result["contexts"]} == {"checkout:alpha", "checkout:beta"}
    assert any(p.get("stop") == "unresolved" and p["via"].get("reason") == "invalid_url"
               for p in result["retrieval"]["assembly"]["paths"])
    fallback = prepare_catalog_selection(catalog, "Beta", token_budget=1, **scope)
    assert fallback["status"] == "fallback" and fallback["fallback"]["items"]


def test_direct_checkout_closure_budget_and_revision(tmp_path):
    metadata = {"sources": [{"type": "unknown", "third_party_notices": "../NOTICE.txt"}],
                "provenance_readsets": ["../evidence/notes.md"]}
    skill(tmp_path, "demo", "Procedure", metadata)
    (tmp_path / "evidence").mkdir()
    for path in ("NOTICE.txt", "LICENSE", "evidence/notes.md", "evidence/LICENSE"):
        (tmp_path / path).write_text("source " + path)
    catalog = CatalogSelection(skill_root=tmp_path)
    scope = {"kinds": ("skill",)}
    ref = "checkout:demo"
    snapshot = catalog.snapshot(**scope)
    result = catalog.complete(snapshot["snapshot_id"], [selection(ref)], expansion_depth=0, **scope)
    context, = result["contexts"]
    assert {r["path"] for r in context["resources"]} == {
        "demo/SKILL.md", "demo/metadata.json", "NOTICE.txt", "LICENSE",
        "evidence/notes.md", "evidence/LICENSE",
    }
    size = sum(len(r["content"].encode()) for r in context["resources"])
    limited = catalog.complete(snapshot["snapshot_id"], [selection(ref)], context_bytes=size - 1,
                               expansion_depth=0, **scope)
    assert limited["contexts"] == []
    assert limited["omissions"][0]["scope"] == "entry"
    assert limited["omissions"][0]["required_bytes"] == size
    assert limited["omissions"][0]["path"] == "demo/SKILL.md"
    assert limited["omissions"][0]["revision"] == context["revision"]
    (tmp_path / "NOTICE.txt").write_text("changed notice")
    with pytest.raises(SelectionError, match="Sources changed"):
        catalog.complete(snapshot["snapshot_id"], [selection(ref)], **scope)
    (tmp_path / "NOTICE.txt").unlink()
    fresh = catalog.snapshot(**scope)
    assert fresh["cards"][0]["unreadable"]


def test_model_seam_and_budget_fallback(catalog):
    calls = []

    def selector(prompt):
        calls.append(prompt)
        return {
            "snapshot_id": prompt["catalog"]["snapshot_id"],
            "selections": [selection("checkout:alpha")],
        }

    result = select_catalog_evidence(
        catalog, "beta", selector, model="fixture-selector", token_budget=1000000, kinds=("skill",)
    )
    assert len(calls) == 1
    assert len(calls[0]["catalog"]["cards"]) == 2
    assert len(result["contexts"]) == 2
    result = select_catalog_evidence(
        catalog, "alpha", selector, model="fixture-selector", token_budget=1, kinds=("skill",)
    )
    assert result["status"] == "fallback"
    assert result["reason"] == "catalog_over_budget"
    assert result["fallback"]["items"]
    assert len(calls) == 1
    assert "prompt" not in result


@pytest.mark.parametrize("expected_code", ["stale_snapshot", "revision_mismatch"])
def test_cli_and_apps_report_the_same_selection_error(catalog, tmp_path, capsys, expected_code):
    from inferrsi.apps.cli import main

    if expected_code == "stale_snapshot":
        snapshot = catalog.snapshot(kinds=("skill", "record"))
        choice = selection("checkout:alpha")
    else:
        snapshot = catalog.snapshot(kinds=("skill",))
        choice = selection("checkout:alpha", revision="sha256:" + "0" * 64)
    answer = {"snapshot_id": snapshot["snapshot_id"], "selections": [choice]}
    with pytest.raises(SelectionError) as error:
        select_catalog_evidence(
            catalog, "alpha", lambda _prompt: answer, model="fixture-selector",
            token_budget=1000000, kinds=("skill",),
        )
    assert error.value.code == expected_code

    path = tmp_path / "answer.json"
    path.write_text(json.dumps(answer), encoding="utf-8")
    with pytest.raises(SystemExit) as cli_error:
        main(["catalog-select", "alpha", "--kinds", "skill", "--skill-root",
              str(catalog.skill_root), "--selection", str(path)])
    assert cli_error.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert json.loads(output.err) == {"error": {"code": expected_code, "message": str(error.value)}}


def test_budget_fallback_ranks_the_prepared_documents_once(catalog, monkeypatch):
    from unittest.mock import Mock

    scan = Mock(wraps=catalog.documents)
    monkeypatch.setattr(catalog, "documents", scan)
    result = prepare_catalog_selection(catalog, "beta", token_budget=1, kinds=("skill",))
    assert result["fallback"]["items"][0]["id"] == "beta"
    assert result["candidate_count"] == result["fallback"]["corpus_size"] == 2
    scan.assert_called_once_with()


@pytest.mark.parametrize("when", ["counting", "ranking"])
def test_budget_fallback_rejects_membership_changes(catalog, monkeypatch, when):
    from inferrsi.knowledge import catalog_selection

    def add_skill():
        if not (catalog.skill_root / "gamma").exists():
            skill(catalog.skill_root, "gamma")

    def count(text):
        if when == "counting":
            add_skill()
        return len(text)

    find = catalog_selection.find

    def lookup(*args, **kwargs):
        if when == "ranking":
            add_skill()
        return find(*args, **kwargs)

    monkeypatch.setattr(catalog_selection, "find", lookup)
    with pytest.raises(SelectionError) as error:
        prepare_catalog_selection(catalog, "gamma", kinds=("skill",), token_budget=1,
                                  token_counter=count, tokenizer="fixture")
    assert error.value.code == "stale_snapshot"



@pytest.mark.parametrize("entrypoint", ["apps", "cli"])
def test_per_entry_l1_preserves_default_delivery(catalog, entrypoint, tmp_path_factory,
                                                 capsys, monkeypatch):
    from inferrsi.apps.cli import main
    from inferrsi.knowledge.catalog_selection import encoded

    monkeypatch.setattr("inferrsi.apps.workflows.catalog_selection.perf_counter", lambda: 0.0)
    monkeypatch.setattr("inferrsi.knowledge.catalog_selection.perf_counter", lambda: 0.0)

    answer = tmp_path_factory.mktemp("selector") / "answer.json"

    def run(**options):
        requests = [selection("checkout:alpha", **options), selection("checkout:beta")]
        if entrypoint == "cli":
            snapshot = catalog.snapshot(kinds=("skill",))
            answer.write_text(json.dumps({"snapshot_id": snapshot["snapshot_id"],
                                          "selections": requests}), encoding="utf-8")
            assert main(["catalog-select", "beta", "--kinds", "skill", "--skill-root",
                         str(catalog.skill_root), "--selection", str(answer)]) == 0
            return json.loads(capsys.readouterr().out)

        def selector(prompt):
            return {"snapshot_id": prompt["catalog"]["snapshot_id"], "selections": requests}

        return select_catalog_evidence(catalog, "beta", selector, model="fixture-selector",
                                       token_budget=1000000, kinds=("skill",))

    plain = run()
    enriched = run(layer="L1")
    projected, = enriched.pop("decision_cards")
    assert projected["ref"] == "checkout:alpha"
    assembly = enriched["retrieval"]["assembly"]
    charged = assembly.pop("decision_card_bytes")
    assert charged == len(encoded(projected["card"]))
    assembly["content_bytes"] -= charged
    assert enriched["retrieval"]["selection"]["selections"][0].pop("layer") == "L1"
    assert encoded(enriched) == encoded(plain)


def test_filters_record_all_exclusions(catalog):
    snapshot = catalog.snapshot(kinds=("skill",))
    assert snapshot["scope"]["considered"] == (
        len(snapshot["cards"]) + sum(snapshot["scope"]["excluded"].values())
    )
    assert snapshot["counts"] == {"skill": 2}


def test_counter_accounts_for_entire_input(catalog):
    seen = []

    def count(text):
        seen.append(text)
        return len(text)

    result = prepare_catalog_selection(
        catalog,
        "question",
        token_budget=100000,
        token_counter=count,
        tokenizer="fixture-chars",
        kinds=("skill",),
    )
    assert "question" in seen[0] and "instructions" in seen[0]
    assert result["accounting"]["input_tokens"] >= len(seen[-1])


def test_store_path_cannot_shadow_checkout_and_metadata_survives(catalog, tmp_path):
    # The store must be outside the checkout's protected parent.
    import tempfile

    from inferrsi.knowledge.knowledge_operations import Bundle
    from inferrsi.knowledge.knowledge_store import KnowledgeStore

    with tempfile.TemporaryDirectory() as directory:
        store = KnowledgeStore(__import__("pathlib").Path(directory), skill_root=catalog.skill_root)
        source = catalog._reader().read("checkout:beta")
        metadata = {
            **source.metadata,
            "id": "beta-copy",
            "state": "candidate",
            "applicability": {"dtype": "bf16"},
            "limitations": ["Source warning"],
        }
        store.create(Bundle(metadata, source.content, source.dependencies))
        catalog.store = store
        snapshot = catalog.snapshot(kinds=("skill",))
        card = next(c for c in snapshot["cards"] if c["ref"] == "store:beta-copy")
        assert card["conditions"] == {"dtype": "bf16"}
        assert "Source warning" in card["limitations"]
        edges = snapshot["references"]["checkout:alpha"]
        assert next(e for e in edges if e["kind"] == "entry")["ref"] == "checkout:beta"
        result = prepare_catalog_selection(catalog, "Beta", token_budget=1, kinds=("skill",))
        assert result["fallback"]["corpus_size"] == 3
        hit = next(i for i in result["fallback"]["items"] if i["id"] == "beta-copy")
        assert hit["read_args"][1] == "store:beta-copy"
        assert hit["read_args"][hit["read_args"].index("--revision") + 1] == card["revision"]
        assert "--store" in hit["read_args"]

        # A checkout can gain an ID after the store has already registered it.
        skill(catalog.skill_root, "beta-copy", "Different checkout procedure")
        snapshot = catalog.snapshot(kinds=("skill",))
        same_id = {c["ref"]: c["revision"] for c in snapshot["cards"] if c["id"] == "beta-copy"}
        assert set(same_id) == {"store:beta-copy", "checkout:beta-copy"}
        assert len(set(same_id.values())) == 2
        delivered = catalog.complete(snapshot["snapshot_id"], [selection(ref) for ref in same_id],
                                     expansion_depth=0, kinds=("skill",))["contexts"]
        assert {c["ref"]: c["revision"] for c in delivered} == same_id


def test_query_version_is_not_silently_dropped(catalog):
    body = catalog.skill_root / "alpha" / "SKILL.md"
    body.write_text(body.read_text().replace("../beta/SKILL.md", "../beta/SKILL.md?revision=old"))
    snapshot = catalog.snapshot()
    result = catalog.complete(snapshot["snapshot_id"], [selection("checkout:alpha")])
    assert [c["ref"] for c in result["contexts"]] == ["checkout:alpha"]
    assert any(
        p.get("stop") == "unsupported_version_or_query"
        for p in result["retrieval"]["assembly"]["paths"]
    )


def test_direct_skill_required_resources_are_atomic(catalog):
    required = catalog.skill_root / "alpha" / "LICENSE"
    required.write_text("Required attribution " * 100)
    snapshot = catalog.snapshot()
    result = catalog.complete(
        snapshot["snapshot_id"], [selection("checkout:alpha")], context_bytes=500
    )
    assert result["contexts"] == []
    assert result["omissions"][0]["required_bytes"] > 500
    result = catalog.complete(
        snapshot["snapshot_id"], [selection("checkout:alpha")], expansion_depth=0
    )
    assert any(r["path"] == "alpha/LICENSE" for r in result["contexts"][0]["resources"])


def test_record_declared_skill_link_reads_complete_resources(legacy_records):
    catalog = CatalogSelection()
    snapshot = catalog.snapshot()
    ref = "package:vllm.common.llm.bounded_serving_measurement"
    edges = snapshot["references"][ref]
    assert any(e["source_path"].startswith("record.json#skill_documents") for e in edges)
    result = catalog.complete(snapshot["snapshot_id"], [selection(ref)], expansion_bytes=1000000)
    paths = {r["path"] for c in result["contexts"] for r in c["resources"]}
    assert any(p.endswith("operation-performance/SKILL.md") for p in paths)
    assert any(p.endswith("commands-and-measurements.md") for p in paths)
    assert any(p.endswith("LICENSE") for p in paths)
    limited = catalog.complete(snapshot["snapshot_id"], [selection(ref)], expansion_bytes=1)
    assert limited["contexts"][0]["ref"] == ref
    omission = next(o for o in limited["omissions"] if o["reason"] == "context_limit")
    assert omission["scope"] == "resource" and omission["ref"] == ref
    assert omission["path"] == omission["via"]["path"]


def test_post_read_assessment_rejects_invented_quotes(catalog):
    from inferrsi.apps.workflows.catalog_selection import confirm_catalog_evidence

    snapshot = catalog.snapshot()
    result = catalog.complete(snapshot["snapshot_id"], [selection("checkout:alpha")])
    context = result["contexts"][0]
    assessment = dict(
        ref=context["ref"],
        revision=context["revision"],
        path="alpha/SKILL.md",
        quote="Alpha",
        claim="A method",
        reason="Source analogy only",
        validation_step="Replay on target",
        verdict="analogue",
        missing=["hardware"],
    )
    confirmed = confirm_catalog_evidence(result, [assessment])
    assert confirmed["assessments"][0]["claim"] == "A method"
    assert confirmed["assessments"][0]["reason"] == "Source analogy only"
    assert confirmed["assessments"][0]["source_verification_upgraded"] is False
    with pytest.raises(ValueError, match="quote"):
        confirm_catalog_evidence(result, [{**assessment, "quote": "invented passage"}])


@pytest.mark.parametrize("ref", [[], {}, None, 42])
def test_invalid_id_types_are_recoverable(catalog, ref):
    snapshot = catalog.snapshot(kinds=("skill",))
    with pytest.raises(SelectionError):
        catalog.complete(snapshot["snapshot_id"], [selection(ref)], kinds=("skill",))


def test_linked_procedure_declared_closure_not_optional_navigation(catalog):
    from inferrsi.knowledge.knowledge_operations import Bundle

    metadata = {
        "references": ["../required.md"],
        "provenance_readsets": ["../evidence.md"],
        "sources": [{"third_party_notices": "../NOTICE.txt"}],
    }
    body = "---\nname: linked\ndescription: test\nmetadata:\n  inferrsi: |\n    " + json.dumps(
        metadata
    )
    body += "\n---\nProcedure [optional](../missing.md)"
    original = catalog._reader().read("checkout:alpha")
    bundle = Bundle(
        original.metadata,
        {
            **original.content,
            "linked/SKILL.md": body.encode(),
            "required.md": b"mandatory",
            "evidence.md": b"provenance",
            "NOTICE.txt": b"attribution",
        },
        {},
    )

    class Reader:
        def read(self, ref, revision):
            assert revision == bundle.revision
            return bundle

    context, omission = catalog._reference_context(
        Reader(), "checkout:alpha", "linked/SKILL.md", bundle.revision, 10000
    )
    assert omission is None
    assert {"required.md", "evidence.md", "NOTICE.txt"} <= {r["path"] for r in context["resources"]}
    context, omission = catalog._reference_context(
        Reader(), "checkout:alpha", "linked/SKILL.md", bundle.revision, 1
    )
    assert context is None and omission["reason"] == "context_limit"


@pytest.mark.parametrize("prefix", ["", "dir/"])
def test_reference_context_root_and_nested_skill_parity(catalog, prefix):
    from inferrsi.knowledge.knowledge_operations import Bundle

    skill_path = f"{prefix}SKILL.md"
    in_bundle_ref = "dir/../shared/x.md" if not prefix else "../shared/x.md"
    in_bundle_root = "dir/../x.md" if not prefix else "../x.md"
    original = catalog._reader().read("checkout:alpha")
    content = {
        skill_path: b"---\nname: target\ndescription: test\n---\nProcedure body\n",
        f"{prefix}metadata.json": json.dumps(
            {
                "references": ["refs/guide.md", in_bundle_ref],
                "provenance_readsets": [in_bundle_root],
            }
        ).encode(),
        f"{prefix}sibling.md": b"sibling",
        f"{prefix}refs/guide.md": b"guide",
        f"{prefix}refs/NOTICE.txt": b"refs notice",
        "shared/x.md": b"shared",
        "x.md": b"root x",
        "NOTICE.txt": b"root notice",
        "LICENSE": b"root license",
        "unrelated/secret.md": b"secret",
        "other_skill/notes.md": b"other",
        "other_skill/NOTICE.txt": b"other notice",
    }
    bundle = Bundle(
        {**original.metadata, "entrypoint": skill_path, "required_resources": [skill_path]},
        content,
        {},
    )

    class Reader:
        def read(self, ref, revision):
            assert revision == bundle.revision
            return bundle

    context, omission = catalog._reference_context(
        Reader(), "checkout:alpha", skill_path, bundle.revision, 10000
    )
    assert omission is None
    paths = {resource["path"] for resource in context["resources"]}
    assert len(context["resources"]) == len(paths)
    assert paths == {
        skill_path,
        f"{prefix}metadata.json",
        f"{prefix}sibling.md",
        f"{prefix}refs/guide.md",
        f"{prefix}refs/NOTICE.txt",
        "shared/x.md",
        "x.md",
        "NOTICE.txt",
        "LICENSE",
    }
    assert "unrelated/secret.md" not in paths
    assert "other_skill/notes.md" not in paths
    assert "other_skill/NOTICE.txt" not in paths


@pytest.mark.parametrize(
    "field",
    ["references", "provenance_readsets", "sources.third_party_notices"],
)
@pytest.mark.parametrize(
    ("prefix", "bad_ref"),
    [
        ("", "/refs/guide.md"),
        ("", "../escape.md"),
        ("", ".."),
        ("", r"refs\guide.md"),
        ("", "missing.md"),
        ("dir/", "/refs/guide.md"),
        ("dir/", "../../escape.md"),
        ("dir/", "../.."),
        ("dir/", r"refs\guide.md"),
        ("dir/", "missing.md"),
    ],
)
def test_reference_context_rejects_invalid_declared_paths(catalog, field, prefix, bad_ref):
    from inferrsi.knowledge.knowledge_operations import Bundle

    skill_path = f"{prefix}SKILL.md"
    original = catalog._reader().read("checkout:alpha")
    if field == "sources.third_party_notices":
        metadata = {"sources": [{"type": "unknown", "third_party_notices": bad_ref}]}
    else:
        metadata = {field: [bad_ref]}
    content = {
        skill_path: b"---\nname: target\ndescription: test\n---\nProcedure body\n",
        f"{prefix}metadata.json": json.dumps(metadata).encode(),
        "refs/guide.md": b"root guide",
        "dir/refs/guide.md": b"nested guide",
    }
    bundle = Bundle(
        {**original.metadata, "entrypoint": skill_path, "required_resources": [skill_path]},
        content,
        {},
    )

    class Reader:
        def read(self, ref, revision):
            assert revision == bundle.revision
            return bundle

    context, omission = catalog._reference_context(
        Reader(), "checkout:alpha", skill_path, bundle.revision, 10000
    )
    assert context is None
    assert omission == {
        "ref": "checkout:alpha",
        "path": bad_ref,
        "reason": "required_resource_unavailable",
    }


def test_missing_optional_parser_keeps_visible_unreadable_cards(catalog, monkeypatch):
    from inferrsi.knowledge._knowledge_errors import MissingSkillsExtra
    from inferrsi.knowledge.knowledge_operations import KnowledgeReader

    def unavailable(*args, **kwargs):
        raise MissingSkillsExtra(str(catalog.skill_root / "private-install"))

    monkeypatch.setattr(KnowledgeReader, "_skill", unavailable)
    snapshot = catalog.snapshot(kinds=("skill",))
    assert len(snapshot["cards"]) == 2
    assert "private-install" not in json.dumps(snapshot)
    assert all(c["unreadable"]["reason"] == "MissingSkillsExtra" for c in snapshot["cards"])
    short = prepare_catalog_selection(catalog, "Beta", token_budget=100000, projection="short",
                                      kinds=("skill",))
    assert [c["unreadable"] for c in short["prompt"]["catalog"]["cards"]] == [
        c["unreadable"] for c in snapshot["cards"]
    ]
    result = catalog.complete(
        snapshot["snapshot_id"], [selection("checkout:alpha")], kinds=("skill",)
    )
    assert not result["contexts"]
    assert result["omissions"][0]["reason"] == "unreadable"


@pytest.fixture
def package_library(tmp_path, monkeypatch, legacy_records):
    from inferrsi.knowledge import catalog as records
    from inferrsi.knowledge import knowledge_find, knowledge_operations

    package = tmp_path / "package"
    library = package / "knowledge/data/skill_library"
    shutil.copytree(knowledge_find.installed_skill_root(), library)
    for record in legacy_records.iterdir():
        if record.name.endswith(".json"):
            (library / "records" / record.name).write_bytes(record.read_bytes())
    for module in (records, knowledge_find, knowledge_operations):
        monkeypatch.setattr(module, "files", lambda _: package)
    return library


@pytest.mark.parametrize("invalid", ["binary", "metadata"])
def test_optional_resource_failure_preserves_other_selections(package_library, invalid):
    owner = package_library / "systems/engines/vllm/sub-skills/operation-performance"
    if invalid == "binary":
        (owner / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    else:
        (owner / "metadata.json").write_text("{", encoding="utf-8")
    catalog = CatalogSelection()
    snapshot = catalog.snapshot(kinds=("record",))
    refs = ["package:vllm.common.llm.bounded_serving_measurement",
            "package:vllm.common.llm.runtime_and_kv_ownership"]
    result = catalog.complete(snapshot["snapshot_id"], [selection(ref) for ref in refs],
                              kinds=("record",), expansion_bytes=1000000)
    assert [c["ref"] for c in result["contexts"]] == refs
    omission, = result["omissions"]
    assert omission["scope"] == "resource" and omission["ref"] == refs[0]
    assert omission["reason"] == "invalid_resource"
    assert omission["path"].endswith("operation-performance/SKILL.md")
    # No partial closure or byte charge survives the failed expansion.
    assert [r["path"] for r in result["contexts"][0]["resources"]] == ["record.json"]
    delivered = [p for p in result["retrieval"]["assembly"]["paths"]
                 if p.get("status") == "delivered" and p.get("via")]
    assert len(delivered) == 1 and delivered[0]["via"]["from"] == refs[1]
    assert result["retrieval"]["assembly"]["expansion_bytes"] == delivered[0]["bytes"]


def test_optional_read_error_omits_private_path_and_continues(
    monkeypatch, tmp_path, legacy_records,
):
    catalog = CatalogSelection()
    snapshot = catalog.snapshot(kinds=("record",))
    refs = ["package:vllm.common.llm.bounded_serving_measurement",
            "package:vllm.common.llm.runtime_and_kv_ownership"]
    private = str(tmp_path / "private-source")
    read_resource = catalog._reference_context

    def read_or_deny(reader, ref, path, *args, **kwargs):
        if ref == refs[0]:
            raise PermissionError(13, "read denied", private)
        return read_resource(reader, ref, path, *args, **kwargs)

    monkeypatch.setattr(catalog, "_reference_context", read_or_deny)
    result = catalog.complete(snapshot["snapshot_id"], [selection(ref) for ref in refs],
                              kinds=("record",), expansion_bytes=1000000)
    assert [c["ref"] for c in result["contexts"]] == refs
    omission, = result["omissions"]
    assert omission["reason"] == "invalid_resource" and omission["scope"] == "resource"
    assert omission["ref"] == refs[0] and omission["path"] == omission["via"]["path"]
    assert private not in json.dumps(result)
    assert omission["error_type"] == "PermissionError"
    assembly = result["retrieval"]["assembly"]
    assert assembly["omissions"] == [omission]
    assert any(p["via"]["from"] == refs[1] and p.get("status") == "delivered"
               for p in assembly["paths"] if p.get("via"))


def test_optional_resource_revision_conflict_rejects_entire_snapshot(monkeypatch, legacy_records):
    from inferrsi.knowledge.knowledge_operations import RevisionConflict

    catalog = CatalogSelection()
    snapshot = catalog.snapshot(kinds=("record",))

    def changed(*args, **kwargs):
        raise RevisionConflict("Changed during optional read")

    monkeypatch.setattr(catalog, "_reference_context", changed)
    ref = "package:vllm.common.llm.bounded_serving_measurement"
    with pytest.raises(SelectionError) as error:
        catalog.complete(snapshot["snapshot_id"], [selection(ref)], kinds=("record",))
    assert error.value.code == "stale_snapshot"


def test_expansion_deduplicates_required_closure_before_budgeting(package_library):
    path = package_library / "records/vllm.common.llm.bounded_serving_measurement.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    extra = "data/skill_library/systems/engines/vllm/sub-skills/extend-validate/SKILL.md"
    record["skill_documents"]["other"] = extra
    path.write_text(json.dumps(record), encoding="utf-8")
    catalog = CatalogSelection()
    snapshot = catalog.snapshot(kinds=("record",))
    ref = "package:vllm.common.llm.bounded_serving_measurement"

    def complete(budget):
        return catalog.complete(snapshot["snapshot_id"], [selection(ref)],
                                kinds=("record",), expansion_bytes=budget)

    result = complete(1000000)
    context, = result["contexts"]
    resources = {r["path"]: r for r in context["resources"]}
    assert len(resources) == len(context["resources"])
    assert extra in resources
    assert "data/skill_library/systems/engines/vllm/LICENSE" in resources
    size = sum(len(r["content"].encode()) for p, r in resources.items() if p != "record.json")
    assert result["retrieval"]["assembly"]["expansion_bytes"] == size
    exact = complete(size)
    assert not exact["omissions"]
    assert exact["contexts"] == result["contexts"]
    limited = complete(size - 1)
    omission, = limited["omissions"]
    assert omission["scope"] == "resource" and omission["path"] == extra
    assert omission["reason"] == "context_limit"
    assert not any(r["path"] == extra for r in limited["contexts"][0]["resources"])
    assert omission["required_bytes"] == omission["available_bytes"] + 1


def test_short_prompt_has_identical_membership_and_its_own_budget(catalog):
    path = catalog.skill_root / "alpha" / "metadata.json"
    path.write_text(json.dumps({"limitations": ["界" * 150]}))
    options = dict(token_budget=100000, reserved_tokens=0, kinds=("skill",),
                   token_counter=len, tokenizer="fixture-characters")
    full = prepare_catalog_selection(catalog, "Beta", **options)
    short = prepare_catalog_selection(catalog, "Beta", projection="short", **options)
    assert short["snapshot_id"] == full["snapshot_id"]
    assert short["accounting"]["projection"] == "short"
    cards = short["prompt"]["catalog"]["cards"]
    originals = full["prompt"]["catalog"]["cards"]
    assert [c["ref"] for c in cards] == [c["ref"] for c in originals]
    assert cards[0]["conditions"] == originals[0]["conditions"]
    assert "engine_version" in cards[0]["missing_conditions"]
    assert "limitations" in cards[0]["preview_truncated"]
    assert len(cards[0]["limitations"].encode()) <= 200
    assert cards[1]["limitations"] is None
    options["token_budget"] = (short["accounting"]["input_tokens"]
                               + full["accounting"]["input_tokens"]) // 2
    assert prepare_catalog_selection(catalog, "Beta", **options)["status"] == "fallback"
    assert prepare_catalog_selection(catalog, "Beta", projection="short",
                                     **options)["status"] == "selection_required"


def test_priority_retries_uncovered_question_and_keeps_ties_stable(catalog):
    skill(catalog.skill_root, "huge", "x" * 8000)
    snapshot = catalog.snapshot(kinds=("skill",))
    choices = [selection("checkout:huge", questions=["timing", "quality"]),
               selection("checkout:beta", questions=["quality"]),
               selection("checkout:alpha", questions=["timing"])]
    options = dict(priority_questions=["timing", "quality", "target version"], kinds=("skill",),
                   context_bytes=500, expansion_items=0)
    for order in (choices, list(reversed(choices))):
        result = catalog.complete(snapshot["snapshot_id"], order, **options)
        assert [ctx["ref"] for ctx in result["contexts"]] == ["checkout:alpha", "checkout:beta"]
        trace = result["retrieval"]["selection"]
        assert trace["direct_read_order"] == ["checkout:huge", "checkout:alpha", "checkout:beta"]
        assert trace["questions_without_delivery"] == ["target version"]
        assert result["omissions"][0]["ref"] == "checkout:huge"


def test_tts_priority_expands_the_same_blocking_guide_in_either_order(legacy_records):
    catalog = CatalogSelection()
    refs = ("package:vllm_omni.common.audio.streaming_serving_measurement",
            "package:sglang_omni.common.audio.serving_and_streaming_quality")
    options = dict(kinds=("record",), expansion_items=1, priority_questions=["timing", "quality"])
    snapshot = catalog.snapshot(kinds=("record",))
    choices = [selection(ref, questions=[q]) for ref, q in zip(refs, options["priority_questions"])]
    for order in (choices, list(reversed(choices))):
        result = catalog.complete(snapshot["snapshot_id"], order, **options)
        first, second = result["contexts"]
        assert (first["ref"], second["ref"]) == refs
        assert any("first decoded packet" in r["content"] for r in first["resources"])
        assert [r["path"] for r in second["resources"]] == ["record.json"]


def test_cli_resubmits_short_snapshot_with_question_plan(catalog, tmp_path, capsys):
    from inferrsi.apps.cli import main

    args = ["catalog-select", "timing", "--projection", "short", "--priority-question", "timing",
            "--kinds", "skill", "--skill-root", str(catalog.skill_root)]
    assert main(args) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["prompt"]["catalog"]["projection"] == "short"
    assert prepared["prompt"]["priority_questions"] == ["timing"]
    answer = tmp_path.parent / (tmp_path.name + "-answer.json")
    answer.write_text(json.dumps({"snapshot_id": prepared["snapshot_id"], "selections": [
        selection("checkout:alpha"), selection("checkout:beta", questions=["timing"])
    ]}))
    assert main([*args, "--selection", str(answer)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["retrieval"]["selection"]["direct_read_order"] == [
        "checkout:beta", "checkout:alpha"
    ]


def test_explicit_installed_library_preserves_catalog_snapshot(tmp_path, capsys):
    from inferrsi.apps.cli import main

    command = [
        "catalog-select", "device health", "--kinds", "skill", "--projection", "short",
        "--token-budget", "4000000", "--context-bytes", "2000000", "--expansion-depth", "0",
    ]
    assert main(command) == 0
    implicit = json.loads(capsys.readouterr().out)
    assert main([*command, "--installed-library"]) == 0
    explicit = json.loads(capsys.readouterr().out)
    assert explicit["prompt"]["catalog"]["scope"]["library"] == "installed"
    assert explicit["snapshot_id"] == implicit["snapshot_id"]

    ref = "package:inferrsi.ascend.skills.ascend_device_health"
    answer = tmp_path / "selection.json"
    answer.write_text(json.dumps({
        "snapshot_id": implicit["snapshot_id"],
        "selections": [selection(ref, layer="L1")],
    }), encoding="utf-8")
    assert main([*command, "--installed-library", "--selection", str(answer)]) == 0
    result = json.loads(capsys.readouterr().out)
    decision, = result["decision_cards"]
    assert decision["ref"] == ref and "card" in decision


def _build_minimal_atomic_generation(tmp_path: Path) -> Path:
    import hashlib

    from inferrsi.knowledge.atomic.build import build_generation
    from inferrsi.knowledge.atomic.generation import PUBLIC_TASKS
    from inferrsi.knowledge.knowledge_operations import Bundle

    def make_atom(name: str, layer: str, body: bytes) -> Bundle:
        sha = hashlib.sha256(body).hexdigest()
        meta = {
            "id": name,
            "kind": "knowledge",
            "entrypoint": "body",
            "origin": ["local"],
            "sources": [{"type": "fixture", "sha256": sha}],
            "applicability": {},
            "state": "verified",
            "limitations": [],
            "attribution": [],
            "atom": {
                "layer": layer,
                "when": {},
                "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "source_span": {
                    "source_index": 0,
                    "byte_range": [0, len(body)],
                    "path": name,
                    "sha256": sha,
                },
            },
        }
        return Bundle(meta, {"body": body}, {})

    src = tmp_path / "source"
    (src / "atoms").mkdir(parents=True)
    (src / "compositions").mkdir(parents=True)
    atoms = [
        make_atom("nav", "L0", b"See guide.\n"),
        make_atom("rules", "L1", b"Rule body exceeding one byte.\n"),
        make_atom("guide", "L3", b"Full guide.\n"),
    ]
    nodes = {}
    for bundle in atoms:
        aid = bundle.metadata["id"]
        payload = {
            "metadata": bundle.metadata,
            "content": {"body": {"text": bundle.content["body"].decode("utf-8")}},
        }
        (src / "atoms" / f"{aid}.json").write_text(json.dumps(payload), encoding="utf-8")
        nodes[aid] = {"ref": f"package:{aid}", "revision": bundle.revision, "requires": []}

    for name in sorted(PUBLIC_TASKS | {"demo-entry"}):
        comp_meta = {
            "id": f"entry-{name}",
            "kind": "skill",
            "origin": ["local"],
            "sources": [{"type": "fixture", "sha256": "0" * 64}],
            "applicability": {},
            "state": "verified",
            "limitations": [],
            "attribution": [],
            "composition": {
                "when": {},
                "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "nodes": nodes,
                "routes": {
                    "navigate": {"layer": "L0", "required": ["nav"]},
                    "rules": {"layer": "L1", "required": ["rules"]},
                    "guide": {"layer": "L3", "required": ["guide"]},
                },
                "skill": {
                    "name": name,
                    "description": "Demo entry",
                    "body": "nav",
                    "resources": {"references/guide.md": "guide"},
                },
            },
        }
        (src / "compositions" / f"{name}.json").write_text(
            json.dumps({"metadata": comp_meta}), encoding="utf-8"
        )

    target = tmp_path / "_atomic"
    build_generation(src, target, permits=lambda _pin, _op: True)
    return target


def test_installed_catalog_non_projectable_l1_over_budget_maps_to_projection_unavailable(tmp_path):
    from inferrsi.knowledge.atomic.catalog import _InstalledCatalog
    from inferrsi.knowledge.atomic.generation import InstalledGeneration
    from inferrsi.knowledge.atomic.library import InstalledKnowledge

    target = _build_minimal_atomic_generation(tmp_path)
    cat = _InstalledCatalog(InstalledKnowledge(InstalledGeneration(target), installed_library=True))
    snap = cat.snapshot()
    card = next(c for c in snap["cards"] if c["ref"] == "package:entry-demo-entry")
    req = [selection(card["ref"], layer="L1")]

    for budget in (card["read_bytes"], card["read_bytes"] + 1, card["read_bytes"] + 10_000):
        delivered = cat.complete(
            snap["snapshot_id"], req, context_bytes=budget, expansion_depth=0
        )
        assert [ctx["ref"] for ctx in delivered["contexts"]] == [card["ref"]]
        assert delivered["decision_cards"] == [
            {
                "ref": card["ref"],
                "revision": card["revision"],
                "status": "projection_unavailable",
            }
        ]
        assert delivered["omissions"] == [
            {
                "ref": card["ref"],
                "revision": card["revision"],
                "scope": "decision_card",
                "reason": "projection_unavailable",
            }
        ]


def test_installed_catalog_legacy_package_l1_over_budget_reports_card_bytes(tmp_path):
    from types import SimpleNamespace

    from inferrsi.knowledge.atomic.catalog import _InstalledCatalog
    from inferrsi.knowledge.atomic.composition import AtomPin
    from inferrsi.knowledge.atomic.generation import InstalledGeneration
    from inferrsi.knowledge.atomic.legacy_package import InstalledLegacyPackage
    from inferrsi.knowledge.atomic.library import InstalledKnowledge
    from inferrsi.knowledge.atomic.reader import GroupDelivery
    from inferrsi.knowledge.atomic.request import PinnedRead
    from inferrsi.knowledge.catalog_selection import _selected_decisions

    target = _build_minimal_atomic_generation(tmp_path)
    generation = InstalledGeneration(target)
    legacy_ref = "package:legacy.demo.record"
    legacy_rev = "sha256:" + "a" * 64
    card_payload = {
        "status": "partial",
        "missing_fields": ["verification"],
        "summary": "Legacy decision summary",
    }
    card_size = len(json.dumps(card_payload, separators=(",", ":")).encode("utf-8"))
    frozen_l1 = json.dumps(
        {
            "ref": legacy_ref,
            "revision": legacy_rev,
            "card_bytes": card_size,
            "body_resource": "record.json",
            "source_resource": "record.json",
            "status": "partial",
            "card": card_payload,
        },
        separators=(",", ":"),
    ).encode("utf-8")

    class StubProjection:
        def read_selection(self, ref, *, revision, layer, max_bytes, context, resource=None,
                           compact=False):
            if layer == "L3":
                return GroupDelivery(
                    bodies=(b"{}",),
                    receipt={"status": "delivered", "delivered": [{"ref": ref, "bytes": 2}]},
                )
            return GroupDelivery(
                bodies=(frozen_l1,),
                receipt={"status": "delivered", "delivered": [{"ref": ref, "bytes": card_size}]},
            )

    generation.legacy_packages[legacy_ref] = InstalledLegacyPackage(
        pin=AtomPin(legacy_ref, legacy_rev),
        document=SimpleNamespace(alias="record.json", size=24, sha256="0" * 64),
        allowed=frozenset({("L1", None), ("L2", "record.json")}),
        projection=StubProjection(),
        derivation=None,
    )
    atomic = InstalledKnowledge(generation, installed_library=True)
    cat = _InstalledCatalog(atomic)

    over = atomic.read(
        PinnedRead(
            ref=legacy_ref,
            revision=legacy_rev,
            layer="L1",
            max_bytes=card_size - 1,
            installed_library=True,
        )
    )
    assert over["status"] == "over_budget"
    assert over["card_bytes"] == card_size
    assert over["max_bytes"] == card_size - 1
    assert over["missing_fields"] == ["verification"]
    assert over["receipt"]["required_bytes"] == card_size
    assert "card" not in over

    exact = atomic.read(
        PinnedRead(
            ref=legacy_ref,
            revision=legacy_rev,
            layer="L1",
            max_bytes=card_size,
            installed_library=True,
        )
    )
    assert exact["status"] == "partial" and exact["card"] == card_payload

    l2_over = atomic.read(
        PinnedRead(
            ref=legacy_ref,
            revision=legacy_rev,
            layer="L2",
            max_bytes=1,
            installed_library=True,
        )
    )
    assert l2_over["status"] == "over_budget" and "card_bytes" not in l2_over

    l3_ok = atomic.read(
        PinnedRead(
            ref=legacy_ref,
            revision=legacy_rev,
            layer="L3",
            max_bytes=16,
            installed_library=True,
        )
    )
    assert l3_ok["status"] == "delivered" and l3_ok["bodies"] == [{"text": "{}"}]

    results, omissions, charged = _selected_decisions(
        {legacy_ref: selection(legacy_ref, layer="L1")},
        {legacy_ref: {"revision": legacy_rev}},
        {legacy_ref: object()},
        card_size - 1,
        cat._decision_card,
    )
    assert charged == 0
    assert results == [
        {
            "ref": legacy_ref,
            "revision": legacy_rev,
            "status": "over_budget",
            "card_bytes": card_size,
            "body_resource": "record.json",
            "source_resource": "record.json",
            "max_bytes": card_size - 1,
            "missing_fields": ["verification"],
        }
    ]
    assert omissions == [
        {
            "ref": legacy_ref,
            "revision": legacy_rev,
            "scope": "decision_card",
            "reason": "over_budget",
            "available_bytes": card_size - 1,
            "required_bytes": card_size,
        }
    ]

    exact_results, exact_omissions, exact_charged = _selected_decisions(
        {legacy_ref: selection(legacy_ref, layer="L1")},
        {legacy_ref: {"revision": legacy_rev}},
        {legacy_ref: object()},
        card_size,
        cat._decision_card,
    )
    assert exact_charged == card_size
    assert exact_omissions == []
    assert exact_results == [
        {
            "ref": legacy_ref,
            "revision": legacy_rev,
            "status": "partial",
            "card_bytes": card_size,
            "body_resource": "record.json",
            "source_resource": "record.json",
            "card": card_payload,
        }
    ]
