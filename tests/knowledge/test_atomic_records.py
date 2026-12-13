import hashlib
import json
import shutil
from argparse import Namespace
from collections import Counter
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
from inferrsi.apps.workflows.knowledge import read_selection
from inferrsi.knowledge import atomic_generation
from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import (
    GENERATION_SELECTOR,
    SEAL,
    InstalledGeneration,
    digest,
)
from inferrsi.knowledge.atomic_json import matches_span, member_spans
from inferrsi.knowledge.decision_cards import DecisionSource
from inferrsi.knowledge.knowledge_operations import Bundle
from tests.knowledge.historical_records import historical_pair
from tests.knowledge.pinned_library_fixtures import stage_library_atom
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root, write_json
from tests.knowledge.test_atomic_reader import RELEASE, allow

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/atomic-reader"
BASELINE = json.loads((FIXTURES / "record-domain-v0.3.4.json").read_bytes())
LIBRARY = FIXTURES.parents[2] / "src/inferrsi/knowledge"
SELF_CONTAINED = sorted(
    ref for ref, row in BASELINE["records"].items() if row["old_required_count"] == 1
)
RECORD_PATH = "src/inferrsi/knowledge/data/skill_library/records"
ATTACHED = "package:mlx.mlx.execution.cross_stream_dependency"
ATTACHMENT = "data/skill_library/systems/frameworks/mlx/lazy-evaluation-stream-lifetimes/SKILL.md"
ATTACHMENT_SHA = "2545b8694a7b1a2ad30f1c95529b177b4117695e0b55fd748c3599975561f19a"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture(scope="module")
def originals():
    path = FIXTURES / "record-sources-v0.3.4.zip"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == BASELINE["release_record_files_sha256"]
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    guide = files.pop("records/README.md")
    assert hashlib.sha256(guide).hexdigest() == BASELINE["author_guide_sha256"]
    return {f"package:{Path(name).stem}": body for name, body in files.items()}


def test_release_inventory_preserves_both_record_dependency_shapes(originals):
    rows = BASELINE["records"]
    assert originals.keys() == rows.keys()
    assert Counter(row["old_required_count"] for row in rows.values()) == {1: 30, 716: 18}


@pytest.mark.parametrize("ref", sorted(BASELINE["records"]))
def test_record_l1_contract_matches_the_published_release_card(originals, ref):
    row = BASELINE["records"][ref]
    raw = originals[ref]
    record = json.loads(raw)
    assert ref == "package:" + record["id"]
    assert hashlib.sha256(raw).hexdigest() == row["original_sha256"]
    assert hashlib.sha256(canonical(record)).hexdigest() == row["record_sha256"]
    assert row["old_required_count"] == 1 + (
        BASELINE["shared_resource_count"] if record.get("skill_documents") else 0
    )

    # The independently installed v0.3.4 CLI supplied both goldens. This replay
    # uses only the archived Record, without consulting the working library.
    source = DecisionSource(ref, row["revision"], "record", "record.json", "record.json", record)
    card = source.project()["card"]
    assert card["status"] == "complete" and not card["missing_fields"]
    assert len(canonical(card)) == row["l1_card_bytes"]
    assert hashlib.sha256(canonical(card)).hexdigest() == row["l1_card_sha256"]
    required = set(row["l1_required_pointers"])
    assert {"/" + key for key in card["declared"]} <= required <= {"/" + key for key in record}
    assert card["declared"] == {key: record[key] for key in card["declared"]}


def test_pre_cutover_descriptors_match_the_pinned_replay_set(originals):
    # Independent digest over parsed descriptors from 46736b7a, before the source switch.
    pairs = {ref: historical_pair(originals[ref], RELEASE) for ref in [*SELF_CONTAINED, ATTACHED]}
    assert hashlib.sha256(canonical(pairs)).hexdigest() == (
        "9d7b70c31986cf123486d2aeddd3b099843877b2d47eb1c512ad163b4f48e09a"
    )


def record_sources(root, originals, refs):
    author = make_author_root(root)
    release = root / "pinned-source"
    shutil.copytree(RELEASE_ROOT, release)
    (release / RECORD_PATH).mkdir(parents=True)
    for ref in refs:
        name = ref.removeprefix("package:")
        (release / RECORD_PATH / (name + ".json")).write_bytes(originals[ref])
        atom, composition = historical_pair(originals[ref], RELEASE)
        write_json(author / "atoms" / f"{name}.original.json", atom)
        write_json(author / "compositions" / f"{name}.json", composition)
    return author, release


def attached_sources(root, originals):
    author, release = record_sources(root, originals, [ATTACHED])
    descriptor = LIBRARY / "atoms/lazy-evaluation-stream-lifetimes.original.json"
    # The same Skill bytes are repinned with the paired Record. Recover the old
    # source commit only if the complete historical descriptor still matches.
    historical = json.loads(descriptor.read_bytes())
    historical["metadata"]["sources"][0]["commit"] = RELEASE
    assert hashlib.sha256(canonical(historical)).hexdigest() == (
        "7c24b9516b3288dca0aa91c397155f6ea0d2f3c130cd76c925c87bbd07a14aea"
    )
    write_json(root / descriptor.name, historical)
    attachment = stage_library_atom(root / descriptor.name, author, release)
    assert hashlib.sha256(attachment).hexdigest() == ATTACHMENT_SHA
    return author, release, attachment


@pytest.fixture(scope="module")
def installed_records(tmp_path_factory, originals):
    root = tmp_path_factory.mktemp("record-domain")
    author, release = record_sources(root, originals, SELF_CONTAINED)
    target = root / "install"
    generation = build_generation(author, target, permits=allow, source_roots={RELEASE: release})
    return InstalledGeneration(target, expected=generation)


def test_installed_record_catalog_and_context_use_the_sealed_records(
    installed_records, originals, monkeypatch, capsys,
):
    from inferrsi.apps import cli as commands

    cli = AtomicKnowledgeCLI(installed_records)
    monkeypatch.setattr(AtomicKnowledgeCLI, "installed", lambda **_options: cli)
    ref = "package:cache_dit.common.diffusion.residual_cache_calibration"
    record_id = ref.removeprefix("package:")
    expected = json.loads(originals[ref])

    assert commands.main(["knowledge", "show", record_id]) == 0
    assert json.loads(capsys.readouterr().out) == expected

    filters = ["--repo-type", "cache_dit", "--backend", "cuda"]
    assert commands.main(["knowledge", "list", *filters, "--limit", "1", "--explain"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["items"] == [expected]
    assert listed["retrieval"]["items"][0]["ref"] == ref

    assert commands.main(["context", "--id", ref]) == 0
    exact_context = capsys.readouterr().out
    assert expected["title"] in exact_context
    assert expected["sources"][0]["url"] in exact_context
    assert commands.main(["context", *filters, "--limit", "1"]) == 0
    assert capsys.readouterr().out == exact_context

    with pytest.raises(SystemExit, match="2"):
        commands.main(["knowledge", "show", f"{record_id}.original"])
    assert "Unknown knowledge ID" in capsys.readouterr().err


@pytest.mark.parametrize("hosted", [True, False], ids=["hosted", "explicit-generation"])
def test_find_filters_installed_records_by_backend(
    tmp_path, originals, monkeypatch, capsys, hosted,
):
    from inferrsi.apps import cli as commands

    cuda = "package:pytorch.cuda.compiler.cudagraph_shapes_and_lifetimes"
    common = "package:cache_dit.common.diffusion.residual_cache_calibration"
    ascend = "package:qwen3_tts_engine.ascend.audio.codec_constants_and_state"
    refs = (cuda, common, ascend)
    author, release = record_sources(tmp_path, originals, refs)
    target = tmp_path / "_atomic"
    generation = build_generation(author, target, permits=allow, source_roots={RELEASE: release})
    monkeypatch.setattr(
        atomic_generation, "__file__", str(tmp_path / "knowledge/atomic/generation.py"),
    )
    if hosted:
        monkeypatch.delenv(GENERATION_SELECTOR, raising=False)
    else:
        monkeypatch.setenv(GENERATION_SELECTOR, generation)
    seal = digest((target / SEAL).read_bytes()) if hosted else None

    query = " ".join(ref.removeprefix("package:") for ref in refs)
    args = ["find", query, "--kinds", "record", "--no-external", "--json"]
    assert commands.main(args, bundled_seal=seal) == 0
    unrestricted = json.loads(capsys.readouterr().out)
    assert {item["read_args"][1] for item in unrestricted["items"]} == set(refs)

    assert commands.main([*args, "--backend", "cuda"], bundled_seal=seal) == 0
    filtered = json.loads(capsys.readouterr().out)
    assert filtered["knowledge_generation"] == generation
    assert {item["read_args"][1] for item in filtered["items"]} == {cuda, common}


@pytest.mark.parametrize(("expected_status", "missing_fields"), [
    ("complete", []),
    ("partial", ["validation"]),
])
def test_public_find_opens_an_installed_record_card(
    installed_records, monkeypatch, capsys, expected_status, missing_fields,
):
    from inferrsi.apps import cli as commands

    cli = AtomicKnowledgeCLI(installed_records)
    monkeypatch.setattr(AtomicKnowledgeCLI, "installed", lambda **_options: cli)
    ref = "package:cache_dit.common.diffusion.residual_cache_calibration"
    revision = installed_records.compositions[ref]["revision"]
    if missing_fields:
        decision_source = cli.records.decision_source

        def without_validation(record_ref, record_revision):
            source = decision_source(record_ref, record_revision)
            if record_ref != ref or source is None:
                return source
            record = dict(source.record)
            del record["validation_plan"]
            return replace(source, record=record)

        monkeypatch.setattr(cli.records, "decision_source", without_validation)

    assert commands.main([
        "find", "residual cache calibration diffusion schedule", "--kinds", "record",
        "--limit", "5", "--decision-cards", "--no-external", "--json",
    ]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["knowledge_generation"] == installed_records.generation
    selected = found["items"][0]["decision_card"]
    assert selected["read_args"] == ["read", ref, "--revision", revision, "--layer", "L1"]

    assert commands.main([*selected["read_args"], "--max-bytes", str(selected["card_bytes"])]) == 0
    result = json.loads(capsys.readouterr().out)
    assert selected["status"] == result["status"] == result["card"]["status"] == expected_status
    assert result["card"]["missing_fields"] == missing_fields
    assert result["card"]["revision"] == revision
    assert len(canonical(result["card"])) == selected["card_bytes"]


def delivered_record_fields(installed, delivery, raw):
    """Reconstruct only fields present in the returned, independently pinned source spans."""
    assert delivery.receipt["status"] == "delivered"
    assert delivery.receipt["body_bytes"] == sum(map(len, delivery.bodies))
    fields, claims = {}, {}
    for item, body in zip(delivery.receipt["delivered"], delivery.bodies, strict=True):
        assert item["source_range_verification"] == "verified_at_build"
        assert item["source"]["commit"] == RELEASE
        lo, hi = item["source_byte_range"]
        assert body == raw[lo:hi]
        assert hashlib.sha256(body).hexdigest() == item["source_sha256"]
        _, atom = installed.read_resolved(item["ref"], revision=item["revision"])
        pointers = atom.metadata["atom"]["source_pointers"]
        if pointers == [""]:
            assert len(delivery.bodies) == 1 and body == raw
            return json.loads(body)
        if pointers[0].startswith("/claims/"):
            assert len(pointers) == 1
            index = int(pointers[0].removeprefix("/claims/"))
            assert index not in claims
            claims[index] = json.loads(body)
        else:
            fragment = json.loads(b"{" + body + b"}")
            assert ["/" + key for key in fragment] == pointers
            assert not fields.keys() & fragment.keys()
            fields.update(fragment)
    if claims:
        fields["claims"] = [claims[i] for i in range(len(claims))]
    return fields


@pytest.mark.parametrize("ref", SELF_CONTAINED)
def test_public_installed_record_replays_the_wheel_decision(installed_records, originals, ref):
    cli = AtomicKnowledgeCLI(installed_records)
    row = BASELINE["records"][ref]
    revision = installed_records.compositions[ref]["revision"]

    def read(**overrides):
        arguments = {
            "id": ref,
            "revision": revision,
            "layer": "L1",
            "skill_root": None,
            "store": None,
            "resource": None,
            "compact": False,
            "material": False,
            "omit_resources": False,
            "finding": None,
            "max_bytes": None,
            "installed_library": False,
        }
        return cli.read(Namespace(**{**arguments, **overrides}))

    result = read()
    replay = canonical({**result["card"], "revision": row["revision"]})
    assert len(replay) == row["l1_card_bytes"]
    assert hashlib.sha256(replay).hexdigest() == row["l1_card_sha256"]
    assert read(max_bytes=result["card_bytes"])["card"] == result["card"]
    assert "card" not in read(max_bytes=result["card_bytes"] - 1)
    assert read(revision=row["revision"])["status"] == "unavailable_revision"
    resource = read(layer=None, resource="record.json", omit_resources=True)
    assert resource["content"].encode() == canonical(json.loads(originals[ref]))
    with pytest.raises(ValueError, match="Resource not found"):
        read(layer=None, resource="README.md")
    with pytest.raises(ValueError, match="public composition"):
        read(id=ref.removeprefix("package:"))


@pytest.mark.parametrize("ref", SELF_CONTAINED)
def test_installed_record_layers_replay_the_wheel_decision(installed_records, originals, ref):
    raw = originals[ref]
    record = json.loads(raw)
    row = BASELINE["records"][ref]
    revision = installed_records.catalog[ref]["revision"]
    _, bundle = installed_records.read_resolved(ref, revision=revision)
    assert bundle.content == {"record.json": canonical(record)}
    assert bundle.metadata["required_resources"] == ["record.json"] and not bundle.dependencies
    assert bundle.metadata["sources"][1:] == record["sources"]
    assert bundle.metadata["verification"] == record["verification"]
    assert bundle.metadata["state"] == record["status"]
    assert bundle.metadata["attribution"] == record.get("attribution", record["sources"])

    def select(layer, budget, *, context=None, **kwargs):
        return read_selection(installed_records, ref, revision=revision, layer=layer,
                              max_bytes=budget, context=context or {}, permits=allow, **kwargs)

    for layer in ("L0", "L1", "L2", "L3"):
        result = select(layer, len(raw))
        fields = delivered_record_fields(installed_records, result, raw)
        assert fields == {key: record[key] for key in fields}
        if layer == "L0":
            assert {"id", "title", "summary", "status", "verification"} <= fields.keys()
            if record.get("translations"):
                assert "translations" not in fields
                translated = select(layer, len(raw), context={"locale": "zh-CN"})
                assert delivered_record_fields(installed_records, translated, raw) == {
                    **fields, "translations": record["translations"]}
        elif layer == "L1":
            assert {"/" + key for key in fields} == set(row["l1_required_pointers"])
            # The release pin is the only substituted field in the card comparison.
            source = DecisionSource(ref, revision, "record", "record.json", "record.json", fields)
            card = source.project()["card"]
            assert card == DecisionSource.from_bundle(ref, bundle, bundle.view()).project()["card"]
            assert card["status"] == "complete"
            replay = canonical({**card, "revision": row["revision"]})
            assert (len(replay), hashlib.sha256(replay).hexdigest()) == (
                row["l1_card_bytes"], row["l1_card_sha256"])
            size = result.receipt["body_bytes"]
            assert select(layer, size) == result
            short = select(layer, size - 1)
            assert short.receipt["status"] == "over_budget" and not short.bodies
            assert short.receipt["required_bytes"] == size and not short.receipt["delivered"]
        elif layer == "L2":
            assert {"applicability", "limitations", "verification", "sources", "status",
                    "recommendations", "validation_plan"} <= fields.keys()
        else:
            assert result.bodies == (raw,)
    exact = select("L3", len(raw), resource="record.json")
    assert exact.receipt["status"] == "delivered" and exact.bodies == (raw,)
    (item,) = exact.receipt["delivered"]
    assert item["source_sha256"] == hashlib.sha256(raw).hexdigest()
    short = select("L3", len(raw) - 1, resource="record.json")
    assert short.receipt["status"] == "over_budget" and not short.bodies
    assert short.receipt["required_bytes"] == len(raw) and not short.receipt["delivered"]
    wrong = select("L3", len(raw), resource="./record.json")
    assert wrong.receipt["status"] == "resource_unavailable" and not wrong.bodies
    assert select("L1", len(raw), finding="id:unknown").receipt["status"] == "not_applicable"


def test_record_identity_and_required_permissions_are_atomic(installed_records):
    ref = SELF_CONTAINED[0]
    revision = installed_records.catalog[ref]["revision"]
    request = dict(revision=revision, layer="L1", context={}, max_bytes=1_000_000, permits=allow)
    denied_ref = ref + ".original.verification"
    for reference, change, reason in (
        (ref.replace("package:", "checkout:"), {}, "unavailable_revision"),
        (ref, {"revision": BASELINE["records"][ref]["revision"]}, "unavailable_revision"),
        (ref, {"permits": lambda pin, op: pin.ref != denied_ref}, "permission_denied"),
    ):
        result = read_selection(installed_records, reference, **{**request, **change})
        assert result.receipt["status"] == reason and result.receipt["body_bytes"] == 0
        assert not result.bodies and not result.receipt["delivered"]


def test_attached_record_public_decision_and_required_resource_grants(tmp_path, originals):
    raw = originals[ATTACHED]
    row = BASELINE["records"][ATTACHED]
    author, release, attachment = attached_sources(tmp_path, originals)
    target = tmp_path / "install"
    generation = build_generation(author, target, permits=allow, source_roots={RELEASE: release})
    cli = AtomicKnowledgeCLI(InstalledGeneration(target, expected=generation))
    (document,) = cli.corpus(("record",)).documents
    hit = cli.find_view(document, 1.0, ["mlx"], True)
    decision = hit["decision_card"]
    ref, revision = decision["ref"], decision["revision"]
    assert ref == ATTACHED
    assert decision["read_args"] == ["read", ref, "--revision", revision, "--layer", "L1"]
    assert hit["knowledge_generation"] == generation

    def read(**overrides):
        arguments = dict(id=ref, revision=revision, layer="L1", skill_root=None, store=None,
                         resource=None, compact=False, material=False, omit_resources=False,
                         finding=None, max_bytes=None, installed_library=False)
        return cli.read(Namespace(**{**arguments, **overrides}))

    size = decision["card_bytes"]
    assert size == row["l1_card_bytes"]
    exact = read(max_bytes=size)
    assert decision["status"] == exact["status"] == "complete"
    assert exact["card_bytes"] == size
    historical_card = canonical({**exact["card"], "revision": row["revision"]})
    assert hashlib.sha256(historical_card).hexdigest() == row["l1_card_sha256"]
    short = read(max_bytes=size - 1)
    assert short["status"] == "over_budget" and "card" not in short
    assert read(revision=row["revision"])["status"] == "unavailable_revision"
    record_args = dict(layer=None, resource="record.json", omit_resources=True)
    assert read(**record_args)["content"].encode() == canonical(json.loads(raw))
    inventory = read(layer=None)
    assert inventory["required_resources"] == [ATTACHMENT, "record.json"]
    assert inventory["resources"][ATTACHMENT] == ATTACHMENT_SHA
    attached_args = dict(layer=None, resource=ATTACHMENT, material=True, omit_resources=True)
    assert read(**attached_args)["content"].encode() == attachment

    exact_asset = read(layer="L3", resource=ATTACHMENT, max_bytes=len(attachment))
    assert exact_asset["status"] == "delivered"
    assert exact_asset["content"].encode() == attachment
    (source,) = exact_asset["receipt"]["delivered"]
    assert source["source"]["commit"] == RELEASE
    assert source["source_range_verification"] == "verified_at_build"
    assert source["source"]["sha256"] == ATTACHMENT_SHA
    group_size = len(attachment) + len(raw)
    exact_group = read(layer="L3", max_bytes=group_size)
    assert exact_group["status"] == "delivered"
    assert [item["text"].encode() for item in exact_group["bodies"]] == [attachment, raw]
    short_group = read(layer="L3", max_bytes=group_size - 1)
    assert short_group["status"] == "over_budget"
    assert short_group["receipt"]["required_bytes"] == group_size
    assert not short_group["bodies"] and not short_group["receipt"]["delivered"]

    denied_pin = source["ref"]
    cli.reader.permits = lambda pin, op: op == "read" and pin.ref != denied_pin
    denied = read(layer="L3", max_bytes=group_size)
    assert denied["status"] == "permission_denied"
    assert denied["receipt"]["body_bytes"] == 0
    assert not denied["bodies"] and not denied["receipt"]["delivered"]
    denied_asset = read(layer="L3", resource=ATTACHMENT)
    assert denied_asset["status"] == "permission_denied" and "content" not in denied_asset
    with pytest.raises(ValueError, match="Installed Record resource denied"):
        read(**attached_args)
    with pytest.raises(ValueError, match="Installed Record resources denied"):
        read(layer=None)
    assert read(**record_args)["content"].encode() == canonical(json.loads(raw))
    assert read(max_bytes=size) == exact


@pytest.mark.parametrize(("change", "reason"), [
    ("missing asset", "must cover its declared original resources"),
    ("reverse group", "must deliver required resources in order"),
])
def test_attached_record_requires_exact_named_resource_group(tmp_path, originals, change, reason):
    author, release, _ = attached_sources(tmp_path, originals)
    path = author / "compositions" / (ATTACHED.removeprefix("package:") + ".json")
    spec = json.loads(path.read_bytes())
    if change == "missing asset":
        del spec["record_resources"][ATTACHMENT]
    else:
        spec["metadata"]["composition"]["routes"]["source"]["required"].reverse()
    write_json(path, spec)
    target = tmp_path / "install"
    with pytest.raises(ValueError, match=reason):
        build_generation(author, target, permits=allow, source_roots={RELEASE: release})
    assert not target.exists()


def test_source_pointers_select_exact_members_in_the_original_utf8():
    source = r'  {"文\/字~" : [ "同", "同" ], "other":{}, "last": {"":true} }'.encode()
    members = member_spans(source)
    array = "/文~1字~0"
    first = source.index('"同"'.encode())
    size = len('"同"'.encode())
    second = source.index('"同"'.encode(), first + size)
    assert matches_span(members, [array + "/0"], first, first + size)
    assert matches_span(members, [array + "/1"], second, second + size)
    assert matches_span(members, [array + "/0", array + "/1"], first, second + size)
    assert not matches_span(members, [array + "/1"], first, first + size)
    assert not matches_span(members, [array + "/01"], second, second + size)
    assert not matches_span(members, [array + "/0"], first, first + size + 1)

    start, end = source.index(b'"'), source.index(b"true}") + len(b"true}")
    assert matches_span(members, [array, "/other", "/last"], start, end)
    assert not matches_span(members, [array, "/last"], start, end)
    assert not matches_span(members, [array, "/last", "/other"], start, end)
    assert not matches_span(members, [array, "/other", "/other", "/last"], start, end)
    assert not matches_span(members, [array + "/0", "/other"], first, source.index(b"{}") + 2)
    assert matches_span(members, ["/last/"], source.index(b'""'), end - 1)


def test_duplicate_decoded_member_names_have_no_unique_source_pointer():
    with pytest.raises(ValueError, match="Duplicate JSON member at /nested/a"):
        member_spans(br'{"nested":{"a": 1, "\u0061": 2}}')


@pytest.mark.parametrize(("change", "reason"), [
    ("unknown node", "declared source node"),
    ("partial source", "complete L3 original"),
    ("wrong Record", "match its identity"),
    ("wrong part digest", "declared source digest"),
    ("outside original", "Invalid source range"),
    ("wrong existing pointer", "JSON pointers do not match the source range"),
])
def test_invalid_record_candidate_never_publishes(tmp_path, originals, change, reason):
    ref = SELF_CONTAINED[0]
    name = ref.removeprefix("package:")
    author, release = record_sources(tmp_path, originals, [ref])
    path = author / "compositions" / (name + ".json")
    if change in {"wrong part digest", "outside original", "wrong existing pointer"}:
        path = author / "atoms" / (name + ".original.json")
    spec = json.loads(path.read_bytes())
    if change == "unknown node":
        spec["content"]["record.json"]["record_node"] = "missing"
    elif change == "partial source":
        spec["content"]["record.json"]["record_node"] = "scope"
    elif change == "wrong Record":
        spec["metadata"]["id"] = "another-record"
    elif change == "wrong part digest":
        spec["parts"]["scope"]["sha256"] = "0" * 64
    elif change == "wrong existing pointer":
        # A stale composition pin must not mask acceptance of the mislabelled part.
        (author / "compositions" / (name + ".json")).unlink()
        assert spec["parts"]["status"]["pointers"] == ["/status"]
        spec["parts"]["status"]["pointers"] = ["/summary"]
    else:
        spec["parts"]["scope"]["byte_range"][1] = len(originals[ref]) + 1
    write_json(path, spec)
    target = tmp_path / "install"
    with pytest.raises(ValueError, match=reason):
        build_generation(author, target, permits=allow, source_roots={RELEASE: release})
    assert not target.exists()


def test_attached_record_cannot_be_published_as_self_contained(tmp_path, originals):
    ref = next(ref for ref in originals if BASELINE["records"][ref]["old_required_count"] == 716)
    raw = originals[ref]
    record = json.loads(raw)
    assert record["skill_documents"]
    name = record["id"]
    sha = hashlib.sha256(raw).hexdigest()
    author = make_author_root(tmp_path)
    source = RECORD_PATH + "/" + name + ".json"
    release = tmp_path / "release"
    shutil.copytree(RELEASE_ROOT, release)
    (release / source).parent.mkdir(parents=True)
    (release / source).write_bytes(raw)

    original, composition = historical_pair(originals[SELF_CONTAINED[0]], RELEASE)
    meta = original["metadata"]
    meta["id"] = name + ".original"
    meta["sources"][0].update(path=source, sha256=sha)
    meta["atom"]["source_span"].update(path=source, sha256=sha, byte_range=[0, len(raw)])
    (author / "atoms/inputs/record.json").write_bytes(raw)
    write_json(author / "atoms" / (name + ".json"), {
        "metadata": meta, "content": {"record.json": {"path": "inputs/record.json"}}})
    composition["metadata"]["id"] = name
    composition["metadata"]["composition"]["nodes"]["original"] = {
        "ref": "package:" + meta["id"], "revision": Bundle(meta, {"record.json": raw}, {}).revision,
    }
    write_json(author / "compositions" / (name + ".json"), composition)
    target = tmp_path / "install"
    with pytest.raises(ValueError, match="self-contained"):
        build_generation(author, target, permits=allow, source_roots={RELEASE: release})
    assert not target.exists()
