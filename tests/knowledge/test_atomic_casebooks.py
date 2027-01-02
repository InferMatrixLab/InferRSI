"""Casebooks comparison inputs from the released v0.3.4 wheel and its native Reader."""

import hashlib
import json
import shutil
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
from inferrsi.apps.workflows.knowledge import read_selection
from inferrsi.knowledge.atomic.ranking_policy import DEFAULT_RANKING_POLICY
from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from inferrsi.knowledge.decision_cards import DecisionSource, UnknownFinding
from tests.knowledge.pinned_library_fixtures import (
    historical_descriptor,
    revise_composition_nodes,
    stage_historical_atom,
    stage_historical_composition,
)
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root, write_json
from tests.knowledge.test_atomic_reader import allow

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "atomic-reader"
ATOMS = FIXTURES.parents[2] / "src" / "inferrsi" / "knowledge" / "atoms"
RELEASE_COMMIT = "e2f3be102c66c358803ed2186ed67bf627ebcbdf"
BASELINE = json.loads((FIXTURES / "casebook-domain-v0.3.4.json").read_bytes())
CASES = {ref: row for ref, row in BASELINE["refs"].items() if row["kind"] == "case"}
FINDINGS = [(ref, index) for ref, row in CASES.items() for index in range(len(row["findings"]))]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


@pytest.fixture(scope="module")
def originals():
    with ZipFile(FIXTURES / "casebook-sources-v0.3.4.zip") as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    assert {name: {"bytes": len(raw), "sha256": digest(raw)} for name, raw in files.items()} == (
        BASELINE["files"]
    )
    return files


def decision_source(ref, originals):
    row = CASES[ref]
    raw = originals[row["case_aliases"]["case.json"]]
    record = json.loads(raw)
    assert row["case_file_sha256"] == digest(raw)
    return DecisionSource(ref, row["revision"], "case", "case.json", record["content"], record)


@pytest.mark.parametrize(("ref", "index"), FINDINGS)
def test_one_released_finding_reproduces_its_native_decision_card(originals, ref, index):
    row = CASES[ref]
    expected = row["findings"][index]
    source = decision_source(ref, originals)
    raw = originals[row["case_aliases"]["case.json"]]
    excerpt = raw[expected["start_byte"]:expected["end_byte"]]
    assert digest(excerpt) == expected["span_sha256"]
    finding = json.loads(excerpt)
    assert source.record["findings"][index] == finding
    assert digest(canonical(finding)) == expected["finding_sha256"]

    selector = expected["selector"]
    budget = expected["card_bytes"]
    exact = source.project(finding=selector, max_bytes=budget)
    card = exact["card"]
    assert card["atom"]["pointer"] == expected["pointer"]
    assert card["declared"]["finding"] == finding
    assert exact["status"] == card["status"] == expected["status"]
    assert card["missing_fields"] == expected["missing_fields"]
    assert len(canonical(card)) == exact["card_bytes"] == budget
    assert digest(canonical(card)) == expected["card_sha256"]

    short = source.project(finding=selector, max_bytes=budget - 1)
    assert short["status"] == "over_budget" and "card" not in short


@pytest.mark.parametrize("ref", sorted(CASES))
def test_casebooks_require_a_finding_from_the_selected_case(originals, ref):
    source = decision_source(ref, originals)
    with pytest.raises(ValueError, match="Select one --finding"):
        source.project()
    with pytest.raises(UnknownFinding):
        source.project(finding=f"case.json#/findings/{len(CASES[ref]['findings'])}")


@pytest.mark.parametrize("ref", sorted(CASES))
def test_case_atoms_keep_both_complete_sources_and_the_original_credit(originals, ref):
    row = CASES[ref]
    record = decision_source(ref, originals).record
    for suffix, resource in (("original", "case.json"), ("guide", record["content"])):
        identity = record["id"] + "." + suffix
        descriptor = historical_descriptor(ATOMS / (identity + ".json"))
        meta = descriptor["metadata"]
        assert (descriptor["authority"], meta["id"]) == ("checkout", identity)
        for field in ("origin", "state", "applicability", "limitations", "attribution"):
            assert meta[field] == record[field]
        assert meta["sources"][1:] == record["sources"]
        old_path = row["case_aliases"][resource]
        raw = originals[old_path]
        assert descriptor["content"][resource] == {"source_span": True}
        assert meta["entrypoint"] == resource
        pin = meta["sources"][0]
        assert (pin["commit"], pin["sha256"]) == (RELEASE_COMMIT, digest(raw))
        assert pin["path"] == "src/inferrsi/knowledge/data/skill_library/" + old_path
        assert meta["atom"]["layer"] == "L3"
        assert meta["atom"]["source_span"] == {
            "source_index": 0, "path": pin["path"],
            "byte_range": [0, len(raw)], "sha256": digest(raw),
        }


@pytest.mark.parametrize(("ref", "index"), FINDINGS)
def test_one_finding_and_its_shared_fields_reproduce_the_released_card(originals, ref, index):
    row = CASES[ref]
    expected = row["findings"][index]
    identity = ref.partition(":")[2]
    descriptor = historical_descriptor(ATOMS / (identity + ".original.json"))
    raw = originals[row["case_aliases"]["case.json"]]
    shared = {}
    for name in ("origin-state", "sources", "applicability", "limits-attribution"):
        part = descriptor["parts"][name]
        start, end = part["byte_range"]
        data = raw[start:end]
        fields = json.loads(b"{" + data + b"}")
        assert part["layer"] == "L1" and digest(data) == part["sha256"]
        assert part["pointers"] == ["/" + field for field in fields]
        shared.update(fields)
    part = descriptor["parts"][f"finding-{index}"]
    assert (part["layer"], part["pointers"]) == ("L1", [f"/findings/{index}"])
    start, end = part["byte_range"]
    assert (start, end) == (expected["start_byte"], expected["end_byte"])
    data = raw[start:end]
    assert digest(data) == part["sha256"] == expected["span_sha256"]
    shared["findings"] = [{} for _ in range(index)] + [json.loads(data)]
    markdown = Path(row["entry_source"]).name
    source = DecisionSource(ref, row["revision"], "case", "case.json", markdown, shared)
    result = source.project(finding=expected["selector"])
    assert result["status"] == expected["status"]
    assert digest(canonical(result["card"])) == expected["card_sha256"]


def case_sources(root, originals):
    author = make_author_root(root)
    release = root / "pinned"
    shutil.copytree(RELEASE_ROOT, release)
    for name, raw in originals.items():
        path = release / "src/inferrsi/knowledge/data/skill_library" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    for ref in CASES:
        name = ref.partition(":")[2]
        for suffix in ("original", "guide"):
            filename = f"{name}.{suffix}.json"
            stage_historical_atom(ATOMS / filename, author, release)
        composition = ATOMS.parent / "compositions" / (name + ".json")
        declaration = stage_historical_composition(composition, author)
        revise_composition_nodes(author, release, declaration, composition)
    return author, release


@pytest.fixture(scope="module")
def installed_cases(tmp_path_factory, originals):
    return install_cases(tmp_path_factory.mktemp("cases"), originals)


def install_cases(root, originals, *, extra_roots=()):
    author, release = case_sources(root, originals)
    if extra_roots:
        path = author / "compositions/case.qwen-ascend-rejected-directions.json"
        spec = json.loads(path.read_bytes())
        route = spec["metadata"]["composition"]["routes"]["finding-2"]
        route["required"][:0] = extra_roots
        write_json(path, spec)
    target = root / "installed"
    generation = build_generation(author, target, permits=allow,
                                  source_roots={RELEASE_COMMIT: release})
    return InstalledGeneration(target, expected=generation)


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_literal_case_hit_preserves_navigation(installed_cases):
    ref = "checkout:case.qwen-ascend-rejected-directions"
    source = AtomicKnowledgeCLI(installed_cases).find_source(
        "TASK_QUEUE_ENABLE", kinds=("case",), backend=None, repo=None, tier=None,
        scenario=None, revisions=None, limit=20, explain=False,
        ranking_policy=DEFAULT_RANKING_POLICY,
    )
    result = source.ripgrep(lambda: 5)
    hit = next(row for row in result["items"] if row["material_ref"] == ref)
    assert hit["material_read_args"] == [
        "read", ref, "--revision", installed_cases.compositions[ref]["revision"],
    ]


def test_session_case_read_includes_the_ranked_risk_and_its_limits(installed_cases):
    ref = "checkout:case.qwen-ascend-rejected-directions"
    cli = AtomicKnowledgeCLI(installed_cases)
    source = cli.find_source(
        "fusion attention precise", kinds=("case",), backend=None, repo=None, tier=None,
        scenario=None, revisions=None, limit=5, explain=False,
        ranking_policy=DEFAULT_RANKING_POLICY,
    )
    tokens, expanded, ranked = source.rank()
    result = source.project(tokens, expanded, len(ranked), ranked[:5])
    hit = next(row for row in result["items"] if row["material_ref"] == ref)
    finding = hit["findings"][0]
    assert finding["scope"] == "regime_bound" and finding["outcome"] == "no_gain"
    assert hit["limitations_withheld"]
    revision = installed_cases.compositions[ref]["revision"]
    selector = CASES[ref]["findings"][2]["selector"]
    assert hit["material_read_args"] == [
        "read", ref, "--revision", revision, "--layer", "L1", "--finding", selector,
    ]
    reader = cli.retaining_reader()
    request = dict(revision=revision, layer="L1", finding=selector, context={},
                   operations=("retain",))
    read = reader.read_selection(ref, max_bytes=100_000, **request)
    assert read.receipt["status"] == "delivered"
    body = b"".join(read.bodies).decode()
    assert "No cross-device or HTTP-serving qualification" in body
    assert finding["direction"] in body and finding["revisit_when"] in body
    assert_empty(reader.read_selection(ref, max_bytes=1, **request), "over_budget")


@pytest.mark.parametrize(("scope", "outcome"), [
    ("general", "rejected"), ("", "no_gain"), ("regime_bound", "adopted"),
])
def test_session_preserves_navigation_for_other_leads(installed_cases, scope, outcome):
    ref = "checkout:case.qwen-ascend-rejected-directions"
    cli = AtomicKnowledgeCLI(installed_cases)
    revision = installed_cases.compositions[ref]["revision"]
    document = cli.findings.document(ref, revision)
    lead = replace(document.findings[0], scope=scope, outcome=outcome)
    document.findings = (lead, *document.findings[1:])
    assert document.relevant_finding_indices(["recomputation"], require_overlap=True)[0] == 0
    assert cli.findings.session_read_args(document, revision, ["recomputation"]) == [
        "read", ref, "--revision", revision,
    ]


def test_unmatched_query_keeps_case_navigation(installed_cases):
    ref = "checkout:case.qwen-ascend-rejected-directions"
    cli = AtomicKnowledgeCLI(installed_cases)
    revision = installed_cases.compositions[ref]["revision"]
    document = cli.findings.document(ref, revision)
    assert cli.findings.session_read_args(document, revision, ["unmatched"]) == [
        "read", ref, "--revision", revision,
    ]


def test_public_finding_uses_sealed_card_and_original(installed_cases, originals):
    ref = "checkout:case.admission-drain-occupancy"
    revision = installed_cases.compositions[ref]["revision"]
    cli = AtomicKnowledgeCLI(installed_cases)
    document = next(doc for doc in cli.corpus(("case",)).documents if doc.qualified == ref)
    selector = CASES[ref]["findings"][0]["selector"]
    expected = replace(decision_source(ref, originals), revision=revision).project(finding=selector)
    view = cli.find_view(document, 1.0, ["admission", "drain", "occupancy"], True)
    card = next(
        item["decision_card"] for item in view["findings"]
        if item["decision_card"]["read_args"][-1] == selector
    )
    assert card["card_bytes"] == expected["card_bytes"]
    args = Namespace(
        id=ref, revision=revision, layer="L1", finding=selector, resource=None,
        max_bytes=expected["card_bytes"], compact=False, omit_resources=False, material=False,
        skill_root=None, store=None,
    )
    delivered = cli.read(args)
    assert delivered["card"] == expected["card"]
    assert delivered["status"] == expected["status"]
    assert delivered["receipt"]["status"] == "delivered"
    assert delivered["receipt"]["body_bytes"] == expected["card_bytes"]
    assert delivered["knowledge_generation"] == installed_cases.generation
    assert delivered["ref"] == ref
    assert delivered["revision"] == revision
    selection = delivered["receipt"]["selection"]
    assert (selection["ref"], selection["revision"], selection["layer"], selection["finding"]) == (
        ref, revision, "L1", selector
    )
    native = select(installed_cases, ref, "L1", 1_000_000, finding=selector)
    origin_fields = (
        "ref",
        "revision",
        "source",
        "source_path",
        "source_byte_range",
        "source_sha256",
        "source_range_verification",
    )
    expected_origins = [
        {key: item[key] for key in origin_fields} for item in native.receipt["delivered"]
    ]
    assert expected_origins
    assert delivered["receipt"]["projection_sources"] == expected_origins
    assert delivered["receipt"]["delivered"] == [
        {"ref": ref, "revision": revision, "bytes": expected["card_bytes"]}
    ]
    args.max_bytes -= 1
    denied = cli.read(args)
    assert denied["status"] == "over_budget"
    assert denied["receipt"]["status"] == "over_budget"
    assert denied["receipt"]["body_bytes"] == 0
    assert denied["knowledge_generation"] == installed_cases.generation
    assert denied["receipt"]["delivered"] == []
    assert denied["receipt"]["required_bytes"] == expected["card_bytes"]
    assert "card" not in denied
    args.revision = "sha256:" + "0" * 64
    stale = cli.read(args)
    assert stale["status"] == "unavailable_revision"
    assert stale["receipt"]["selection"]["revision"] == args.revision
    assert stale["receipt"]["delivered"] == []

    args.revision = revision
    args.layer = None
    args.finding = None
    args.resource = "case.json"
    args.omit_resources = True
    args.material = True
    original = originals[CASES[ref]["case_aliases"]["case.json"]]
    args.max_bytes = len(original)
    material = cli.read(args)
    assert material["dependencies"] == {}
    assert material["content"].encode() == original
    assert material["knowledge_generation"] == installed_cases.generation
    selection = material["receipt"]["selection"]
    assert (selection["ref"], selection["revision"], selection["layer"], selection["resource"]) == (
        ref, revision, "L3", "case.json"
    )
    assert material["receipt"]["delivered"][0]["source_path"] == (
        "src/inferrsi/knowledge/data/skill_library/" + CASES[ref]["case_aliases"]["case.json"]
    )
    assert material["receipt"]["delivered"][0]["source_sha256"] == digest(original)
    args.max_bytes -= 1
    denied = cli.read(args)
    assert denied["status"] == "over_budget"
    assert denied["receipt"]["required_bytes"] == len(original)
    assert denied["receipt"]["delivered"] == []
    assert "content" not in denied
    args.resource = "unavailable.json"
    refused = cli.read(args)
    assert refused["status"] != "complete"
    assert refused["receipt"]["delivered"] == []
    assert "content" not in refused


def select(installed, ref, layer, budget, **request):
    revision = request.pop("revision", installed.catalog[ref]["revision"])
    return read_selection(installed, ref, revision=revision, layer=layer, max_bytes=budget,
                          context={}, permits=request.pop("permits", allow), **request)


def assert_empty(delivery, reason):
    assert delivery.receipt["status"] == reason
    assert delivery.bodies == () and delivery.receipt["delivered"] == []
    assert delivery.receipt["body_bytes"] == 0


@pytest.mark.parametrize("ref", sorted(CASES))
def test_public_case_resources_and_layers(installed_cases, originals, ref):
    row = CASES[ref]
    released = {name: originals[path] for name, path in row["case_aliases"].items()}
    record = json.loads(released["case.json"])
    guide = record["content"]
    revision = installed_cases.catalog[ref]["revision"]
    _, bundle = installed_cases.read_resolved(ref, revision=revision)
    assert bundle.content == released and not bundle.dependencies
    required = [guide, "case.json", *record["required_resources"]]
    assert bundle.metadata["required_resources"] == required
    assert bundle.metadata["entrypoint"] == guide
    for key in ("origin", "state", "applicability", "limitations", "attribution"):
        assert bundle.metadata[key] == record[key]
    assert bundle.metadata["sources"][1:] == record["sources"]
    for layer in ("L0", "L2", "L3"):
        result = select(installed_cases, ref, layer, sum(map(len, released.values())))
        assert result.receipt["status"] == "delivered"
        for item, body in zip(result.receipt["delivered"], result.bodies, strict=True):
            start, end = item["source_byte_range"]
            name = item["source_path"].split("/skill_library/", 1)[1]
            assert body == originals[name][start:end]
            assert item["source_range_verification"] == "verified_at_build"
        if layer == "L0":
            assert json.loads(b"{" + result.bodies[0] + b"}")["id"] == record["id"]
        elif layer == "L2":
            assert result.bodies[-1] == released[guide]
        else:
            assert result.bodies == (released["case.json"], released[guide])
    for name, raw in released.items():
        selected = select(installed_cases, ref, "L3", len(raw), resource=name)
        assert selected.receipt["status"] == "delivered"
        assert selected.receipt["selection"]["resource"] == name
        assert selected.bodies == (raw,)
        (item,) = selected.receipt["delivered"]
        assert item["source_sha256"] == digest(raw)
        assert item["source_byte_range"] == [0, len(raw)]
        short = select(installed_cases, ref, "L3", len(raw) - 1, resource=name)
        assert_empty(short, "over_budget")
        assert short.receipt["required_bytes"] == len(raw)
        for unmatched in ("./" + name, row["case_aliases"][name]):
            assert_empty(select(installed_cases, ref, "L3", len(raw), resource=unmatched),
                         "resource_unavailable")
        denied = select(installed_cases, ref, "L3", len(raw), resource=name,
                        permits=lambda pin, op: pin.ref != item["ref"])
        assert_empty(denied, "permission_denied")
        stale = select(
            installed_cases, ref, "L3", len(raw), resource=name, revision=row["revision"],
        )
        assert_empty(stale, "unavailable_revision")
        mixed = select(installed_cases, ref, "L3", len(raw), resource=name,
                       finding=row["findings"][0]["selector"])
        assert_empty(mixed, "not_applicable")
    for selector in (None, "id:missing", f"case.json#/findings/{len(row['findings'])}"):
        result = select(installed_cases, ref, "L1", 100_000, finding=selector)
        assert_empty(result, "not_applicable")
    assert_empty(select(installed_cases, ref, "L1", 100_000, revision=row["revision"],
                        finding=row["findings"][0]["selector"]), "unavailable_revision")


def test_exact_resource_delivers_its_entire_required_closure(tmp_path, originals):
    author, release = case_sources(tmp_path, originals)
    ref = sorted(CASES)[0]
    path = author / "compositions" / (ref.partition(":")[2] + ".json")
    spec = json.loads(path.read_bytes())
    spec["metadata"]["composition"]["nodes"]["guide"]["requires"] = ["original"]
    write_json(path, spec)
    target = tmp_path / "installed"
    generation = build_generation(
        author, target, permits=allow, source_roots={RELEASE_COMMIT: release},
    )
    installed = InstalledGeneration(target, expected=generation)
    released = {name: originals[path] for name, path in CASES[ref]["case_aliases"].items()}
    guide = json.loads(released["case.json"])["content"]
    budget = len(released["case.json"]) + len(released[guide])

    delivery = select(installed, ref, "L3", budget, resource=guide)
    assert delivery.receipt["status"] == "delivered"
    assert delivery.bodies == (released["case.json"], released[guide])
    assert_empty(select(installed, ref, "L3", budget - 1, resource=guide), "over_budget")
    assert_empty(
        select(
            installed, ref, "L3", budget, resource=guide,
            permits=lambda pin, operation: pin.ref != ref + ".original",
        ),
        "permission_denied",
    )


@pytest.mark.parametrize(("ref", "index"), FINDINGS)
def test_public_selection_delivers_one_released_card(installed_cases, originals, ref, index):
    row = CASES[ref]
    expected = row["findings"][index]
    raw = originals[row["case_aliases"]["case.json"]]
    selector = expected["selector"]
    result = select(installed_cases, ref, "L1", len(raw), finding=selector)
    assert result.receipt["status"] == "delivered"
    assert result.receipt["selection"]["canonical_finding"] == selector
    pointer = select(installed_cases, ref, "L1", len(raw), finding=f"case.json#/findings/{index}")
    assert pointer.receipt["selection"]["canonical_finding"] == selector
    assert pointer.bodies == result.bodies
    assert len(result.bodies) == 5
    fields = {}
    for item, body in zip(result.receipt["delivered"], result.bodies, strict=True):
        lo, hi = item["source_byte_range"]
        assert item["source_range_verification"] == "verified_at_build"
        assert item["source"]["commit"] == RELEASE_COMMIT and item["layer"] == "L1"
        assert raw[lo:hi] == body and digest(body) == item["source_sha256"]
        if [lo, hi] == [expected["start_byte"], expected["end_byte"]]:
            assert digest(body) == expected["span_sha256"] and "findings" not in fields
            fields["findings"] = [{} for _ in range(index)] + [json.loads(body)]
        else:
            shared = json.loads(b"{" + body + b"}")
            assert not fields.keys() & shared.keys() and "findings" not in shared
            fields.update(shared)
    card = DecisionSource(ref, row["revision"], "case", "case.json",
                          Path(row["entry_source"]).name, fields).project(finding=selector)["card"]
    assert card["status"] == expected["status"]
    assert (len(canonical(card)), digest(canonical(card))) == (expected["card_bytes"],
                                                               expected["card_sha256"])
    size = result.receipt["body_bytes"]
    assert size == sum(map(len, result.bodies))
    assert select(installed_cases, ref, "L1", size, finding=selector) == result
    short = select(installed_cases, ref, "L1", size - 1, finding=selector)
    assert_empty(short, "over_budget")
    assert short.receipt["required_bytes"] == size
    for denied in (ref, ref + ".original.limits-attribution", ref + f".original.finding-{index}"):
        refusal = select(installed_cases, ref, "L1", size, finding=selector,
                         permits=lambda pin, op: pin.ref != denied)
        assert_empty(refusal, "permission_denied")


@pytest.mark.parametrize(("change", "error"), [
    ("missing alias", "cover the original"), ("another guide", "original relative source"),
    ("excerpt", "complete L3 original"), ("stale", "Missing pinned"), ("identity", "identity"),
    ("swapped selector", "selected original finding"),
    ("optional sibling", "selected original finding"),
    ("missing limits", "required original decision field"),
    ("optional limits", "required original decision field"),
    ("missing sources", "required original decision field"),
    ("missing finding route", "every original finding"),
    ("authored aliases", "derived from verified"),
    ("optional resource", "required L3 route roots"),
])
def test_build_refuses_broken_case_bindings(tmp_path, originals, change, error):
    author, release = case_sources(tmp_path, originals)
    first, second = sorted(CASES)[:2]
    directory = author / "compositions"
    path = directory / (first.partition(":")[2] + ".json")
    spec = json.loads(path.read_bytes())
    declaration = spec["metadata"]["composition"]
    nodes, routes = declaration["nodes"], declaration["routes"]
    other = json.loads((directory / (second.partition(":")[2] + ".json")).read_bytes())
    if change == "missing alias":
        del spec["case_resources"][Path(CASES[first]["case_aliases"]["case.json"]).name]
    elif change == "another guide":
        nodes["guide"] = other["metadata"]["composition"]["nodes"]["guide"]
    elif change == "excerpt":
        spec["case_resources"]["case.json"] = "identity"
    elif change == "stale":
        nodes["original"]["revision"] = "sha256:" + "0" * 64
    elif change == "identity":
        spec["metadata"]["id"] = second.partition(":")[2]
    elif change == "swapped selector":
        routes["finding-0"]["finding"] = routes["finding-1"]["finding"]
    elif change == "optional sibling":
        routes["finding-0"]["optional"] = ["finding-1"]
    elif change == "missing finding route":
        del routes["finding-0"]
    elif change == "authored aliases":
        declaration["resource_aliases"] = {"forged.json": "original"}
    elif change == "optional resource":
        l3_route = next(route for route in routes.values() if route["layer"] == "L3")
        l3_route["required"].remove("guide")
        l3_route["optional"] = ["guide"]
    else:
        shared = "sources" if change == "missing sources" else "limits-attribution"
        nodes["finding-0"]["requires"].remove(shared)
        if change == "optional limits":
            routes["finding-0"]["optional"] = [shared]
    write_json(path, spec)
    target = tmp_path / "published"
    with pytest.raises(ValueError, match=error):
        build_generation(author, target, permits=allow, source_roots={RELEASE_COMMIT: release})
    assert not target.exists()
