"""Exercise the sealed format with real Reader authorization and no checkout fallback."""

import json
from copy import deepcopy

import pytest

from inferrsi.knowledge.atomic import generation as atomic_generation
from inferrsi.knowledge.atomic.atom_parts import RECORD_LIBRARY, atom_part
from inferrsi.knowledge.atomic.build import build_generation
from inferrsi.knowledge.atomic.composition import AtomPin, AtomUse
from inferrsi.knowledge.atomic.generation import SEAL, InstalledGeneration, digest
from inferrsi.knowledge.atomic.json import member_spans, stable_json
from inferrsi.knowledge.atomic.knowledge_operations import Bundle
from inferrsi.knowledge.atomic.reader import AtomicReader
from tests.fixtures.atomic_composition import composition, node
from tests.knowledge.test_atomic_generation import (
    RELEASE_ROOT,
    local_atom,
    make_author_root,
    write_json,
)
from tests.knowledge.test_atomic_reader import RELEASE, allow
from tests.knowledge.test_record_contract import record


@pytest.fixture
def installed(tmp_path):
    root = make_author_root(tmp_path)
    row = record()
    row["title"] = "检查分片"
    raw = json.dumps(row, indent=2, ensure_ascii=False).encode()
    path = RECORD_LIBRARY + "records/" + row["id"] + ".json"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_bytes(raw)
    fields = local_atom(row["id"] + ".original", "L3", raw).metadata
    fields["atom"]["source_span"]["path"] = path
    source = Bundle(fields, {"body": raw}, {})
    original = AtomPin("package:" + fields["id"], source.revision)
    members = member_spans(raw)
    parts, nodes = {}, {"original": node(original)}
    for name, layer, ptr in [("title", "L0", "/title"), ("claim-kv", "L1", "/claims/0")]:
        section = members[ptr]
        body = raw[section.start:section.end]
        part = parts[name] = {
            "layer": layer, "pointers": [ptr],
            "byte_range": [section.start, section.end], "sha256": digest(body),
        }
        child = atom_part(source, raw, name, part, members)
        pin = AtomPin(original.ref + "." + name, child.revision)
        nodes[name] = node(pin)
    write_json(root / "atoms/source.json", {
        "metadata": fields, "content": {"body": {"source_span": True}}, "parts": parts,
    })
    routes = {name: {"layer": layer, "required": [name]}
              for name, layer in [("title", "L0"), ("claim-kv", "L1"), ("original", "L3")]}
    header = composition(nodes, routes).metadata
    header.update(id=row["id"], entrypoint="record.json", kind="knowledge",
                  sources=fields["sources"], required_resources=["record.json"])
    write_json(root / "compositions/record.json", {
        "metadata": header, "content": {"record.json": {"record_node": "original"}},
    })
    target = tmp_path / "installation"
    generation = build_generation(root, target, permits=allow,
                                  source_roots={RELEASE: RELEASE_ROOT, digest(raw): tmp_path})
    (tmp_path / path).unlink()
    claim = nodes["claim-kv"]
    return target, generation, original, AtomPin(claim["ref"], claim["revision"]), raw


@pytest.mark.parametrize("selection", ["host", "wheel", "explicit"])
@pytest.mark.parametrize("defect", ["missing", "stale"])
def test_reviewed_install_requires_its_own_release_pin(
    installed, monkeypatch, capsys, selection, defect,
):
    from inferrsi.apps import cli

    target, generation, original, *_ = installed
    package = target.parent
    root = target.rename(package / "_atomic")
    module = package / "knowledge/atomic/generation.py"
    monkeypatch.setattr(atomic_generation, "__file__", str(module))
    marker = package / atomic_generation.RELEASE_INTAKE_PIN
    stale = "sha256:" + "0" * 64
    seal = None
    selector = atomic_generation.GENERATION_SELECTOR
    if selection == "host":
        seal = digest((root / SEAL).read_bytes())
        monkeypatch.setenv(selector, stale)
    elif selection == "explicit":
        monkeypatch.setenv(selector, generation)
    else:
        monkeypatch.delenv(selector, raising=False)

    args = ["collect", "--id", original.ref.removesuffix(".original"), "--json"]
    marker.write_bytes((generation + "\n").encode("ascii"))
    assert cli.main(args, bundled_seal=seal) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["knowledge_generation"] == generation
    assert result["items"][0]["requires_decision"] is True
    if defect == "stale":
        marker.write_bytes((stale + "\n").encode("ascii"))
    else:
        marker.unlink()
    with pytest.raises(SystemExit) as rejected:
        cli.main(args, bundled_seal=seal)
    assert rejected.value.code == 2
    failure = capsys.readouterr()
    assert not failure.out and "generation" in failure.err


def test_one_original_and_independent_part_authorization(installed):
    target, generation, original, child, raw = installed
    seal = json.loads((target / SEAL).read_bytes())
    assert seal["format"] == 3
    assert "manifest" not in seal["entries"][child.ref]
    assert not any(path.endswith(("/record.json", "/excerpt")) and
                   ("source." in path or "/c/" in path) for path in seal["files"])
    held = InstalledGeneration(target, expected=generation)
    ref = original.ref.removesuffix(".original")
    _, bundle = held.read_resolved(ref, revision=held.catalog[ref]["revision"])
    assert bundle.content["record.json"] == stable_json(json.loads(raw))
    denied = set()
    reader = AtomicReader(held, permits=lambda pin, action: (pin, action) not in denied)
    span = member_spans(raw)["/claims/0"]
    body = raw[span.start:span.end]

    def read(budget=len(body)):
        return reader.read_group([AtomUse(child, ("decide",))], max_bytes=budget,
                                 context={}, operations=["retain", "redistribute"])

    result = read()
    assert result.bodies == (body,)
    assert result.receipt["body_bytes"] == len(body)
    item, = result.receipt["delivered"]
    assert item["ref"] == child.ref and item["source_range_verification"] == "verified_at_build"
    assert read(len(body) - 1).receipt["status"] == "over_budget"
    for pin in (child, original):
        for operation in ("read", "retain", "redistribute"):
            denied.add((pin, operation))
            failed = read()
            assert failed.receipt["status"] == "permission_denied" and not failed.bodies
            denied.clear()
    held.catalog[child.ref]["record_part"]["revision"] = child.revision
    assert held.part_parent(child) == original


def test_resealed_invalid_parent_locator_or_downgrade_is_refused(installed):
    target, _, original, child, _ = installed
    seal = json.loads((target / SEAL).read_bytes())
    seal.pop("generation")
    for change in (
        lambda s, e, r, p: s.update(format=2),
        lambda s, e, r, p: s["entries"].pop(child.ref),
        lambda s, e, r, p: s["entries"][original.ref].update(kind="case"),
        lambda s, e, r, p: s["entries"][original.ref.removesuffix(".original")].update(kind="case"),
        lambda s, e, r, p: s["entries"][original.ref].update(source_range_verified=False),
        lambda s, e, r, p: r.update(revision=child.revision),
        lambda s, e, r, p: r.update(ref=child.ref, revision=child.revision),
        lambda s, e, r, p: p.update(pointers=["/title"]),
        lambda s, e, r, p: p.update(sha256="0" * 64),
        lambda s, e, r, p: p.update(layer="L0"),
        lambda s, e, r, p: p.update(byte_range=[0, 3]),
        lambda s, e, r, p: e.update(manifest="other.json"),
        lambda s, e, r, p: e.update(source_range_verified=False),
        lambda s, e, r, p: e.update(title="Substitute"),
    ):
        changed = deepcopy(seal)
        entry = changed["entries"][child.ref]
        recipe = entry["record_part"]
        change(changed, entry, recipe, recipe["part"])
        changed["generation"] = "sha256:" + digest(stable_json(changed))
        write_json(target / SEAL, changed)
        with pytest.raises(ValueError):
            InstalledGeneration(target, expected=changed["generation"])
