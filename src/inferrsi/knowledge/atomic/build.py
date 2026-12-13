"""Build the candidate Knowledge and host skill trees from the same authored inputs."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from .composition import AtomPin, applies, select_routes
from .decision_cards import DecisionSource
from .generation import (
    FORMAT,
    LEGACY_PACKAGE_PATH,
    PUBLIC_TASKS,
    SEAL,
    InstalledGeneration,
    digest,
    filesystem_root,
    owned_path,
)
from .json import matches_span, member_spans
from .knowledge_operations import IDENTITY, Bundle, _json, case_required_resources, safe_path
from .reader import atom_material, atom_source_span, permits_operations
from .record_contract import index_records
from .skill_catalog import _frontmatter_parts, _skill_name, _unique_fields
from .skill_directory import directory_dependencies, export_directory_skill, skill_spans
from .source_catalog import BACKENDS, decode_record, packaged_skill_id

_PUBLISH = {"read", "retain", "redistribute"}
_RECORD_LIBRARY = "src/inferrsi/knowledge/data/skill_library/"


def _complete_original(body: bytes, origin: dict) -> bool:
    return (origin["layer"] == "L3" and origin["source_byte_range"] == [0, len(body)]
            and origin["sha256"] == origin["source"].get("sha256"))


def _register_skills(raw: bytes, entries: dict, compositions: dict, hosts: dict,
                     files: dict) -> None:
    registry = json.loads(raw, object_pairs_hook=_unique_fields)
    if (not isinstance(registry, dict) or type(registry.get("schema_version")) is not int
            or registry["schema_version"] != 1 or not isinstance(registry.get("skills"), dict)):
        raise ValueError("Invalid registered Skill index")
    owners = {pin.ref: bundle.metadata["composition"] for pin, bundle in compositions.items()}
    for name, registration in registry["skills"].items():
        _skill_name(name)
        if (not isinstance(registration, dict) or not isinstance(registration.get("path"), str)
                or not isinstance(registration.get("backend"), str)):
            raise ValueError(f"Invalid Skill registration: {name}")
        directory = safe_path(registration["path"])
        backend = registration["backend"]
        if PurePosixPath(directory).name != name or backend not in (*BACKENDS, "common"):
            raise ValueError(f"Invalid Skill registration: {name}")
        guide = f"{directory}/SKILL.md"
        for ref in (f"checkout:{name}", f"package:{packaged_skill_id(name, backend)}"):
            if guide in owners.get(ref, {}).get("resource_aliases", {}):
                break
        else:
            # Task procedures can be assembled host exports without a whole-guide alias.
            ref = hosts.get(name)
            if ref is None:
                continue
        registered = {"name": name, "path": directory, "backend": backend}
        if ref == hosts.get(name):
            header, embedded = _frontmatter_parts(BytesIO(files[f"skills/{name}/SKILL.md"]))
            if (embedded or header).get("discovery_role") == "task-entry":
                registered["discovery_role"] = "task-entry"
        entries[ref]["skill_registration"] = registered


def _record_content(metadata: dict, node: str, material: dict) -> bytes:
    nodes = metadata["composition"]["nodes"]
    if not isinstance(node, str) or node not in nodes:
        raise ValueError("Record entrypoint must name a declared source node")
    pin = nodes[node]
    target = AtomPin(pin["ref"], pin["revision"])
    if target not in material:
        raise ValueError(f"Missing pinned Record source: {target.ref}")
    body, origin = material[target]
    if not _complete_original(body, origin):
        raise ValueError("Record entrypoint requires the complete L3 original")
    record = json.loads(body)
    if (not isinstance(record, dict) or record.get("id") != metadata["id"]
            or record.get("skill_documents")):
        raise ValueError("Record source must match its identity and be self-contained")
    return _json(record)


def _verify_case_finding_routes(metadata, raw, record, material):
    case = DecisionSource(metadata["id"], "", "case", "case.json", record["content"], record)
    declaration = metadata["composition"]
    members = member_spans(raw)
    source = metadata["sources"][0]
    nodes = declaration["nodes"]

    def required_spans(roots):
        pending, visited, spans = list(roots), set(), set()
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            if name not in nodes:
                raise ValueError(f"Undeclared Case decision node: {name}")
            node = nodes[name]
            pin = AtomPin(node["ref"], node["revision"])
            if pin not in material:
                raise ValueError(f"Missing pinned Case decision node: {pin.ref}")
            _, origin = material[pin]
            if origin["source"] != source:
                raise ValueError("A source-backed Case decision must use its original Case")
            if origin["layer"] != "L1":
                raise ValueError("A Case decision must use original L1 fields")
            spans.add(tuple(origin["source_byte_range"]))
            pending.extend(node.get("requires", []))
        return spans

    findings = members["/findings"]
    for route in declaration["routes"].values():
        if route["layer"] != "L1":
            continue
        selector = route.get("finding")
        if not isinstance(selector, str):
            raise ValueError("A Case L1 decision route needs one original finding")
        index, _ = case.finding(selector)
        member = members[f"/findings/{index}"]
        selected = {(member.start, member.end)}
        required = required_spans(route["required"])
        optional = required_spans(route.get("optional", []))
        overlapping = {span for span in required | optional
                       if span[0] < findings.end and findings.start < span[1]}
        if not selected <= required or overlapping != selected:
            raise ValueError("Case decision route must bind only its selected original finding")
        declared = case.project(finding=selector)["card"]["declared"]
        for field in declared.keys() - {"finding"}:
            member = members["/" + field]
            if not any(lo <= member.start and member.end <= hi for lo, hi in required):
                raise ValueError(f"Case route omits a required original decision field: {field}")
    for index in range(len(record["findings"])):
        selected = select_routes(declaration, layer="L1", context={}, case=case,
                                 finding=case.finding_locator(index))
        if selected.refusal:
            raise ValueError("Case must provide a decision route for every original finding")


def _pinned_resources(metadata: dict, bindings: dict, material: dict) -> tuple[dict, dict]:
    content, origins = {}, {}
    nodes = metadata["composition"]["nodes"]
    for name, key in bindings.items():
        safe_path(name)
        if not isinstance(key, str) or key not in nodes:
            raise ValueError(f"Undeclared resource node for {name}")
        node = nodes[key]
        pin = AtomPin(node["ref"], node["revision"])
        if pin not in material:
            raise ValueError(f"Missing pinned resource for {name}")
        body, origin = material[pin]
        if not _complete_original(body, origin):
            raise ValueError(f"Resource requires a complete L3 original: {name}")
        content[name], origins[name] = body, origin["source"]
    return content, origins


def _package_resource_aliases(
    metadata: dict, bindings: dict, material: dict, *, source_prefix: str,
) -> dict:
    if not isinstance(bindings, dict) or not bindings:
        raise ValueError("Package resources need named original resources")
    _, origins = _pinned_resources(metadata, bindings, material)
    source = metadata["sources"][0]
    commit = source.get("commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Package resources need an immutable release source")
    for name, origin in origins.items():
        if (origin.get("path") != f"{source_prefix}{name}"
                or origin.get("repo") != source.get("repo")
                or origin.get("commit") != commit):
            raise ValueError(f"Package resource differs from its released source: {name}")
    return bindings


def _legacy_package_resources(metadata: dict, declaration: dict, material: dict) -> dict:
    if not isinstance(declaration, dict) or set(declaration) != {"revision", "aliases"}:
        raise ValueError("Legacy package resources need a frozen revision and exact aliases")
    AtomPin(f"package:{metadata['id']}", declaration["revision"])
    bindings = declaration["aliases"]
    if not isinstance(bindings, dict) or not all(
        name.startswith("data/skill_library/") for name in bindings
    ):
        raise ValueError("Legacy package resources must name released skill-library paths")
    _package_resource_aliases(metadata, bindings, material, source_prefix="src/inferrsi/knowledge/")
    metadata["composition"]["legacy_package_revision"] = declaration["revision"]
    return bindings


def _attached_record_content(metadata: dict, bindings: dict, material: dict) -> dict[str, bytes]:
    """Resolve a Record and its named Skill documents from their complete originals."""
    if not isinstance(bindings, dict) or "record.json" not in bindings:
        raise ValueError("Attached Record resources must bind the original record.json")
    content, origins = _pinned_resources(metadata, bindings, material)
    source = origins["record.json"]
    record = json.loads(content["record.json"])
    if (not isinstance(record, dict) or record.get("id") != metadata["id"]
            or source != metadata["sources"][0]
            or source.get("path") != f"{_RECORD_LIBRARY}records/{metadata['id']}.json"):
        raise ValueError("Attached Record identity or pinned source differs from the original")
    documents = record.get("skill_documents")
    if (not isinstance(documents, dict) or not documents or not all(
            isinstance(alias, str) and alias.startswith("data/skill_library/")
            for alias in documents.values())):
        raise ValueError("Attached Record requires declared original skill documents")
    required = sorted({"record.json", *documents.values()})
    if (required != sorted(bindings) or len(set(bindings.values())) != len(bindings)
            or metadata.get("entrypoint") != "record.json"
            or metadata.get("required_resources", required) != required):
        raise ValueError("Attached Record bindings must cover its declared original resources")
    for name, origin in origins.items():
        if name == "record.json":
            continue
        if (origin.get("repo") != source.get("repo") or origin.get("commit") != source.get("commit")
                or origin.get("path") != f"src/inferrsi/knowledge/{name}"):
            raise ValueError(f"Record attachment differs from its original source: {name}")
    declaration = metadata["composition"]
    source_route = select_routes(declaration, layer="L3", context={}, case=None, finding=None)
    required_nodes = [bindings[name] for name in required]
    if (source_route.refusal or source_route.optional
            or any(len(use.path) != 2 for use in source_route.required)
            or [use.path[1] for use in source_route.required] != required_nodes):
        raise ValueError("Attached Record L3 selection must deliver required resources in order")
    for layer in ("L0", "L1", "L2"):
        selection = select_routes(declaration, layer=layer, context={}, case=None, finding=None)
        uses = (*selection.required, *(use for group in selection.optional for use in group))
        if selection.refusal or any(
            use.pin not in material or material[use.pin][1]["source"] != source for use in uses
        ):
            raise ValueError(f"Attached Record {layer} must use fields from the original Record")
    metadata.update(skill_documents=documents, required_resources=required)
    content["record.json"] = _json(record)
    return content


def _case_content(metadata: dict, bindings: dict, material: dict) -> dict[str, bytes]:
    """Resolve the original Case and its declared relative resources from pinned L3 nodes."""
    if not isinstance(bindings, dict) or "case.json" not in bindings:
        raise ValueError("Case resources must bind the original case.json")
    content, origins = _pinned_resources(metadata, bindings, material)
    source = origins["case.json"]
    record = json.loads(content["case.json"])
    if (not isinstance(record, dict) or record.get("kind") != "case"
            or record.get("id") != metadata["id"] or source != metadata["sources"][0]):
        raise ValueError("Case identity or pinned source differs from the original")
    required = case_required_resources(record)
    if (len(set(required)) != len(required) or set(bindings) != set(required)
            or metadata.get("entrypoint", record["content"]) != record["content"]
            or metadata.get("required_resources", required) != required):
        raise ValueError("Case resource bindings must cover the original relative resources")
    parent = PurePosixPath(source["path"]).parent
    for name, origin in origins.items():
        if name == "case.json":
            continue
        if (origin.get("repo") != source.get("repo") or origin.get("commit") != source.get("commit")
                or origin.get("path") != (parent / name).as_posix()):
            raise ValueError(f"Case resource differs from its original relative source: {name}")
    metadata.update(entrypoint=record["content"], required_resources=required)
    _verify_case_finding_routes(metadata, content["case.json"], record, material)
    return content


def _authored(directory, path, field, descriptor, material, roots) -> tuple[AtomPin, Bundle]:
    metadata = descriptor["metadata"]
    if field not in metadata or ("atom" in metadata and "composition" in metadata):
        raise ValueError(f"{path.name} must declare one {field}")
    if field == "composition" and "resource_aliases" in metadata[field]:
        raise ValueError("Resource aliases must be derived from verified original bindings")
    if field == "composition" and "legacy_package_revision" in metadata[field]:
        raise ValueError("Legacy package revisions must come from original resource bindings")
    content = {}
    resource_aliases = {}
    dependencies = descriptor.get("dependencies", {})
    directory_required = metadata[field].get("skill") == {"directory_entry": True}
    if (field == "composition" and metadata["kind"] == "skill"
            and descriptor.get("authority") == "checkout"):
        original = next(iter(metadata.get("sources", [])), {}).get("path", "")
        guide = PurePosixPath(metadata.get("entrypoint", "")).name == "SKILL.md"
        directory_required |= guide or original.endswith(f"/{metadata['id']}/SKILL.md")
    if directory_required and "directory_resources" not in descriptor:
        raise ValueError("Directory Skill requires checked original directory resources")
    if "case_resources" in descriptor:
        if field != "composition" or metadata["kind"] != "case" or "content" in descriptor:
            raise ValueError("Only a Case composition may bind its content through case_resources")
        bindings = descriptor["case_resources"]
        content = _case_content(metadata, bindings, material)
        resource_aliases.update(bindings)
    if "record_resources" in descriptor:
        if (field != "composition" or metadata["kind"] != "knowledge" or "content" in descriptor
                or dependencies or descriptor.get("authority", "package") != "package"):
            raise ValueError("Only a package Record may bind content through record_resources")
        bindings = descriptor["record_resources"]
        content = _attached_record_content(metadata, bindings, material)
        resource_aliases.update(bindings)
    if "directory_resources" in descriptor:
        if (field != "composition" or metadata["kind"] != "skill"
                or descriptor.get("authority") != "checkout" or "content" in descriptor
                or dependencies):
            raise ValueError("Checkout Skill directories must use source-declared dependencies")
        bindings = descriptor["directory_resources"]
        if not isinstance(bindings, dict):
            raise ValueError("Skill directory resources must bind original relative names")
        content, origins = _pinned_resources(metadata, bindings, material)
        dependencies = directory_dependencies(metadata, bindings, content, origins, material, roots)
        resource_aliases.update(bindings)
    if "host_original_resources" in descriptor:
        bindings = descriptor["host_original_resources"]
        skill = metadata[field].get("skill", {})
        if (field != "composition" or metadata["kind"] != "skill"
                or descriptor.get("authority", "package") != "package"
                or not isinstance(skill, dict) or not isinstance(skill.get("resources"), dict)
                or not isinstance(bindings, dict) or not bindings
                or resource_aliases.keys() & bindings.keys()
                or any(skill["resources"].get(name) != node for name, node in bindings.items())):
            raise ValueError("Host Skill original bindings must match exported resources")
        _, origins = _pinned_resources(metadata, bindings, material)
        if any(origin not in metadata["sources"] for origin in origins.values()):
            raise ValueError("Host Skill original bindings must declare their sources")
        resource_aliases.update(bindings)
    for name, value in descriptor.get("content", {}).items():
        safe_path(name)
        if isinstance(value, dict) and value.keys() == {"path"}:
            content[name] = owned_path(directory, value["path"]).read_bytes()
        elif (field == "atom" and isinstance(value, dict)
              and value.keys() == {"source_span"} and value["source_span"] is True):
            content[name] = _source_span_content(metadata, name, roots)
        elif (field == "composition" and metadata["kind"] == "knowledge"
              and name == metadata.get("entrypoint") == "record.json"
              and isinstance(value, dict) and value.keys() == {"record_node"}):
            content[name] = _record_content(metadata, value["record_node"], material)
            resource_aliases[name] = value["record_node"]
        elif (isinstance(value, dict) and value.keys() == {"text"}
              and isinstance(value["text"], str)):
            content[name] = value["text"].encode()
        else:
            raise ValueError(f"Invalid content binding for {name} in {path.name}")
    if "legacy_package_resources" in descriptor:
        if (field != "composition" or metadata["kind"] != "knowledge"
                or descriptor.get("authority", "package") != "package" or resource_aliases):
            raise ValueError("Legacy resources require a dedicated package composition")
        resource_aliases.update(
            _legacy_package_resources(metadata, descriptor["legacy_package_resources"], material)
        )
    if "package_original_resources" in descriptor:
        if (field != "composition" or metadata["kind"] != "knowledge"
                or descriptor.get("authority", "package") != "package" or resource_aliases
                or content or dependencies):
            raise ValueError("Published originals require a dedicated package composition")
        resource_aliases.update(_package_resource_aliases(
            metadata, descriptor["package_original_resources"], material,
            source_prefix=_RECORD_LIBRARY,
        ))
    if field == "composition" and "entrypoint" not in metadata and metadata["kind"] != "case":
        metadata["entrypoint"] = "navigation.json"
        if "navigation.json" in content:
            raise ValueError("Explicit navigation content must declare its entrypoint")
        content["navigation.json"] = _json(metadata[field])
    if resource_aliases:
        required_l3 = {
            node for route in metadata[field]["routes"].values() if route["layer"] == "L3"
            for node in route["required"]
        }
        if not required_l3.issuperset(resource_aliases.values()):
            raise ValueError("Resource aliases must bind required L3 route roots")
        metadata[field]["resource_aliases"] = resource_aliases
    if field == "composition":
        for route in metadata[field]["routes"].values():
            resource = route.get("resource")
            if resource is not None and (
                not isinstance(resource, str) or resource not in resource_aliases
                or resource_aliases[resource] not in route["required"]
            ):
                raise ValueError("A resource route must require its own verified resource alias")
    bundle = Bundle(metadata, content, dependencies)
    ref = descriptor.get("authority", "package") + ":" + metadata["id"]
    return AtomPin(ref, bundle.revision), bundle


def _host_skill(bundle: Bundle, nodes: dict, material: dict) -> tuple[str, dict[str, bytes]]:
    declaration = bundle.metadata["composition"]["skill"]
    name, description = declaration["name"], declaration["description"]
    if (not isinstance(name, str) or len(name) > 64
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name)):
        raise ValueError(f"Invalid host skill name: {name}")
    if not isinstance(description, str) or not 1 <= len(description.strip()) <= 1024:
        raise ValueError(f"Invalid host skill description: {name}")
    if declaration["body"] not in nodes:
        raise ValueError(f"Undeclared navigation node for host skill {name}")
    sections = declaration.get("sections", [])
    if not isinstance(sections, list) or not all(isinstance(key, str) and key in nodes
                                                  for key in sections):
        raise ValueError(f"Host skill {name} must declare each procedure section as a node")
    pins = [nodes[key] for key in (declaration["body"], *sections)]
    if material[pins[0]][1]["layer"] != "L0":
        raise ValueError(f"Host skill {name} must start at an L0 navigation atom")
    if len(set(pins)) != len(pins):
        raise ValueError(f"Repeated host skill section in {name}")
    body = b"".join(material[pin][0] for pin in pins)
    markdown = body.decode("utf-8")
    if "frontmatter" in declaration:
        path = safe_path(declaration["frontmatter"])
        if path not in bundle.content:
            raise ValueError(f"Missing pinned host frontmatter for {name}")
        header = bundle.content[path]
        stream = BytesIO(header)
        host, _ = _frontmatter_parts(stream)
        if (host.get("name") != name or host.get("description") != description
                or stream.read().strip() or not header.endswith(b"\n")):
            raise ValueError(f"Invalid host frontmatter for {name}")
    else:
        quoted = json.dumps(description, ensure_ascii=False)
        header = f"---\nname: {json.dumps(name)}\ndescription: {quoted}\n---\n\n".encode()
    output = {f"skills/{name}/SKILL.md": header + body}
    resources = declaration.get("resources", {})
    for relative, node in resources.items():
        if safe_path(relative).partition("/")[0] not in {"references", "assets", "scripts"}:
            raise ValueError(f"Unsupported host skill resource: {relative}")
        if "/" not in relative:
            raise ValueError(f"Expected a file inside a host resource directory: {relative}")
        if node not in nodes:
            raise ValueError(f"Undeclared resource node {node} for host skill {name}")
        output[f"skills/{name}/{relative}"] = material[nodes[node]][0]
    links = re.findall(r"\]\(<?(?:\./)?((?:references|assets|scripts)/[^\s)>#?]+)", markdown)
    if any(link not in resources for link in links):
        raise ValueError(f"Undeclared resource linked from host skill {name}")
    return name, output


def _pinned_source(source: dict, path: str, roots: Mapping[str, Path], *,
                   embedded_digest: str | None = None) -> bytes | None:
    snapshot = source.get("sha256")
    if not isinstance(snapshot, str) or not re.fullmatch(r"[0-9a-f]{64}", snapshot):
        raise ValueError(f"Missing complete source file digest for {path}")
    if source.get("path", path) != path:
        raise ValueError(f"Atom path differs from its pinned source path: {path}")
    key = source.get("commit", snapshot)
    if key not in roots:
        if "commit" not in source and snapshot == embedded_digest:
            return None
        raise ValueError(f"Missing pinned source root for {key} at {path}")
    original = owned_path(roots[key], path).read_bytes()
    if digest(original) != snapshot:
        raise ValueError(f"Complete pinned source file differs at {path}")
    return original


def _source_span_content(metadata: dict, resource: str, roots: Mapping[str, Path]) -> bytes:
    if resource != metadata["atom"].get("resource", metadata.get("entrypoint")):
        raise ValueError("Only the declared Atom resource can use a source span binding")
    source, path, start, end = atom_source_span(metadata)
    original = _pinned_source(source, path, roots)
    if original is None or end > len(original):
        raise ValueError(f"Atom source range exceeds the pinned file at {path} [{start}, {end})")
    return original[start:end]


def _verify_source(body: bytes, record: dict, roots: Mapping[str, Path]) -> bool:
    path = record["source_path"]
    start, end = record["source_byte_range"]
    embedded_digest = record["sha256"] if start == 0 else None
    original = _pinned_source(record["source"], path, roots, embedded_digest=embedded_digest)
    if original is None:
        return False
    if end > len(original) or original[start:end] != body:
        raise ValueError(f"Atom bytes differ from pinned source range at {path} [{start}, {end})")
    return True


def _authored_inputs(directory: Path, field: str, material: dict, roots: Mapping[str, Path]):
    for path in sorted(directory.glob("*.json")):
        if not re.fullmatch(IDENTITY, path.stem):
            raise ValueError(f"Invalid descriptor filename: {path.name}")
        descriptor = json.loads(owned_path(directory, path.name).read_bytes())
        register_skills = descriptor.get("register_skills", False)
        if type(register_skills) is not bool or (register_skills and field != "atom"):
            raise ValueError(f"Invalid Skill registry marker: {path.name}")
        pin, bundle = _authored(directory, path, field, descriptor, material, roots)
        yield path.stem, pin, bundle, register_skills
        if "parts" not in descriptor:
            continue
        if field != "atom" or len(bundle.content) != 1 or bundle.dependencies:
            raise ValueError("Atom parts require a single, self-contained original")
        body, origin = material[pin]
        if not _complete_original(body, origin):
            raise ValueError("Atom parts require a complete L3 source")
        parts = descriptor["parts"]
        if not isinstance(parts, dict) or not parts:
            raise ValueError("Atom parts must declare named source spans")
        is_skill = PurePosixPath(origin["source_path"]).name == "SKILL.md"
        members = skill_spans(body) if is_skill else member_spans(body)
        for name, part in parts.items():
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
                raise ValueError(f"Invalid atom part name: {name}")
            start, end = part["byte_range"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(body):
                raise ValueError(f"Invalid source range for atom part {name}")
            if is_skill:
                section = part.get("skill_section")
                if (not isinstance(section, str)
                        or members.get(section) != (part["layer"], start, end)):
                    raise ValueError(f"Mismatched Skill section source range or layer: {name}")
                locator = {"source_section": section}
                fields = section
            else:
                pointers = part.get("pointers")
                if (not isinstance(pointers, list) or not pointers or not all(
                        isinstance(ptr, str) and ptr.startswith("/") for ptr in pointers)):
                    raise ValueError(f"Expected source JSON pointers for atom part {name}")
                if not matches_span(members, pointers, start, end):
                    raise ValueError(f"JSON pointers do not match the source range for part {name}")
                locator = {"source_pointers": pointers}
                fields = ", ".join(ptr.removeprefix("/") for ptr in pointers)
            atom = bundle.metadata["atom"]
            span = {**atom["source_span"], "byte_range": [start, end], "sha256": part["sha256"]}
            title = bundle.metadata.get("title", bundle.metadata["id"])
            child = Bundle({
                **bundle.metadata, "id": bundle.metadata["id"] + "." + name,
                "title": part.get("title", f"{title} — {fields}"),
                "summary": part.get("summary", bundle.metadata.get("summary", "")),
                "entrypoint": "excerpt",
                "atom": {**atom, "resource": "excerpt", "layer": part["layer"],
                         "source_span": span, **locator},
            }, {"excerpt": body[start:end]}, {})
            child_pin = AtomPin(pin.ref + "." + name, child.revision)
            yield path.stem + "." + name, child_pin, child, False


def _validate_pinned_records(material: dict, compositions: dict) -> None:
    """Use the pinned originals, never the author's checkout or an unbound L3 as a target."""
    originals = {}
    for pin, (body, origin) in material.items():
        path = origin["source_path"]
        if (path.startswith(_RECORD_LIBRARY + "records/") and path.endswith(".json")
                and _complete_original(body, origin)):
            originals[pin] = decode_record(PurePosixPath(path).name, body)

    records = []
    for pin, bundle in compositions.items():
        metadata = bundle.metadata
        if metadata["kind"] != "knowledge" or metadata.get("entrypoint") != "record.json":
            continue
        declaration = metadata["composition"]
        alias = declaration.get("resource_aliases", {}).get("record.json")
        node = declaration["nodes"].get(alias)
        target = AtomPin(node["ref"], node["revision"]) if node else None
        record = originals.get(target)
        if (record is None or pin.ref != "package:" + record["id"] or bundle.dependencies
                or metadata.get("index_type") == "packaged-skill"
                or bundle.content.get("record.json") != _json(record)):
            raise ValueError(f"Record requires its own pinned original: {pin.ref}")
        records.append(record)
    index_records(records)
    # Never publish item-level restrictions to a reader that can ignore them.
    if any(record["schema_version"] == 2 for record in originals.values()):
        raise ValueError("Record v2 cannot be published in the legacy generation format")


def _prepare(source: Path, permits: Callable[[AtomPin, str], bool], roots: Mapping[str, Path],
             legacy_package: Path | None = None):
    files, entries, material, compositions = {}, {}, {}, {}
    skills = {}
    registry = None
    for family, field in (("atoms", "atom"), ("compositions", "composition")):
        directory = owned_path(source, family)
        if not directory.is_dir():
            raise ValueError(f"Missing authored {family} directory")
        inputs = _authored_inputs(directory, field, material, roots)
        for position, (stem, pin, bundle, register_skills) in enumerate(inputs):
            if pin.ref in entries:
                raise ValueError(f"Duplicate qualified reference: {pin.ref}")
            view = bundle.view()
            declaration = view[field]
            if (not all(permits(pin, operation) for operation in _PUBLISH)
                    or not permits_operations(declaration, _PUBLISH)):
                raise PermissionError(f"Publication denied for {pin.ref}")
            applies(declaration["when"], {})
            # Composition resources retain their full logical names inside a short storage path.
            prefix = f"knowledge/atoms/{stem}" if field == "atom" else f"knowledge/c/{position}"
            if prefix + ".json" in files:
                raise ValueError(f"Duplicate generated manifest: {prefix}")
            files[prefix + ".json"] = _json(bundle.manifest())
            if declaration.get("skill") != {"directory_entry": True}:
                files.update({prefix + "/" + name: data for name, data in bundle.content.items()})
            entry = {"revision": pin.revision, "manifest": prefix + ".json", "kind": view["kind"]}
            for key in ("title", "summary"):
                if isinstance(view.get(key), str):
                    entry[key] = view[key]
            if field == "atom":
                material[pin] = atom_material(bundle, view)
                entry["source_range_verified"] = _verify_source(*material[pin], roots)
                entry["layer"] = declaration["layer"]
                body, origin = material[pin]
                if register_skills:
                    if registry is not None:
                        raise ValueError("Multiple pinned Skill registry originals")
                    if (origin["source_path"] != _RECORD_LIBRARY + "skill-index.json"
                            or not _complete_original(body, origin)
                            or not entry["source_range_verified"] or declaration["when"]):
                        raise ValueError("Skill registry requires a public verified original")
                    registry = body
            else:
                compositions[pin] = bundle
            entries[pin.ref] = entry

    for pin, bundle in compositions.items():
        view = bundle.view()
        declaration = view["composition"]
        case = DecisionSource.from_bundle(pin.ref, bundle, view) if view["kind"] == "case" else None
        select_routes(declaration, layer="L0", context={}, case=case, finding=None)
        nodes = {key: AtomPin(node["ref"], node["revision"])
                 for key, node in declaration["nodes"].items()}
        for node in nodes.values():
            if node not in material:
                raise ValueError(f"Missing pinned atom {node.ref} at {node.revision} for {pin.ref}")
        for route in declaration["routes"].values():
            layers = {material[nodes[name]][1]["layer"] for name in route["required"]}
            if route["layer"] not in layers:
                raise ValueError(f"No required root supplies {route['layer']} for {pin.ref}")
        if "skill" in declaration:
            if declaration["skill"] == {"directory_entry": True}:
                name, output = export_directory_skill(bundle)
            else:
                name, output = _host_skill(bundle, nodes, material)
            if name in skills:
                raise ValueError(f"Multiple compositions export host skill {name}")
            skills[name] = pin.ref
            files.update(output)
    _validate_pinned_records(material, compositions)
    missing = PUBLIC_TASKS - skills.keys()
    if missing:
        raise ValueError(f"Missing public task compositions: {', '.join(sorted(missing))}")
    if registry is not None:
        _register_skills(registry, entries, compositions, skills, files)
    if legacy_package is not None:
        from .legacy_package import LegacyPackage

        members = LegacyPackage.read_files(legacy_package)
        package = LegacyPackage.from_files(members)
        for declaration in package.callers:
            pin = declaration.proof.pin
            if not all(permits(pin, operation) for operation in _PUBLISH):
                raise PermissionError(f"Publication denied for {pin.ref}")
        files.update({f"{LEGACY_PACKAGE_PATH}/{name}": body for name, body in members.items()})
    portable = {name.casefold() for name in files}
    parents = (p.as_posix().casefold() for name in files for p in PurePosixPath(name).parents)
    if len(portable) != len(files) or any(p in portable for p in parents):
        raise ValueError("Generation contains colliding resource paths")
    seal = {"format": FORMAT, "entries": entries, "skills": skills,
            "files": {name: digest(data) for name, data in files.items()}}
    generation = "sha256:" + digest(_json(seal))
    files[SEAL] = _json({**seal, "generation": generation})
    return generation, files


def build_generation(source: Path, target: Path, *, permits: Callable[[AtomPin, str], bool],
                     source_roots: Mapping[str, Path] | None = None,
                     legacy_package: Path | None = None) -> str:
    """Stage and verify a complete new generation; repeat installs must have identical bytes."""
    source = filesystem_root(source).resolve(strict=True)
    target = filesystem_root(target)
    if target.is_symlink() or target.resolve() != target:
        raise ValueError("Generation target must be a physical directory")
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("Separate the authored and installed generation roots")
    roots = {key: filesystem_root(path).resolve(strict=True)
             for key, path in (source_roots or {}).items()}
    generation, files = _prepare(source, permits, roots, legacy_package)
    if target.exists():
        return InstalledGeneration(
            target, expected=generation, allow_install_cache=False,
        ).generation
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".atomic-build-", dir=target.parent) as staging:
        root = Path(staging) / "generation"
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        InstalledGeneration(root, expected=generation, allow_install_cache=False)
        try:
            root.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            return InstalledGeneration(
                target, expected=generation, allow_install_cache=False,
            ).generation
    return generation
