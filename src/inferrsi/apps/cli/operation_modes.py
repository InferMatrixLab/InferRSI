"""Single-use discovery for local and session-bound Knowledge calls.

The manifest describes handlers, never permission. The CLI at the chosen location
selects a mode from its own fresh response, then enters the normal Find/Read path.
"""

from __future__ import annotations

from importlib.util import find_spec

from . import plugin

_LOCAL = "standalone_local"
_MANAGED = "session_bound"
_SCHEMAS = {
    "find": {
        _LOCAL: ("local_query.v1", "pinned_matches.v1"),
        _MANAGED: ("scoped_query.v1", "matches_with_receipt.v1"),
    },
    "read": {
        _LOCAL: ("pinned_target.v1", "material_slice.v1"),
        _MANAGED: ("scoped_target.v1", "slice_with_receipt.v1"),
    },
}


def _contract(verb, mode):
    request, response = _SCHEMAS[verb][mode]
    managed = mode == _MANAGED
    return {
        "mode": mode,
        "effect": "session_write" if managed else "read_only",
        "input_schema": request,
        "output_schema": response,
        "requires_version": 1,
        "requires": ["session", "policy", "remaining_budget"] if managed else ["local_library"],
    }


def describe(session_context: bool) -> list[dict]:
    """No project, session, device or network access during discovery."""
    reasons = {
        _LOCAL: "session_context" if session_context else None,
        _MANAGED: None if session_context else "session_required",
    }
    if find_spec("inferrsi.knowledge") is None:
        reasons = dict.fromkeys(reasons, "missing_knowledge")
    elif session_context and find_spec("inferrsi.harness") is None:
        reasons[_MANAGED] = "missing_harness"
    return [
        {"id": f"knowledge.{verb}", "modes": [
            dict(_contract(verb, mode), available=reasons[mode] is None, reason_code=reasons[mode])
            for mode in modes
        ]}
        for verb, modes in _SCHEMAS.items()
    ]


def discover(bundle_identity: dict | None, *, session_context: bool) -> dict:
    """Extend the installed v1 view, including any independent guidance switch."""
    result = plugin.capabilities(bundle_identity)
    result.update(protocol_minor=2, operation_modes_schema=1,
                  operation_modes=describe(session_context))
    plugin.validate_capabilities(result)
    return result


def _one(items, field, value):
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError("Invalid operation mode list")
    names = [item.get(field) for item in items]
    if (any(not isinstance(name, str) or not name for name in names)
            or len(names) != len(set(names)) or value not in names):
        raise ValueError("Missing or duplicate operation mode identifier")
    return items[names.index(value)]


def validate_selection(document: dict, verb: str, mode: str) -> None:
    """Validate the extension independently. An unknown prerequisite affects only its mode."""
    plugin.validate_capabilities(document)
    schema = document.get("operation_modes_schema")
    if document["protocol_minor"] < 2 or type(schema) is not int or schema != 1:
        raise ValueError("Unsupported operation mode protocol or schema")
    if mode not in _SCHEMAS.get(verb, {}):
        raise ValueError("Unknown operation mode")
    groups = document.get("operation_modes")
    group = _one(groups, "id", f"knowledge.{verb}")
    if {g["id"] for g in groups}.intersection(op["id"] for op in document["operations"]):
        raise ValueError("Ambiguous operation mode and legacy operation")
    if group.keys() & {"available", "effect", "input_schema", "output_schema", "requires"}:
        raise ValueError("Flattened operation mode")
    entry = _one(group.get("modes"), "mode", mode)
    for key, expected in _contract(verb, mode).items():
        if type(entry.get(key)) is not type(expected) or entry[key] != expected:
            raise ValueError(f"Unsupported operation mode {key}")
    if entry.get("available") is not True or entry.get("reason_code", "") is not None:
        raise ValueError(f"Unavailable operation mode: {entry.get('reason_code') or 'unknown'}")


def prepare_invocation(request, parser, bundle_identity):
    """Resolve a typed argv in this process. Never accept a cached manifest as a grant."""
    argv = request.arguments
    if not argv or request.mode not in _SCHEMAS.get(argv[0], {}):
        raise ValueError("Unknown operation mode or command")
    args = parser.parse_args(argv)
    managed = args.session is not None
    view = discover(bundle_identity, session_context=managed)
    if request.expect_runtime and request.expect_runtime != [
        view["runtime_version"], view["content_sha256"],
    ]:
        raise ValueError("Plugin runtime changed or unidentifiable; rediscover at this location")
    validate_selection(view, args.command, request.mode)
    if managed != (request.mode == _MANAGED):
        raise ValueError("Invalid operation mode session context")
    if args.input is not None or args.skill_root is not None or args.store is not None:
        raise ValueError("This operation mode requires the local library")
    if args.command == "find":
        if (args.delegate_indexer or args.query is None or args.platform is not None
                or args.external_source is not None or args.external_limit is not None
                or args.external_timeout != 8.0 or args.revisions or args.searchspace_coordinate
                or args.show_searchspace_coordinates):
            raise ValueError("This operation mode accepts local queries only")
        args.no_external = args.json = True
    elif (not args.id or not args.revision or args.task is not None or args.locator is not None
          or managed != bool(args.search_ref) or args.history):
        raise ValueError("Read operation mode requires a pinned target in the selected scope")
    return args


def with_scope_hints(result: dict) -> dict:
    """Project only notices already released with this Find. No inference from the query.

    Keep a field only for a single, recognized cause. In particular, unknown
    covers ranges and undeclared facts as well as omitted input. Never attach
    a warning about a filtered candidate to a returned target.
    """
    if not result.get("warnings"):
        return result
    from ...knowledge.atomic.conditions import CONDITION_FIELDS

    outside, unverified = set(), set()
    for warning in result["warnings"]:
        reasons = warning.get("reasons", ())
        if len(reasons) != 1:
            continue
        code, _, field = reasons[0].partition(".")
        if field in CONDITION_FIELDS:
            if code == "conflict":
                outside.add(field)
            elif code == "unknown":
                unverified.add(field)
    hints = {"next": "Verify source limits or use other evidence. Keep target facts unchanged."}
    if outside:
        hints["outside_scope"] = sorted(outside)
    if unverified:
        hints["unverified"] = sorted(unverified)
    return {**result, "scope_hints": hints}
