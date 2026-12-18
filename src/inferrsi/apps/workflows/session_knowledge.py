"""Adapt CLI options to a shared Harness knowledge operation."""

from inferrsi.harness.manager import ReadSessionKnowledge, knowledge_operation, run_session
from inferrsi.harness.records.knowledge_capture import scoped_response
from inferrsi.knowledge.atomic.delivery import assemble_context_text
from inferrsi.knowledge.atomic.ranking_policy import DEFAULT_RANKING_POLICY, managed_ranking_policy

from ..integrations.external_channels import round_provider


def _operate(args, reader, action, options, *, sealed_source_for):
    return knowledge_operation(
        args.session, reader, action, options, default_policy=DEFAULT_RANKING_POLICY,
        ranking_policy_for=managed_ranking_policy,
        assemble_context=assemble_context_text, external_provider_for=round_provider,
        sealed_source_for=sealed_source_for,
    )


def _external_read_args(session, search_ref, locator):
    return ["read", "--session", str(session), "--search-ref", search_ref, "--locator", locator]


def _response(args, saved):
    document = saved["context"]
    request = document["request"]
    if request.get("mode") == "pinned_selection" and "search_ref" in request:
        return {**saved, "ref": request["ref"], "revision": request["revision"],
                "search_ref": request["search_ref"], "receipt": document["selection"],
                "knowledge_generation": request["knowledge_generation"]}
    view = scoped_response(
        saved["context"], saved["reference"], str(args.session),
        skill_root=args.skill_root, store=args.store,
    )
    if "external" in saved:
        external = saved["external"]
        search_ref = external["reference"]["path"]
        view["external"] = {**external, "items": [
            {**hit, "read_args": _external_read_args(args.session, search_ref, hit["locator"])}
            for hit in external["items"]
        ]}
    return view


def find_in_session(args, reader, options, *, sealed_source_for=None):
    return _response(args, _operate(args, reader, "find", options,
                                    sealed_source_for=sealed_source_for))


def session_directory(args, *, bundled_seal=None):
    """Open only the installed catalog, after the manager has checked admission."""
    from inferrsi.knowledge.atomic.catalog import open_catalog_selection

    options = {"catalog": lambda: open_catalog_selection(bundled_seal=bundled_seal),
               "cite": args.cite}
    result = _operate(args, None, "directory", options, sealed_source_for=None)
    if args.cite is not None:
        return {"file": args.cite, "reference": result["reference"]}
    return result


def _read_external(args, source_flags, *, locator, page):
    if not locator:
        raise ValueError("External session Read requires --locator")
    if (source_flags or any(value is not None for value in (
            args.id, args.revision, args.resource, args.byte_range,
            args.layer, args.finding, args.max_bytes,
    )) or args.compact or args.material or args.omit_resources):
        raise ValueError("Use only --session, --search-ref, --locator and --page for external Read")
    if page is not None and (type(page) is not int or page < 1):
        raise ValueError("page must be a positive integer")

    from inferrsi.harness.executor import assess_packaged_task

    result = run_session(
        ReadSessionKnowledge(session=args.session, search_ref=args.search_ref,
                             locator=locator, page=1 if page is None else page),
        assess_packaged=assess_packaged_task, ranking_policy_for=managed_ranking_policy,
        external_provider_for=round_provider,
    )
    context = result["context"]
    if context["page"] < context["pages"]:
        result["next_read_args"] = [
            *_external_read_args(args.session, args.search_ref, locator),
            "--page", str(context["page"] + 1),
        ]
    return result


def read_in_session(args, reader, *, sealed_source_for=None):
    if not args.search_ref:
        raise ValueError("A session read requires the --search-ref returned by Find")
    source_flags = [
        flag for flag, value in (
            ("--skill-root", args.skill_root), ("--store", args.store),
            ("--installed-library", args.installed_library),
        ) if value
    ]
    locator, page = getattr(args, "locator", None), getattr(args, "page", None)
    if locator is not None or page is not None:
        return _read_external(args, source_flags, locator=locator, page=page)
    if args.id is None:
        raise ValueError("A local session Read requires a knowledge ID")
    if args.compact:
        raise ValueError("Session Find supports a pinned body or --resource read")
    options = {
        "search_ref": args.search_ref, "ref": args.id, "revision": args.revision,
        "resource": args.resource, "byte_range": args.byte_range, "source_flags": source_flags,
        "layer": args.layer, "finding": args.finding, "max_bytes": args.max_bytes,
        "material": args.material, "omit_resources": args.omit_resources,
    }
    return _response(args, _operate(args, reader, "read", options,
                                    sealed_source_for=sealed_source_for))
