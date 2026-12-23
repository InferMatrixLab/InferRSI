"""Resolve the two public knowledge verbs before parsing an operation's options."""

from __future__ import annotations

import argparse

_COMPAT = frozenset({"catalog-select", "collect", "resource", "context"})
_INVENTORY = {
    "--id", "--archive", "--capture-id", "--context-bytes", "--decision-card",
    "--json", "--kind", "--limit", "--relevance", "--relevance-method",
    "--repo-type", "--tier", "--scenario", "--backend",
}


def route(words):
    """Return the operation and its still-unparsed arguments, including literal data."""
    if len(words) < 2 or words[0] != "knowledge" or words[1] not in {"find", "read"}:
        return None
    verb = words[1]
    tail = list(words[2:])
    options = tail[:tail.index("--")] if "--" in tail else tail
    names = {word.partition("=")[0] for word in options}
    if "--catalog" in options:
        tail.remove("--catalog")
        return "catalog-select", tail
    if verb == "find":
        if not tail:
            return "knowledge navigation", tail
        if "--records" in options:
            tail.remove("--records")
            return "knowledge list", tail
    else:
        if "--metadata" in options:
            tail.remove("--metadata")
            return "knowledge show", tail
        if "--format" in names:
            return "context", tail
        if "--output" in names:
            return "resource", tail
        if names & _INVENTORY:
            return "collect", tail
    return verb, tail


def register(commands, knowledge, actions, root, *, directory):
    """Advertise only public names. The old spellings remain executable."""
    from .arguments import command_parser

    actions.collection = command_parser(root, "collect")
    commands.metavar = "{" + ",".join(n for n in commands.choices if n not in _COMPAT) + "}"
    actions.metavar = "{find,read,directory}" if directory else "{find,read}"
    knowledge.epilog = (
        "Use 'find' and 'read' as stable short names for search and single reads. "
        "Use the full names for other modes."
    )
    for name, summary, modes in (
        ("find", "Browse tasks, list records or search for knowledge",
         "No arguments: browse installed tasks and references. "
         "Use --records [FILTERS] to list records or QUERY --catalog for Agent selection."),
        ("read", "Read a task, hit, selection or resource",
         "Use ID --metadata for a record, --catalog QUERY --selection FILE for a selection, "
         "or repeated --id ID [--json] for a collection. Use [ID ...] --format markdown "
         "[--output FILE] for cited text or ID --resource PATH --revision REV --output FILE "
         "for raw bytes."),
    ):
        actions.add_parser(name, parents=[command_parser(root, name)], add_help=False,
                           help=summary, epilog=modes)


class KnowledgeActions(argparse._SubParsersAction):
    """Let the live, custom and historical parsers dispatch the same verb."""

    def __init__(self, *args, historical=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.historical = historical

    def __call__(self, parser, namespace, values, option_string=None):
        from .arguments import _catalog_arguments, _context_arguments, _resource_arguments

        routed = route(["knowledge", *values])
        if routed is None:
            return super().__call__(parser, namespace, values, option_string)
        operation, tail = routed
        verb = values[0]
        command, _, action = operation.partition(" ")
        prog = self.choices[verb].prog
        parser_class = type(parser)
        if command in {"find", "read"}:
            target = self.choices[command]
        elif command == "catalog-select":
            target = parser_class(prog=f"{prog} --catalog", allow_abbrev=False)
            _catalog_arguments(target, verb=verb)
        elif command == "resource":
            target = parser_class(prog=prog, allow_abbrev=False)
            _resource_arguments(target, modern=True)
        elif command == "context":
            target = parser_class(prog=prog, allow_abbrev=False)
            _context_arguments(target, modern=True)
            if self.historical:
                target.set_defaults(query="")
        else:
            # Reuse the option definitions without printing a retired spelling in help.
            suffix = {"list": " --records", "show": " --metadata"}.get(action, "")
            parent = self.choices[action] if action else self.collection
            target = parser_class(prog=prog + suffix, parents=[parent], add_help=False,
                                  allow_abbrev=False)
        if command == "context":
            # In 3.10/3.11 intermixed parsing can reparse values after '--' as options.
            end = tail.index("--") if "--" in tail else len(tail)
            target.parse_intermixed_args(tail[:end], namespace)
            namespace.ids = (namespace.ids + tail[end + 1:]) or None
            del namespace.format
        else:
            target.parse_args(tail, namespace)
        namespace.command = command
        if action:
            namespace.knowledge_action = action
        else:
            vars(namespace).pop(self.dest, None)
