"""Explicit local research commands, separate from managed Knowledge retrieval."""

from pathlib import Path


def add_parser(commands):
    research = commands.add_parser("research", help="Read-only local repository research")
    actions = research.add_subparsers(dest="research_action", required=True)
    history = actions.add_parser("history", help="Find unvalidated local Git-history candidates")
    history.add_argument("--repo", type=Path, required=True, help="Local Git checkout root")
    history.add_argument("--revision", default="HEAD", help="Local revision (default: HEAD)")
    history.add_argument("--query", help="Explicit relevance query")
    history.add_argument("--diagnosis", type=Path, help="UTF-8 text or diagnosis JSON file")
    history.add_argument("--path", action="append", default=[], help="Relative file/directory")
    history.add_argument("--topic", action="append", default=[], help="NAME=REGEX topic filter")
    history.add_argument("--limit", type=int, default=20, help="Results (1-500, default: 20)")
    history.add_argument("--max-commits", type=int, default=500, help="Visited commits (1-500)")
    history.add_argument("--max-bytes", type=int, default=1048576, help="Bytes (4096-1048576)")
    history.add_argument("--timeout", type=float, default=30, help="Scan seconds (0 < n <= 30)")
    history.add_argument("--output", type=Path, help="New report file outside the target checkout")
    history.add_argument("--json", action="store_true", help="JSON output (also the default)")


def report(args):
    from ..host.targets.history import research_history

    topics = {}
    for value in args.topic:
        name, separator, pattern = value.partition("=")
        if not separator or not name or name in topics:
            raise ValueError("--topic requires unique NAME=REGEX entries")
        topics[name] = pattern
    return research_history(
        args.repo, revision=args.revision, query=args.query, diagnosis=args.diagnosis,
        paths=args.path, topics=topics, limit=args.limit, max_commits=args.max_commits,
        max_bytes=args.max_bytes, timeout=args.timeout, output=args.output,
    )
