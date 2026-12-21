"""Publish a replaceable, local view of committed evidence, separate from delivery."""
import json
import os
import sys
import time
from collections import Counter
from importlib.resources import files
from pathlib import Path

from ..storage._staging import staged
from ..storage.artifacts import file_lock
from . import case_trace

PRODUCER = "inferrsi.session-trace.v1"
MARKER = '<meta name="generator" content="InferRSI session trace">'
MAX_BYTES = 16 * 1024 * 1024


def _templates():
    assets = files("inferrsi").joinpath("apps", "views")
    return tuple(assets.joinpath(name).read_text(encoding="utf-8")
                 for name in ("trace_dashboard.html", "search_path.html"))


def _script_data(payload):
    return payload.replace("<", r"\u003c").replace("&", r"\u0026").replace(">", r"\u003e")


def render_trace(data):
    """Return canonical JSON and the same snapshot embedded in the packaged viewer."""
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    template, search = _templates()
    template = template.replace("<!--SEARCH_PATH_VIEW-->", search)
    return payload, template.replace("<!--TRACE_DATA-->", _script_data(payload))


def primary_panel(data, *, live=False):
    """Mount the shared viewer above native details, isolating its styles and events."""
    from ...harness.records import agent_trace

    # A live snapshot can outlast the opt-in invocation which produced it.
    if not agent_trace.enabled():
        data = {**data, "cases": [
            {**case, "extensions": {k: v for k, v in case.get("extensions", {}).items()
                                    if k != "agent_trace"}} for case in data["cases"]
        ]}
    template, search = _templates()
    # Only packaged markup is split here. All untrusted values stay in the JSON block.
    css = template.split("<style>", 1)[1].split("</style>", 1)[0]
    css = css.replace(":root{", ":host{").replace("body{margin:0;", ":host{display:block;margin:0;")
    markup = template.split("<body>", 1)[1].split("<!--SEARCH_PATH_VIEW-->", 1)[0]
    markup = markup.replace("<!--NATIVE_LINK-->", '<a href="#native-evidence">实验与原始证据 ↓</a>')
    if live:
        markup = markup.replace("离线快照", "实时更新").replace("只读快照", "只读视图")
    styles, graph = search.split("<script>", 1)
    script = template.split("<script>", 1)[1].split("</script>", 1)[0]
    payload = _script_data(json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return (
        '<div id="primary-trace" lang="zh-CN"></div>'
        f'<template id="trace-template"><style>{css}</style>{styles}{markup}</template>'
        f'<script type="application/json" id="trace-data">{payload}</script>'
        '<script data-inferrsi-primary>(function(document) {\n'
        "document.append(window.document.querySelector('#trace-template').content.cloneNode(true));\n"
        + graph.split("</script>", 1)[0] + "\n" + script
        + "})(window.document.getElementById('primary-trace').attachShadow({mode:'open'}));\n"
        "</script>"
    )


def _hit_counts(rows, steps):
    # One search hit can be read or cited many times. Never pool by title or
    # borrow the delivery of the same skill from a different query or revision.
    hits = {(r["context_id"], i["ref"], i["revision"])
            for r in rows if r.get("entrypoint") == "find" and r["state"] == "verified"
            for i in r.get("items", ()) if i.get("ref") and i.get("revision")
            and "[redacted]" not in (i["ref"], i["revision"])}
    deliveries = {}
    for row in rows:
        if (row.get("entrypoint") != "read" or row["state"] != "verified"
                or row.get("prepared_not_consumed")):
            continue
        for item in row.get("items", ()):
            key = (row.get("search_context_id"), row.get("selection_ref", item["ref"]),
                   row.get("selection_revision", item["revision"]))
            if key in hits and item["delivered"]:
                deliveries[row["context_id"], item["ref"]] = key
    cited, adopted = set(), set()
    for step in steps:
        for context in step.get("context_ids", ()):
            for ref in step["knowledge_refs"]:
                if key := deliveries.get((context, ref)):
                    cited.add(key)
                    if step["decision"]["outcome"] == "adopted":
                        adopted.add(key)
    return {"hits": len(hits), "delivered_hits": len(set(deliveries.values())),
            "cited_hits": len(cited), "adopted_hits": len(adopted)}


def counters(path):
    """A feedback candidate with counts only. Never copy session labels or free text."""
    rows = path["retrievals"]
    steps = path["iterations"]
    outcomes = Counter(s["decision"]["outcome"] for s in steps)
    return {
        "schema_version": 1, "kind": "search_counts", "allowed_use": "review_only",
        "eligible_for_evolver": False, "generator": PRODUCER,
        **_hit_counts(rows, steps),
        "finds": sum(r.get("entrypoint") == "find" for r in rows),
        "reads": sum(r.get("entrypoint") == "read" for r in rows),
        "unavailable_captures": sum(r["state"] != "verified" for r in rows),
        "attempts": len(steps),
        "attempts_with_citations": sum(bool(s["knowledge_refs"]) for s in steps),
        "unresolved_citations": sum(s.get("unresolved_citations", 0) for s in steps),
        "outcomes": dict(outcomes),
        "final_recorded": bool(path.get("final")),
    }


def _owned(path):
    """Refuse symlinks, special files, or unrelated user data at all destinations."""
    if path.is_symlink():
        raise ValueError("Unsafe trace output")
    if not path.exists():
        return {}
    if not path.is_file() or path.stat().st_size > MAX_BYTES * 2:
        raise ValueError("Invalid trace output")
    if path.suffix == ".html":
        with path.open("rb") as stream:
            if MARKER.encode() not in stream.read(1024):
                raise ValueError("Unowned HTML")
        return {}
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict) or doc.get("generator") != PRODUCER:
        raise ValueError("Unowned JSON")
    return doc


def retained_profile(root, campaign_id):
    """Recover only validated clock values. Never reuse saved narrative or verdicts."""
    from .task_profile import retained_commands

    directory = root / "trace"
    if directory.is_symlink() or directory.resolve().parent != root.resolve():
        return None
    try:
        previous = _owned(directory / "trace.json")
        if previous.get("campaign_id") != campaign_id:
            return None
        return retained_commands(previous.get("history"))
    except (OSError, ValueError, KeyError, IndexError, TypeError, RecursionError):
        return None


def managed_case(root, path, *, profile=None):
    """Use identical case projection for automatic, native and checkout reviews."""
    if profile is None:
        profile = retained_profile(root, path["campaign_id"])
    case = case_trace.from_search(path, profile=profile, feedback=counters(path))
    from ...harness.records import agent_trace

    if agent_trace.enabled():
        try:
            if (root / agent_trace.FILENAME).is_file():
                from .agent_trace import agent_trace_report

                case["extensions"]["agent_trace"] = agent_trace_report(root)
        except Exception:
            # A damaged optional journal must not hide native search or timing evidence.
            pass
    return case


def _publish(root, action, start_ns, end_ns):
    from .managed_search_path import managed_path
    from .task_profile import append_operation, project

    dest = root / "trace"
    marker = dest / ".owner"
    if dest.is_symlink() or dest.resolve().parent != root:
        raise ValueError("Unsafe output directory")
    if not dest.exists():
        dest.mkdir(mode=0o700)
        with marker.open("x", encoding="ascii") as stream:
            stream.write(PRODUCER)
    if (marker.is_symlink() or not marker.is_file() or marker.stat().st_size != len(PRODUCER)
            or marker.read_bytes() != PRODUCER.encode()):
        raise ValueError("Unowned trace directory")
    # Never acquire the execution lock or hold it while rendering a view.
    with file_lock(marker):
        trace = dest / "trace.json"
        dashboard = dest / "dashboard.html"
        feedback = dest / "feedback.json"
        previous = _owned(trace)
        _owned(dashboard)
        _owned(feedback)
        path = managed_path(root)
        if previous and previous.get("campaign_id") != path["campaign_id"]:
            raise ValueError("Trace belongs to a different session")
        raw = append_operation(previous.get("history"), action=action,
                               start_ns=start_ns, end_ns=end_ns)
        case = managed_case(root, path, profile=project(raw))
        counts = case["feedback"]
        data = case_trace.review([case], generator=PRODUCER, campaign_id=path["campaign_id"],
                                 history=raw["history"], prefer_search=True)
        payload, html = render_trace(data)
        if len(payload.encode()) > MAX_BYTES and "agent_trace" in case["extensions"]:
            # Never let optional observations displace the core case.
            del case["extensions"]["agent_trace"]
            payload, html = render_trace(data)
        if len(payload.encode()) > MAX_BYTES:
            raise ValueError("Trace too large")
        for output, text in ((trace, payload), (feedback, json.dumps(counts, indent=2)),
                             (dashboard, html)):
            with staged(output, ".publish-", "w", encoding="utf-8") as stream:
                stream.write(text + "\n")
        return dashboard


def refresh(session: Path, action: str, start_ns: int, end_ns: int):
    """Best effort after a CLI mutation. A diagnostic must not change its result."""
    if os.environ.get("INFERRSI_AUTO_TRACE") == "0" or action in {"status", "wait"}:
        return
    try:
        root = Path(session).resolve()
        if not (root / "state.json").is_file() or not (root / "campaign.json").is_file():
            return
        try:
            dashboard = _publish(root, action, start_ns, end_ns)
        except BlockingIOError:
            if action != "final":
                raise
            # Give a concurrent refresh a bounded opportunity to release the view.
            time.sleep(0.05)
            dashboard = _publish(root, action, start_ns, end_ns)
        if action in {"start", "final"}:
            print(f"InferRSI · Local Search Path Dashboard: {session / 'trace' / dashboard.name}",
                  file=sys.stderr)
            if action == "final":
                print("Local only. Review trace/feedback.json before sharing counts.",
                      file=sys.stderr)
    except Exception:
        print("InferRSI: local trace update skipped. Snapshot may be stale. Check retained "
              "records. Session outcome preserved.", file=sys.stderr)
