"""Export a self-contained, read-only dashboard from recorded evidence."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from importlib.resources import files
from pathlib import Path

from inferrsi.harness.records import agent_trace
from inferrsi.harness.records.evidence import inside, sanitized_text

from .attempt_html import render_attempt
from .dashboard_data import _number, load_dashboard
from .dashboard_timeline import temporal_chart
from .summary_chart import SpecError, build_svg


def _sanitize_spec(value: object, depth: int = 0) -> object:
    if depth > 12:
        raise ValueError("chart specification is too deeply nested")
    if isinstance(value, str):
        return sanitized_text(value, "")
    if isinstance(value, list):
        return [_sanitize_spec(item, depth + 1) for item in value[:100]]
    if isinstance(value, dict):
        return {key: _sanitize_spec(item, depth + 1) for key, item in value.items()
                if isinstance(key, str)}
    return value


def _bounded_chain(spec: dict) -> bool:
    """Keep malformed or adversarial chart axes from expanding without bound."""
    metrics, points = spec.get("metrics"), spec.get("points")
    baseline = spec.get("baseline")
    if not isinstance(metrics, list) or not 1 <= len(metrics) <= 7:
        return False
    if not isinstance(points, list) or not 1 <= len(points) <= 100:
        return False
    if not isinstance(baseline, dict) or not isinstance(baseline.get("metrics"), dict):
        return False
    keys = [item.get("key") if isinstance(item, dict) else None for item in metrics]
    if any(not isinstance(key, str) or not key for key in keys):
        return False
    bases = {key: _number(baseline["metrics"].get(key)) for key in keys}
    if any(value is None or value <= 0 for value in bases.values()):
        return False
    ratios = [1.0]
    for point in points:
        values = point.get("values") if isinstance(point, dict) else None
        if not isinstance(values, dict):
            return False
        for key in keys:
            number = _number(values.get(key))
            if number is None or number <= 0:
                return False
            ratio = number / bases[key]
            if not 0 < ratio <= 1_000_000:
                return False
            ratios.append(ratio)
    references = spec.get("references", [])
    if not isinstance(references, list):
        return False
    for ref in references:
        if (not isinstance(ref, dict) or not isinstance(ref.get("metric"), str)
                or ref["metric"] not in bases):
            return False
        number = _number(ref.get("value"))
        if number is None or not 0 < number / bases[ref["metric"]] <= 1_000_000:
            return False
        ratios.append(number / bases[ref["metric"]])
    axis = spec.get("axis", {})
    if not isinstance(axis, dict):
        return False
    step = _number(axis.get("step", 0.5))
    if step is None or step <= 0 or max(ratios) + step == max(ratios):
        return False
    # The shared renderer adds a 1e-9 tolerance when iterating ticks. Include
    # it in the bound, and leave room for floor/ceiling rounding.
    return (max(ratios) - min(ratios) + 1e-9) / step + 3 <= 150


def _bounded_branch(gains: list[float], tick: float) -> bool:
    """Limit a synthesized branch axis to a finite, usable scale."""
    if any(not math.isfinite(gain) or abs(1 + gain / 100) > 1_000_000 for gain in gains):
        return False
    low, high = min([0.0, *gains]), max([0.0, *gains])
    if not math.isfinite(tick) or tick <= 0 or low + tick == low or high + tick == high:
        return False
    return (high - low + 1e-9) / tick + 3 <= 150


def _round_trend(view: dict) -> dict | None:
    """Plot uniquely ordered independent measurements without claiming a chain."""
    measured = [row for row in view["candidates"] if row["improvement_pct"] is not None]
    rounds = [row["round"] for row in measured]
    if (not measured or len(measured) > 99
            or any(type(number) is not int or number <= 0 for number in rounds)
            or len(set(rounds)) != len(rounds)):
        return None
    measured.sort(key=lambda row: row["round"])
    target = view["overview"]["target_improvement_pct"]
    target_score = 100.0 + target if target is not None else None
    speedup = view.get("review_layout") == "profile_first"
    if speedup:
        if any(row["direction"] not in {"minimize", "maximize"}
               or not all(isinstance(row[key], (float, int)) and row[key] > 0
                          for key in ("baseline_median", "candidate_median")) for row in measured):
            return None
        scores = [100 * (row["baseline_median"] / row["candidate_median"]
                         if row["direction"] == "minimize"
                         else row["candidate_median"] / row["baseline_median"]) for row in measured]
        if target is not None and measured[0]["direction"] == "minimize":
            target_score = 100 / (1 - target / 100) if target < 100 else None
    else:
        scores = [100.0 + row["improvement_pct"] for row in measured]
    if any(not math.isfinite(score) or score <= 0 for score in scores):
        return None
    points = [{"phase": "Baseline", "label": "baseline", "values": {"score": 100},
               "baseline": True}]
    points.extend({"phase": "Recorded rounds", "label": f'R{row["round"]}',
                   "values": {"score": score},
                   "note": ("rolled back" if row["decision"] == "rolled_back"
                            else row["outcome"].replace("_", " "))}
                  for row, score in zip(measured, scores))
    ratios = [1.0, *(score / 100 for score in scores)]
    if target_score is not None and target_score > 0:
        ratios.append(target_score / 100)
    spread = max(ratios) - min(ratios)
    if not math.isfinite(spread):
        return None
    if spread:
        raw = spread / 5
        magnitude = 10 ** math.floor(math.log10(raw))
        fraction = raw / magnitude
        step = max(0.01, magnitude * (1 if fraction <= 1 else 2 if fraction <= 2 else
                                     5 if fraction <= 5 else 10))
    else:
        step = 0.05
    spec = {
        "title": "Performance by recorded round", "layout": "chain",
        "phases": ["Baseline", "Recorded rounds"],
        "baseline": {"label": "paired baseline", "metrics": {"score": 100}},
        "metrics": [{"key": "score", "label": "Speedup index" if speedup else "Performance index"}],
        "label_metric": "score", "points": points,
        "axis": {"step": step, "label": "Recorded round", "y_label": (
            "Speedup vs paired baseline" if speedup else "Performance index vs baseline")},
        "references": [{"label": "Target", "metric": "score", "value": target_score}]
        if target_score is not None and target_score > 0 else [],
    }
    return spec if _bounded_chain(spec) else None


def _chart(source: Path, view: dict) -> tuple[str, str]:
    if "optimization_session" in view:
        from .optimization_chart import render_curve, render_result

        return (render_result(view["optimization_session"]) + render_curve(
                    view["optimization_session"]),
                "Recorded task objectives and observed tokens; missing usage stays unknown. "
                "These curves do not establish cross-environment comparability.")
    external = [row for row in view["candidates"] if row.get("external")]
    if external:
        native = [row for row in view["candidates"] if not row.get("external")]
        if view.get("review_layout") == "profile_first":
            # Absolute protocol measurements already have their own explorer.
            # This layout uses the server chart only for native paired rounds.
            return _chart(source, {**view, "candidates": native})
        from .dashboard_external import metric_chart
        measured = [row for row in external if row["external"]["metrics"]]
        chart = metric_chart(measured) if measured else ""
        if native:
            native_chart, _ = _chart(source, {**view, "candidates": native})
            chart += native_chart
        note = "Protocol-specific absolute measurements; recorded verdicts are not recomputed."
        missing = len(external) - len(measured)
        if missing:
            note += (f" {missing} external record(s) have no recorded metrics; "
                     "see candidate details and events.")
        return chart, note
    chart_file = source / "summary-chart.json"
    spec = None
    recorded_title = False
    message = "Independent candidate results relative to their paired baselines."
    if view["overview"]["comparison_state"] == "no_data":
        return "", "No measured candidate results recorded."
    profile_first = view.get("review_layout") == "profile_first"
    # A different device or benchmark command must not invalidate earlier,
    # compatible points or silently join their trend. Other pairs stay in the key.
    if profile_first and "profile_best_improvement_pct" in view["overview"]:
        view = {**view, "candidates": [r for r in view["candidates"]
                                         if r.get("matches_profile_baseline")]}
    elif view["overview"]["comparison_state"] != "comparable":
        return "", "Comparison evidence is missing, unsupported, or incompatible."
    if not profile_first and inside(source, chart_file) and chart_file.is_file():
        try:
            if chart_file.stat().st_size <= 256 * 1024:
                recorded = json.loads(chart_file.read_text(encoding="utf-8"))
                if (isinstance(recorded, dict) and recorded.get("layout", "chain") == "chain"
                        and _bounded_chain(recorded)):
                    spec = _sanitize_spec(recorded)
                    recorded_title = isinstance(recorded.get("title"), str)
                    message = "Recorded cumulative campaign steps."
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, RecursionError):
            pass
    if spec is None:
        spec = _round_trend(view)
        if spec is not None:
            message = ("Independent candidate measurements by round; the line is not cumulative. "
                       "Check status and quality; missing results are omitted.")
    if spec is None:
        if profile_first:
            return "", "No comparable round trend available."
        trials = []
        for index, row in enumerate(view["candidates"], 1):
            gain = row["improvement_pct"]
            if gain is None:
                continue
            status = {"improved": "gain", "noise": "flat", "regressed": "regressed"}.get(
                row["outcome"], "open"
            )
            trials.append({"group": "Candidates", "label": f'{index}. {row["title"]}',
                           "values": {"gain": 1 + gain / 100}, "status": status,
                           "note": row["outcome"]})
        if not trials:
            return "", "No measured candidate results recorded."
        target = view["overview"]["target_improvement_pct"]
        gains = [row["improvement_pct"] for row in view["candidates"]
                 if row["improvement_pct"] is not None]
        if target is not None and 1 + target / 100 > 0:
            gains.append(target)
        spread = max([0.0, *gains]) - min([0.0, *gains])
        if not math.isfinite(spread):
            return "", "Recorded values exceed the supported chart scale."
        tick = 0.01 if spread < 0.05 else 10 ** math.floor(math.log10(spread / 5))
        if not _bounded_branch(gains, tick):
            return "", "Recorded values exceed the supported chart scale."
        spec = {
            "title": "Candidate gain versus paired baseline", "layout": "branch", "sort": "given",
            "baseline": {"label": "paired baseline", "metrics": {"gain": 1}},
            "metrics": [{"key": "gain", "label": "gain"}], "trials": trials,
            "axis": {"tick": tick},
            "references": [{"label": "Target", "metric": "gain", "value": 1 + target / 100}]
            if target is not None and 1 + target / 100 > 0 else [],
        }
    try:
        svg = build_svg(spec)
    except (SpecError, TypeError, ValueError, OverflowError, ZeroDivisionError):
        return "", "The recorded chart specification is invalid or incomplete."
    # The shared renderer is unchanged. Adapt its fixed light palette for this panel.
    for light, dark in {
        "#fcfcfb": "#181b1f", "#0b0b0b": "#e7e9ed", "#52514e": "#aab2bf",
        "#8a8984": "#8e98a6", "#f1f1ee": "#20242c", "#e4e3df": "#343a45",
    }.items():
        svg = svg.replace(light, dark)
    # The first title and text nodes are the caller-authored chart heading.
    # Other chart labels can contain evidence states and must not use overlays.
    if recorded_title:
        svg = svg.replace("<title>", '<title data-narrative="">', 1)
        svg = svg.replace("<text ", '<text data-narrative="" ', 1)
    return svg[svg.find("<svg"):], message


def _translations(path: Path | None) -> dict:
    """Load an explicitly supplied, bounded translation overlay."""
    if path is None:
        return {"en": {}, "zh": {}}
    with Path(path).open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("dashboard translations exceed 2 MiB")

    def unique(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate dashboard translation key")
            result[key] = value
        return result

    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid dashboard translations") from exc
    if (not isinstance(document, dict) or set(document) - {"schema_version", "en", "zh"}
            or type(document.get("schema_version")) is not int
            or document["schema_version"] != 1):
        raise ValueError("invalid dashboard translations")
    result = {}
    for language in ("en", "zh"):
        entries = document.get(language, {})
        if (not isinstance(entries, dict) or any(
            not isinstance(key, str) or not key.strip() or not isinstance(value, str)
            or not value.strip() for key, value in entries.items()
        )):
            raise ValueError("invalid dashboard translations")
        try:
            for key, value in entries.items():
                key.encode("utf-8")
                value.encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("invalid dashboard translations") from exc
        result[language] = entries
    return result


def dashboard_snapshot(source: Path, translations: Path | None = None) -> dict:
    """Read one view and its charts from the currently recorded evidence."""
    source = Path(source).resolve()
    view = load_dashboard(source)
    if agent_trace.enabled() and (source / agent_trace.FILENAME).is_file():
        from .agent_trace import agent_trace_report

        try:
            view["agent_trace"] = agent_trace_report(source)
        except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError):
            # A damaged optional sidecar must not prevent rendering the official results.
            pass
    if "sequential_optimization" in view or "service_optimization" in view:
        from .dashboard_service import service_dashboard_view
        from .optimization_chart import render_service

        trace = view.get("agent_trace")
        view = service_dashboard_view(view)
        if trace:
            view["agent_trace"] = trace
        view["translations"] = _translations(translations)
        temporal, view["temporal_note"] = temporal_chart(view)
        summary = view.get("sequential_optimization") or view["service_optimization"]
        return {"data": view, "chart": render_service(summary),
                "temporal": temporal}
    from .retrieval_projection import project_knowledge, public_value

    view["knowledge_trace"] = project_knowledge(source, view)
    if "story" in view:
        view["story"] = public_value(view["story"])
    if view.get("review_layout") == "profile_first":
        from inferrsi.harness.records.profile_timeline import read_profiles

        from .experiment_timing import experiment_timing
        from .profile_searches import pre_profile_searches

        view["profile_captures"], view["unavailable_profiles"] = read_profiles(source)
        retrievals = {r["context_id"]: r for r in (view.get("story") or {}).get("retrievals", [])}
        for capture in view["profile_captures"]:
            ref = capture["source"]
            ref["events_url"] = "/api/profile-events/" + ref["events_sha256"]
            capture["pre_profile_searches"] = pre_profile_searches(capture, retrievals)
        view["experiment_timing"] = experiment_timing(view, source)
    chart, chart_note = _chart(source, view)
    temporal, temporal_note = (("", "") if view.get("review_layout") == "profile_first"
                               else temporal_chart(view))
    view["chart_note"] = chart_note
    view["temporal_note"] = temporal_note
    view["translations"] = _translations(translations)
    return {"data": view, "chart": chart, "temporal": temporal}


def render_dashboard(snapshot: dict, *, live: bool = False) -> str:
    """Render a snapshot; only the local live view enables same-origin requests."""
    if "fixed_attempt" in snapshot["data"]:
        return render_attempt(snapshot["data"]["fixed_attempt"], title="fixed attempt Dashboard")
    view = {**snapshot["data"], "live": live}
    show_trace = agent_trace.enabled()
    if not show_trace:
        view.pop("agent_trace", None)
    payload = json.dumps(view, ensure_ascii=False, allow_nan=False)
    # The JSON data block cannot terminate its script element or create markup.
    payload = (payload.replace("&", "\\u0026").replace("<", "\\u003c")
               .replace(">", "\\u003e").replace("\u2028", "\\u2028")
               .replace("\u2029", "\\u2029"))
    filename = ("review_template.html" if view.get("review_layout") == "profile_first"
                else "template.html")
    template = files("inferrsi").joinpath("apps", "views", filename).read_text(
        encoding="utf-8"
    )
    if live:
        template = template.replace("img-src data:;", "img-src data:; connect-src 'self';")
    sequential = "sequential_optimization" in view or "service_optimization" in view
    chart = snapshot["chart"]
    fallback = (f'<noscript><div class="service-fallback">{chart}</div></noscript>'
                if sequential else "")
    refresh = ('<noscript><meta http-equiv="refresh" content="3"></noscript>'
               if sequential and live else "")
    replacements = {"__DASHBOARD_ROUND_DECISIONS__": files("inferrsi").joinpath(
        "apps", "views", "round_decision_view.html").read_text(encoding="utf-8"),
                    "__DASHBOARD_KNOWLEDGE__": files("inferrsi").joinpath(
        "apps", "views", "knowledge_view.html").read_text(encoding="utf-8"),
                    "__DASHBOARD_OVERVIEW__": files("inferrsi").joinpath(
                        "apps", "views", "overview_view.html").read_text(encoding="utf-8"),
                    "__DASHBOARD_AGENT_TRACE__": (files("inferrsi").joinpath(
                        "apps", "views", "agent_trace_view.html").read_text(encoding="utf-8")
                        if show_trace else ""),
                    "/*__DASHBOARD_AGENT_RENDER__*/": (
                        "renderAgentTrace(data.agent_trace, language);" if show_trace else ""),
                    "__DASHBOARD_DATA__": payload,
                    "__DASHBOARD_CHART__": "" if sequential else chart,
                    "__DASHBOARD_TEMPORAL__": snapshot.get("temporal", ""),
                    "__DASHBOARD_FALLBACK__": fallback, "__DASHBOARD_REFRESH__": refresh,
                    "__DASHBOARD_EXPERIMENTS__": files("inferrsi").joinpath(
                        "apps", "views", "experiment_view.html").read_text(encoding="utf-8")}
    return re.sub(
        r"__DASHBOARD_(?:DATA|CHART|TEMPORAL|FALLBACK|REFRESH|EXPERIMENTS|KNOWLEDGE|OVERVIEW|"
        r"AGENT_TRACE|ROUND_DECISIONS)__|/\*__DASHBOARD_AGENT_RENDER__\*/",
        lambda match: replacements[match.group()],
        template,
    )


def write_dashboard(source: Path, destination: Path | None = None,
                    translations: Path | None = None) -> Path:
    """Write one offline HTML document, excluding raw logs and environment data."""
    source = Path(source).resolve()
    document = render_dashboard(dashboard_snapshot(source, translations))
    output = Path(destination) if destination is not None else source / "dashboard.html"
    return _write_view_document(output, document, generator="InferRSI dashboard")


def write_attempt_document(view: dict, destination: Path, *, kind: str) -> Path:
    """Export the shared attempt view as the selected HTML document."""
    title = "fixed attempt Dashboard" if kind == "dashboard" else "fixed attempt report"
    return _write_view_document(
        destination, render_attempt(view, title=title), generator=f"InferRSI {title}",
    )


def _write_view_document(output: Path, document: str, *, generator: str) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError("dashboard output cannot be a symbolic link")
    if output.exists():
        if not output.is_file():
            raise ValueError("dashboard output is not a regular file")
        if output.suffix.lower() != ".html":
            raise ValueError("refusing to overwrite an existing non-dashboard file")
        with output.open("r", encoding="utf-8", errors="replace") as existing:
            if f'<meta name="generator" content="{generator}">' not in existing.read(1024):
                raise ValueError("refusing to overwrite an existing non-dashboard file")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, prefix=".dashboard-",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(document)
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return output.resolve()
