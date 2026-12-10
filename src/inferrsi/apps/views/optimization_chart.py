"""Render shared Harness optimization records without filling missing measurements."""

import json
import math
from html import escape


def render_service(summary):
    final = summary.get("stage_final", summary["final_assessment"])
    sequential = summary.get("service_lifetime", {}).get("scope") == "task_protocol"
    title = ("Sequential project optimization" if sequential
             else "Evaluation with a per-attempt service instance")
    chunks = [
        f"<header><h1>{title}</h1>",
        "<p>Independent final: " + escape(final["verdict"] if final else "Not recorded") + "</p>",
        "<p>Final prerequisite: " + escape(summary["final_block_reason"] or "satisfied") + "</p>",
        "<p>Reference epoch: "
        + str(summary["reference_epoch"])
        + "; accepted attempts: "
        + str(len(summary["accepted_attempt_ids"]))
        + "</p>",
    ]
    if "stage_id" in summary:
        chunks.append("<p>Evaluation stage: " + escape(summary["stage_id"])
                      + " · Scope: " + escape(summary["stage_scope"])
                      + " · Protocol: " + escape(summary["protocol_id"])
                      + " · Pending stage: " + escape(summary["pending_stage"] or "none")
                      + " · Remaining rounds: " + str(summary["remaining_rounds"])
                      + " · Search seconds: " + str(int(summary["remaining_search_seconds"]))
                      + "</p>")
    current_final = summary.get("stage_final_attempt_id", summary.get("current_final_attempt_id"))
    if current_final:
        chunks.insert(2, "<p>Current final attempt: " + escape(current_final) + "</p>")
    if blocked := summary.get("reference_block_reason"):
        chunks.append("<p>Reference guard blocked comparison: " + escape(blocked) + "</p>")
    chunks.append("</header>")
    for attempt in summary["attempts"]:
        execution = attempt["execution"] or {}
        profiling = attempt.get("profiling")
        profile_summary = ""
        if profiling is not None:
            profile_summary = "<p>Profiling available: no</p>"
            if profiling["available"]:
                paths = [profiling["result"], *profiling["artifacts"]]
                profile_summary = "<p>Profiling available: yes</p><ul>" + "".join(
                    "<li>" + escape(path) + "</li>" for path in paths
                ) + "</ul>"
        chunks.extend(
            [
                "<section><h2>" + escape(attempt["kind"] + ": " + attempt["attempt_id"]) + "</h2>",
                "<p>"
                + escape(attempt["assessment"]["verdict"] + ": " + attempt["assessment"]["reason"])
                + "</p>",
                ("<p>Retained revision: " + escape(attempt["revision"]) + "</p>"
                 if attempt.get("revision") else ""),
                profile_summary,
                '<div class="objective-scroll" role="region" aria-label="Objective values"'
                ' tabindex="0"><table><caption>Objective values in their declared units</caption>'
                '<thead><tr><th scope="col">Objective</th><th scope="col">Value</th>'
                '<th scope="col">Unit</th><th scope="col">Parent change</th>'
                '<th scope="col">Initial change</th></tr></thead><tbody>',
            ]
        )
        performance = attempt["assessment"].get("performance") or {}
        metrics = ({summary["selection"]["metric"]: performance} if sequential and performance
                   else performance.get("metrics", {}))
        for name, metric in metrics.items():
            chunks.append(
                "<tr>"
                + "".join(
                    "<td>" + escape(str(field)) + "</td>"
                    for field in (
                        name,
                        metric.get("value", "—"),
                        metric.get("unit", "—"),
                        metric.get("parent_change", "—"),
                        metric.get("initial_change", "—"),
                    )
                )
                + "</tr>"
            )
        chunks.append("</tbody></table></div>")
        if short_check := execution.get("short_check"):
            if path := short_check.get("receipt_path"):
                chunks.append("<p>Short check: " + escape(path) + "</p>")
        if attempt["kind"] == "final":
            if "stage_id" in attempt:
                chunks.append("<p>Stage: " + escape(attempt["stage_id"]) + " · Protocol: "
                              + escape(attempt["stage_protocol"]) + " · Epoch: "
                              + str(attempt["reference_epoch"]) + "</p>")
            chunks.append(
                "<p>Candidate " + escape(attempt["candidate_id"])
                + " · Evidence " + escape(attempt["path"] + "/observation.json") + "</p>"
            )
        chunks.append("<ul>")
        for stage in execution.get("steps", []):
            chunks.append(
                "<li>"
                + escape(stage["id"] + ": " + stage["status"] + ": " + (stage.get("reason") or ""))
                + "</li>"
            )
        chunks.append("</ul></section>")
    chunks.append(
        "<details><summary>Recorded selection, references, repairs, reminders and knowledge"
        "</summary>"
        "<pre>" + escape(json.dumps(summary, ensure_ascii=False, indent=2)) + "</pre></details>"
    )
    return "".join(chunks)


def render_result(summary: dict) -> str:
    final = summary["final_assessment"]
    verdict = final["verdict"] if final else "Not recorded"
    reason = final["reason"] if final else "Search results are not final acceptance."
    score = final["score"] if final else None
    reference = summary.get("final_reference") or {}
    fields = [f'Campaign state: {summary["state"]}', reason]
    if score is not None:
        fields.append(f'Final {summary["selection"]["metric"]}: {score:.6g}')
    if reference.get("state") == "present":
        fields.append(f'Evidence: {reference["path"]} (SHA-256 {reference["sha256"]})')
    history = []
    for row in summary.get("final_attempts", ()):
        value = f'{row["attempt_id"]} · {row["candidate_id"]} · {row["verdict"]}'
        if row["attempt_id"] == summary["current_final_attempt_id"]:
            value += " · Current result"
        if row["evidence"].get("state") == "present":
            value += f' · {row["evidence"]["path"]}'
        history.append(f"<li>{escape(value)}</li>")
    attempts = ("<h4>Independent final attempts</h4><ul>" + "".join(history) + "</ul>"
                if history else "")
    return (f'<section aria-label="Independent final result"><h3>Independent final: '
            f'{escape(verdict)}</h3>'
            + "".join(f'<p>{escape(field)}</p>' for field in fields) + attempts + '</section>')


def render_curve(summary: dict) -> str:
    curve = summary["curve"]
    if not curve or len(curve) > 1000:
        return ""
    chunks = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 560" '
              'role="img" aria-label="Optimization objective and cumulative tokens">',
              '<rect width="900" height="560" fill="white"/>']

    def panel(top, title, series):
        values = [value for _, _, points in series for value in points
                  if type(value) in (int, float) and math.isfinite(value)]
        chunks.append(f'<text x="75" y="{top}" font-size="16" fill="#24334b">'
                      f'{escape(title)}</text>')
        if not values:
            chunks.append(f'<text x="75" y="{top + 45}" fill="#64748b">Not recorded</text>')
            return
        low, high = min(values), max(values)
        scale = max(abs(low), abs(high), 1)
        lo, hi = low / scale, high / scale
        span = hi - lo or 1
        width, height = 740, 150
        chunks.append(f'<path d="M75 {top+25} V{top+25+height} H815" '
                      'fill="none" stroke="#94a3b8"/>')
        for series_index, (name, color, points) in enumerate(series):
            previous = None
            for index, value in enumerate(points):
                if type(value) not in (int, float) or not math.isfinite(value):
                    previous = None
                    continue
                x = 75 + width * index / max(1, len(curve) - 1)
                y = top + 25 + height * (1 - (value / scale - lo) / span)
                if previous:
                    chunks.append(f'<path d="M{previous[0]:.2f} {previous[1]:.2f} '
                                  f'L{x:.2f} {y:.2f}" stroke="{color}" fill="none"/>')
                chunks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}">'
                              f'<title>{escape(name)}: round {index+1}, {value:.6g}</title>'
                              '</circle>')
                previous = (x, y)
            chunks.append(f'<text x="{75 + 220 * series_index}" '
                          f'y="{top+205}" fill="{color}" font-size="12">{escape(name)}</text>')
        chunks.append(f'<text x="8" y="{top+35}" font-size="11">{high:.6g}</text>'
                      f'<text x="8" y="{top+175}" font-size="11">{low:.6g}</text>'
                      f'<text x="75" y="{top+190}" font-size="11">Round 1</text>'
                      f'<text x="745" y="{top+190}" font-size="11">Round {len(curve)}</text>')

    selection = summary["selection"]
    panel(30, f'{selection["metric"]} ({selection["direction"]})', [
        ("Candidate", "#94a3b8", [item["assessment"].get("score") for item in curve]),
        ("Best valid", "#2166ac", [item["best_score"] for item in curve]),
    ])
    panel(300, "Cumulative observed tokens", [
        ("Input + output tokens", "#27834b",
         [item["cumulative_usage"]["total_tokens"] for item in curve]),
    ])
    chunks.append('</svg>')
    return "".join(chunks)
