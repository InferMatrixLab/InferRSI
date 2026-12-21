"""Render the same offline search view in the installed app and checkout."""
import json
from importlib.resources import files


def render_trace(data):
    """Return canonical JSON and the same snapshot embedded in the packaged viewer."""
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    assets = files("inferrsi").joinpath("apps", "views")
    template = assets.joinpath("trace_dashboard.html").read_text(encoding="utf-8")
    search = assets.joinpath("search_path.html").read_text(encoding="utf-8")
    template = template.replace("<!--SEARCH_PATH_VIEW-->", search)
    return payload, template.replace("<!--TRACE_DATA-->", payload.replace("<", r"\u003c"))
