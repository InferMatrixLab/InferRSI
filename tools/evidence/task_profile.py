"""Load a reviewed file for the checkout exporter using the installed view contract."""
import sys
from pathlib import Path

from .evidence_archives import parse_json
from .optimization_records import regular

# Keep the checkout command usable before installing InferRSI.
src = str(Path(__file__).resolve().parents[2] / "src")
if src not in sys.path:
    sys.path.insert(0, src)

from inferrsi.apps.views.task_profile import project  # noqa: E402


def read_profile(path):
    with regular(path).open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("Profile exceeds 4 MiB")
    return project(parse_json(raw))
