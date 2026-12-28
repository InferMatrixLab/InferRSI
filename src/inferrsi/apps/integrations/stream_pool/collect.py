"""Adapt explicit session paths or a local request document to the read-only collector."""

from pathlib import Path

from ....harness.manager.stream_pool.settlement import collect_settlements
from ....harness.records.service_io import read


def collect(sessions: list[Path] | None, request: Path | None) -> dict:
    if request is None:
        return collect_settlements([(root, None) for root in sessions or ()])

    doc = read(request)
    if type(doc.get("version")) is not int or doc["version"] != 1:
        raise ValueError("Expected version 1 of the collection request")
    rows = doc.get("requests")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected a nonempty list of collection requests")
    base = request.parent.resolve()
    inputs = []
    for row in rows:
        name = row.get("root")
        root = base / name if isinstance(name, str) and name.strip() else None
        inputs.append((root, row))
    return collect_settlements(inputs, classification_rule=doc.get("classification_rule"))
