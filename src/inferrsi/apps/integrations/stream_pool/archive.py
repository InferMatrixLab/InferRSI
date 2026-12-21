"""Route one explicit offline JSON document to Benchmark without dereferencing its paths."""

import json
from pathlib import Path

from ....benchmark.stream_pool.archive import index_history, replay_archive


def _unique(pairs: list) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate archive JSON member")
    return obj


def archive(report: Path | None, synthetic: Path | None) -> dict:
    path = report if report is not None else synthetic
    if path is None or (report is not None and synthetic is not None):
        raise ValueError("Expected one report or synthetic log")
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular JSON file")
    try:
        document = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        return index_history(document) if report is not None else replay_archive(document)
    except RecursionError as exc:
        raise ValueError("Excessive archive nesting") from exc
