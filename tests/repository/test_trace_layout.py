"""Keep each checkout case self-contained and separate from its recorded outputs."""

import re
from pathlib import Path

from tools.evidence.evidence_archives import parse_json, safe_name
from tools.evidence.optimization_records import regular

TRACE = Path(__file__).resolve().parents[2] / "trace"


def _case_file(directory, name):
    target = directory / safe_name(name)
    for parent in target.relative_to(directory).parents:
        regular(directory / parent, directory=True)
    assert target.resolve().is_relative_to(directory.resolve())
    return regular(target)


def test_each_trace_directory_owns_one_manifest_and_local_files():
    assert not (TRACE / "__init__.py").exists()
    cases = {p for p in TRACE.iterdir() if p.is_dir() and p.name not in {"__pycache__", "evidence"}}
    assert cases and not (TRACE / "evidence/case.json").exists()
    manifests = {p for case in cases for p in case.rglob("case.json")}
    assert manifests == {p / "case.json" for p in cases}
    ids = set()
    for directory in cases:
        doc = parse_json(_case_file(directory, "case.json").read_bytes())
        assert set(doc) == {"schema_version", "case_id", "name", "kind", "entrypoint", "artifacts"}
        assert type(doc["schema_version"]) is int and doc["schema_version"] == 1
        assert doc["case_id"] == directory.name
        assert re.fullmatch(r"[a-z0-9][a-z0-9_-]*", doc["case_id"])
        assert doc["case_id"] not in ids
        ids.add(doc["case_id"])
        assert isinstance(doc["name"], str) and doc["name"].strip() and doc["name"].isprintable()
        assert doc["kind"] in {"protocol", "example", "diagnostic", "exploratory"}
        assert isinstance(doc["artifacts"], list)
        files = ["case.json", doc["entrypoint"], *doc["artifacts"]]
        assert len({_case_file(directory, name) for name in files}) == len(files)


def test_inkling_records_only_the_seven_existing_score_summaries():
    directory = TRACE / "inkling2_mini_mlx"
    doc = parse_json((directory / "case.json").read_bytes())
    assert doc["kind"] == "exploratory"
    assert set(doc["artifacts"]) == {
        f"rounds/r{n}/score-{split}.json"
        for n in range(1, 5) for split in ("evolve", "holdout")
        if (n, split) != (1, "holdout")
    }
