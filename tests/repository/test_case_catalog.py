"""The case index discovers local declarations. Score projection reads only named data."""
import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from tools.evidence.case_catalog import catalog, inkling

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def inkling_case():
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "trace"], cwd=ROOT,
    ).decode().split("\0")
    cases = catalog(ROOT, tracked)
    assert [c["path"] for c in cases] == sorted({
        p.rsplit("/", 1)[0] for p in tracked if p.count("/") == 2 and p.endswith("/case.json")
    })
    for case in cases:
        assert case["files"] == sum(p.startswith(case["path"] + "/") for p in tracked)
    return next(c for c in cases if c["case_id"] == "inkling2_mini_mlx")


def test_inkling_candidate_and_split_identity(inkling_case):
    view = inkling(ROOT, inkling_case)
    assert view["verification"] == "exploratory" and view["verdict"] is None
    assert view["controls"] == []
    assert view["exclusion_reasons"] == ["exploratory_only", "split_not_independent"]
    rows = view["attempts"]
    assert len(rows) == len({r["ref"] for r in rows}) == 28
    assert Counter(r["phase"] for r in rows) == {"evolve": 16, "holdout": 12}
    assert len({r["candidate_id"] for r in rows}) == 16
    for row in rows:
        name = f"rounds/r{row['round']}/score-{row['phase']}.json"
        assert row["ref"] == f"{name}#/cands/{row['candidate_id']}"
        raw = json.loads((ROOT / view["root"] / name).read_bytes())["cands"][row["candidate_id"]]
        assert row["metrics"] == [{"name": "decode", "value": raw["dec_med"], "unit": "tok/s"}]
        assert row["declared_label"] == raw["verdict"] and row["quality_verdict"] is None
        assert row["status"] == "recorded" and "doc" not in row and "speedup" not in row


def test_inkling_ignores_unreviewed_fields_and_unavailable_metrics(tmp_path, inkling_case):
    directory = tmp_path / inkling_case["path"]
    for name in inkling_case["artifacts"]:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "prompt": "private", "cands": {
                "a": {"doc": "private", "err": "private", "verdict": "private"},
                "b": {"dec_med": True}, "c": {"dec_med": float("inf")}, "d": {"dec_med": "12"},
            },
        }), encoding="utf-8")
    result = inkling(tmp_path, inkling_case)
    assert "private" not in json.dumps(result)
    assert all(row["metrics"] == [] for row in result["attempts"])
    for name in ("rounds/r1/score-holdout.json", "route/mlx-chat.jsonl", "rsi_mlx.py"):
        changed = {**inkling_case, "artifacts": [name, *inkling_case["artifacts"][1:]]}
        with pytest.raises(ValueError):
            inkling(tmp_path, changed)


@pytest.fixture
def example(tmp_path):
    directory = tmp_path / "trace/demo"
    directory.mkdir(parents=True)
    (directory / "start.py").write_text("raise AssertionError()", encoding="utf-8")
    (directory / "data").mkdir()
    (directory / "data/score.json").write_text("{}", encoding="utf-8")
    doc = dict(schema_version=1, case_id="demo", name="Demo", kind="example",
               entrypoint="start.py", artifacts=["data/score.json"])
    manifest = directory / "case.json"
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    tracked = ["trace/demo/" + name for name in ("case.json", "start.py", "data/score.json")]
    return manifest, doc, tracked


def test_archived_files_are_not_case_declarations(tmp_path, example):
    _, doc, tracked = example
    archived = ["trace/evidence/test/plan/case.json", "trace/evidence/records/README.md"]
    assert catalog(tmp_path, tracked + archived) == [{**doc, "files": 3, "path": "trace/demo"}]


@pytest.mark.parametrize("bad", [
    {"extra": "private"}, {"case_id": "another"}, {"schema_version": True},
    {"name": ""}, {"kind": "unknown"}, {"entrypoint": "/absolute"},
    {"artifacts": ["../outside"]}, {"artifacts": ["data/score.json", "data/score.json"]},
    {"artifacts": ["start.py"]}, {"artifacts": ["data\\score.json"]}, {"artifacts": "text"},
])
def test_reject_invalid_declarations(tmp_path, example, bad):
    path, doc, tracked = example
    path.write_text(json.dumps({**doc, **bad}), encoding="utf-8")
    with pytest.raises(ValueError):
        catalog(tmp_path, tracked)


def test_require_tracked_local_sources_and_unique_keys(tmp_path, example):
    path, doc, tracked = example
    assert catalog(tmp_path, tracked) == [{**doc, "files": 3, "path": "trace/demo"}]
    for name in tracked:
        with pytest.raises(ValueError):
            catalog(tmp_path, [p for p in tracked if p != name])
    path.write_text('{"kind":"example",' + json.dumps(doc)[1:], encoding="utf-8")
    with pytest.raises(ValueError):
        catalog(tmp_path, tracked)


@pytest.mark.parametrize("name", [
    "trace", "trace/demo", "trace/demo/case.json", "trace/demo/start.py",
    "trace/demo/data", "trace/demo/data/score.json",
])
def test_refuse_symlinks_at_each_level(tmp_path, example, name):
    path = tmp_path / name
    target = path.rename(tmp_path / "redirect")
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(ValueError):
        catalog(tmp_path, example[2])
