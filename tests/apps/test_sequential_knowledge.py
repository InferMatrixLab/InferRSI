"""Use the Read command returned by a local Find before and after a reference refresh."""

import json

import pytest

from inferrsi.apps.cli import main
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start, start_sequential_export
from tests.fixtures.diagnosis import diagnosis_args


def _run(capsys, args):
    assert main(args) == 0
    return json.loads(capsys.readouterr().out)


def _find(root, capsys):
    found = _run(capsys, [
        "find", "cache per-step masks ran out of device memory", "--session", str(root),
        "--limit", "1", "--json", "--no-external",
    ])
    hit, = found["items"]
    return hit["read_args"]


def _reject(root, capsys, args):
    before = (root / "state.json").read_bytes()
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    streams = capsys.readouterr()
    assert "Supply a Find reference from the current diagnosis and condition" in streams.err
    assert not streams.out and (root / "state.json").read_bytes() == before


@pytest.mark.parametrize("prefix", [[], ["plugin", "invoke", "session_bound"]])
def test_sequential_read_follows_current_diagnosis_and_reference(project, capsys, prefix):
    root = start_sequential_export(project, capsys)
    state_path = root / "state.json"
    args = None
    for epoch in (0, 1):
        if args is not None:
            _run(capsys, ["session", "refresh-references", "--session", str(root),
                          "--drift", "--reason", "Synthetic reference drift"])
            _run(capsys, diagnosis_args(root, "session"))
            _reject(root, capsys, args)
        args = [*prefix, *_find(root, capsys)]
        read = _run(capsys, args)
        state = json.loads(state_path.read_bytes())
        find_entry, read_entry = state["contexts"][-2:]
        assert read_entry["search_ref"] == find_entry["path"] == read["search_ref"]
        for entry in (find_entry, read_entry):
            capture = json.loads((root / entry["path"]).read_bytes())
            assert entry["reference_epoch"] == epoch
            assert capture["diagnosis_binding"]["reference_epoch"] == epoch
            assert entry["diagnosis_id"] == state["diagnoses"][-1]["id"]
            assert "stage_id" not in entry

    candidate = project[0]
    (candidate / "config.json").write_text('{"metric": 20}', encoding="utf-8")
    citation = f"{read['reference']['path']}#{read['ref']}"
    _run(capsys, ["session", "round", "--session", str(root), "--candidate", str(candidate),
                  "--hypothesis", "Change the synthetic metric", "--knowledge-ref", citation])
    reopened = _run(capsys, ["session", "status", "--session", str(root)])
    assert reopened["completed_rounds"] == 1 and reopened["best"]["score"] == 20
    attempt = json.loads(state_path.read_bytes())["attempts"][-1]
    assert attempt["knowledge_refs"] == [citation] and attempt["reference_epoch"] == 1
    assert read_entry in attempt["contexts"]


def test_same_epoch_replaced_diagnosis_requires_a_new_find(project, capsys):
    root = start_sequential_export(project, capsys)
    previous = _find(root, capsys)
    _run(capsys, diagnosis_args(root, "session"))
    _reject(root, capsys, previous)
    _run(capsys, _find(root, capsys))


@pytest.mark.parametrize("legacy_epoch", [None, 1])
def test_missing_or_wrong_registration_is_not_inferred_or_repaired(project, capsys, legacy_epoch):
    root = start_sequential_export(project, capsys)
    previous = _find(root, capsys)
    path = root / "state.json"
    state = json.loads(path.read_bytes())
    entry = state["contexts"][-1]
    if legacy_epoch is None:
        entry.pop("reference_epoch", None)
    else:
        entry["reference_epoch"] = legacy_epoch
    path.write_text(json.dumps(state), encoding="utf-8")
    _reject(root, capsys, previous)
    _run(capsys, _find(root, capsys))
    assert json.loads(path.read_bytes())["contexts"][0] == entry


def test_abba_keeps_unversioned_registrations(project, capsys):
    root = project[-1]
    start(project, capsys)
    _run(capsys, _find(root, capsys))
    find_entry, read_entry = json.loads((root / "state.json").read_bytes())["contexts"]
    assert "reference_epoch" not in find_entry and "reference_epoch" not in read_entry
