import json

import pytest

from inferrsi.apps import cli
from inferrsi.harness.indexer import find as indexer_find
from inferrsi.harness.manager import _state
from inferrsi.harness.records.knowledge_capture import read_retained
from inferrsi.knowledge import atomic_generation
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start, start_arguments, submit
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args
from tests.knowledge.test_atomic_generation import build_release, make_author_root
from tests.knowledge.test_atomic_reader import allow


@pytest.fixture
def installed_generation(tmp_path, monkeypatch):
    author = make_author_root(tmp_path)
    generation = build_release(author, tmp_path / "_atomic", permits=allow)
    monkeypatch.setattr(atomic_generation, "__file__",
                        str(tmp_path / "knowledge" / "atomic" / "generation.py"))
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)


@pytest.fixture
def find_ticket(installed_generation, session, capsys):
    def run(*argv):
        assert cli.main(list(argv)) == 0
        return json.loads(capsys.readouterr().out)

    find = ["find", "analysis-example", "--session", str(session), "--no-external",
            "--kinds", "skill", "--limit", "1"]
    issued = run(*find, "--delegate-indexer")

    def operate(action):
        return run("session", "indexer-ticket", action, "--session", str(session),
                   "--ticket", issued["ticket"])

    return run, find, issued, operate


def test_fixed_find_parity_and_lock_boundary(session, find_ticket, monkeypatch):
    run, find, issued, operate = find_ticket
    assert issued == run(*find, "--delegate-indexer")
    held = []
    prepare_find = indexer_find.prepare_find

    def observe(*args, **kwargs):
        try:
            with _state._locked(session):
                held.append(False)
        except BlockingIOError:
            held.append(True)
        return prepare_find(*args, **kwargs)

    monkeypatch.setattr(indexer_find, "prepare_find", observe)
    direct = run(*find)
    staged = operate("prepare")
    assert staged == operate("prepare")
    assert held == [True, False]
    assert staged["returned"] == len(direct["items"]) == 1
    assert len(json.loads((session / "state.json").read_bytes())["contexts"]) == 1
    committed = operate("commit")
    assert committed == operate("commit")
    observations = [read_retained(session, result["reference"]) for result in (direct, committed)]
    for capture in observations:
        for key in ("context_id", "captured_at"):
            del capture[key]
        del capture["diagnosis_binding"]["started_at"]
    assert observations[0] == observations[1]
    assert len(json.loads((session / "state.json").read_bytes())["contexts"]) == 2


@pytest.mark.parametrize("committed", [False, True], ids=["first-commit", "lost-reply"])
def test_commit_after_generation_removal(session, find_ticket, tmp_path, capsys, committed):
    _, _, _, operate = find_ticket
    prepared = operate("prepare")
    capture = session / prepared["reference"]["path"]
    if committed:
        receipt = operate("commit")
        retained = capture.read_bytes()
    before = (session / "state.json").read_bytes()
    (tmp_path / "_atomic").rename(tmp_path / "retired-generation")

    if committed:
        assert operate("commit") == receipt
        assert capture.read_bytes() == retained
    else:
        with pytest.raises(SystemExit) as refused:
            operate("commit")
        assert refused.value.code == 2
        assert "_atomic" in capsys.readouterr().err
        assert not capture.exists()
    assert (session / "state.json").read_bytes() == before


def test_interruption_after_capture_link_replays_once(session, find_ticket, monkeypatch):
    _, _, issued, operate = find_ticket
    prepared = operate("prepare")
    original = _state.atomic_write_json

    def crash(path, value):
        if path == session / "state.json":
            raise KeyboardInterrupt
        return original(path, value)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(_state, "atomic_write_json", crash)
        with pytest.raises(KeyboardInterrupt):
            operate("commit")
    assert (session / prepared["reference"]["path"]).exists()
    assert not json.loads((session / "state.json").read_bytes())["contexts"]
    assert operate("commit") == operate("commit")
    assert len(json.loads((session / "state.json").read_bytes())["contexts"]) == 1
    assert issued["context_id"] in prepared["reference"]["path"]


@pytest.mark.parametrize("fault", ["cancel", "diagnosis", "corrupt", "reserve", "epoch", "round"])
def test_invalid_or_late_delivery_only_leaves_audit(
    session, find_ticket, capsys, monkeypatch, fault,
):
    run, _, issued, operate = find_ticket
    operate("prepare")
    if fault == "cancel":
        operate("cancel")
    elif fault == "diagnosis":
        run(*diagnosis_args(session, "session"))
    elif fault == "reserve":
        state = json.loads((session / "state.json").read_bytes())
        monkeypatch.setattr(_state.time, "time", lambda: state["deadline"])
    elif fault in {"epoch", "round"}:
        path = session / "indexer-tickets" / issued["ticket"] / "request.json"
        record = json.loads(path.read_bytes())
        field = "round_number" if fault == "round" else "reference_epoch"
        record["ticket"][field] = 42
        path.write_text(json.dumps(record))
    else:
        path = session / "indexer-tickets" / issued["ticket"] / "prepared.json"
        document = json.loads(path.read_bytes())
        document["context"]["request"]["query"] = "different question"
        path.write_text(json.dumps(document))
    before = (session / "state.json").read_bytes()
    with pytest.raises(SystemExit) as failure:
        operate("commit")
    assert failure.value.code == 2 and capsys.readouterr().err
    assert before == (session / "state.json").read_bytes()
    assert (session / "indexer-tickets" / issued["ticket"] / "rejection.json").exists()


def test_cancel_during_preparation(session, find_ticket, monkeypatch, capsys):
    _, _, issued, operate = find_ticket
    original = indexer_find.prepare_find

    def cancel_while_preparing(*args, **kwargs):
        operate("cancel")  # a second lock owner while the worker is in Indexer
        return original(*args, **kwargs)

    monkeypatch.setattr(indexer_find, "prepare_find", cancel_while_preparing)
    before = (session / "state.json").read_bytes()
    for action in ("prepare", "commit"):
        with pytest.raises(SystemExit):
            operate(action)
        assert "cancelled" in capsys.readouterr().err
    assert before == (session / "state.json").read_bytes()
    assert not (session / "knowledge" / (issued["context_id"] + ".json")).exists()


def test_project_session_uses_ordinary_scoped_find(project, request, capsys):
    start(project, capsys, extra=("--knowledge", "on"))
    # The synthetic search corpus has no task-intake schema.
    request.getfixturevalue("installed_generation")
    root = project[3]
    assert cli.main(["find", "analysis-example", "--session", str(root), "--no-external",
                     "--delegate-indexer"]) == 0
    key = json.loads(capsys.readouterr().out)["ticket"]
    for action in ("prepare", "commit"):
        assert cli.main(["session", "indexer-ticket", action, "--ticket", key,
                         "--session", str(root)]) == 0
    assert len(json.loads((root / "state.json").read_bytes())["contexts"]) == 1


def test_delegated_find_without_candidate_rounds(project, request, capsys):
    root = project[3]
    guard = root.with_name("guard.json")
    guard.write_text(json.dumps({"max_rounds_without_refresh": 1}))

    def run(*args):
        assert cli.main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    run(*approved_start(start_arguments(
        project, comparison=None,
        extra=("--reference-guard", str(guard), "--rounds", "1", "--knowledge", "on"),
    )))
    run("session", "baseline", "--session", str(root))
    run(*diagnosis_args(root, "session"))
    assert submit(project, capsys, 12)[0] == 0
    request.getfixturevalue("installed_generation")
    issued = run("find", "analysis-example", "--session", str(root), "--no-external",
                 "--delegate-indexer")
    key = issued["ticket"]
    ticket = json.loads((root / "indexer-tickets" / key / "request.json").read_bytes())
    assert ticket["binding"]["round"] is None
    run("session", "indexer-ticket", "prepare", "--ticket", key, "--session", str(root))
    result = run("session", "indexer-ticket", "commit", "--ticket", key, "--session", str(root))
    assert result["status"] == "committed"
    context, = json.loads((root / "state.json").read_bytes())["contexts"]
    assert context["round"] is None


def test_project_round_advance_and_reopened_slot_reject_old_tickets(project, request, capsys):
    root = project[3]
    guard = root.with_name("guard.json")
    guard.write_text(json.dumps({"max_rounds_without_refresh": 1}))

    def run(*args):
        assert cli.main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    run(*approved_start(start_arguments(
        project, comparison=None, extra=("--reference-guard", str(guard), "--knowledge", "on"),
    )))
    run("session", "baseline", "--session", str(root))
    run(*diagnosis_args(root, "session"))
    request.getfixturevalue("installed_generation")

    def prepare():
        issued = run("find", "analysis-example", "--session", str(root), "--no-external",
                     "--delegate-indexer")
        key = issued["ticket"]
        run("session", "indexer-ticket", "prepare", "--session", str(root), "--ticket", key)
        binding = json.loads((root / "indexer-tickets" / key / "request.json").read_bytes())
        return key, binding["binding"]

    def assert_stale(key):
        state = (root / "state.json").read_bytes()
        with pytest.raises(SystemExit) as refused:
            cli.main(["session", "indexer-ticket", "commit", "--session", str(root),
                      "--ticket", key])
        assert refused.value.code == 2 and "Stale delegated Find scope" in capsys.readouterr().err
        assert (root / "state.json").read_bytes() == state

    first, initial = prepare()
    assert submit(project, capsys, 12)[0] == 0
    second, before_refresh = prepare()
    assert (initial["round"], before_refresh["round"]) == (1, 2)
    assert initial["epoch"] == before_refresh["epoch"]
    assert_stale(first)

    # The reference guard interrupts round 2. Refreshing reopens that same slot.
    assert submit(project, capsys, 14)[0] == 2
    run("session", "refresh-references", "--session", str(root), "--drift",
        "--reason", "Refresh the exhausted reference")
    run(*diagnosis_args(root, "session"))
    fresh, after_refresh = prepare()
    assert before_refresh["round"] == after_refresh["round"] == 2
    assert (before_refresh["epoch"], after_refresh["epoch"]) == (0, 1)
    assert_stale(second)
    assert run("session", "indexer-ticket", "commit", "--session", str(root),
               "--ticket", fresh)["status"] == "committed"


def test_two_queries_cannot_exchange_prepared_receipts(find_ticket, session, capsys):
    run, find, first, operate = find_ticket
    operate("prepare")
    other = run(find[0], "different question", *find[2:], "--delegate-indexer")
    assert first["ticket"] != other["ticket"]
    base = session / "indexer-tickets"
    receipt = (base / first["ticket"] / "prepared.json").read_bytes()
    (base / other["ticket"] / "prepared.json").write_bytes(receipt)
    with pytest.raises(SystemExit):
        run("session", "indexer-ticket", "commit", "--ticket", other["ticket"],
            "--session", str(session))
    assert "Invalid prepared Find" in capsys.readouterr().err
    assert not json.loads((session / "state.json").read_bytes())["contexts"]
    assert operate("commit")["returned"] == 1


def test_issue_requires_sealed_local_scope(session, capsys):
    for flags in ([], ["--no-external"]):
        with pytest.raises(SystemExit):
            cli.main(["find", "cache", "--delegate-indexer", "--session", str(session), *flags])
        assert "sealed installed generation and --no-external" in capsys.readouterr().err
    assert not (session / "indexer-tickets").exists()
