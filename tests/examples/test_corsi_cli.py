"""Installed public contract, including the base-only consumer."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

import inferrsi
from inferrsi.apps.cli import main
from inferrsi.apps.integrations.corsi import cpu, evaluator, installation
from inferrsi.contracts.json_v1 import decode, encode


def _files(state):
    return {p.relative_to(state): (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest())
            for p in state.rglob("*") if p.is_file()}


def _invoke(cwd, *arguments, code=0):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-E", "-s", "-m", "inferrsi", "corsi", *arguments],
        capture_output=True, cwd=cwd, env=env, timeout=120,
    )
    assert result.returncode == code, result.stderr
    return json.loads(result.stdout)


def test_preflight_fails_before_creating_state(tmp_path, monkeypatch, capsys):
    answer = tmp_path / "answer"
    answer.write_bytes(b"2921\n")
    state = tmp_path / "fresh"

    def missing():
        raise ImportError("corsi missing")

    monkeypatch.setattr(installation, "check", missing)
    argv = ["corsi", "evaluate", "--state", str(state),
            "--answer", str(answer), "--context", "trial"]
    assert main(argv) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "not_run"
    assert "pip check" in captured.err and not state.exists()
    state.mkdir()
    assert main(argv) == 4
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "unconfirmed"
    assert "expected.json" in captured.err and not list(state.iterdir())
    assert "pip check" not in captured.err


def test_invalid_input_does_not_reclassify_existing_state(tmp_path, capsys):
    state = tmp_path / "state"
    state.mkdir()
    missing = str(tmp_path / "missing")
    valid = tmp_path / "input"
    valid.write_bytes(encode({}))
    for action, status, flags, message in (
        ("evaluate", "not_run", ["--answer", missing, "--context", "trial"], "missing"),
        ("evaluate", "not_run", ["--answer", str(valid), "--context", " "], "nonempty"),
        ("verify", "rejected", ["--expected", missing, "--receipt", str(valid)], "missing"),
        ("verify", "rejected", ["--expected", str(valid), "--receipt", missing], "missing"),
    ):
        assert main(["corsi", action, "--state", str(state), *flags]) == 2
        captured = capsys.readouterr()
        result = json.loads(captured.out)
        assert result["status"] == status and "score" not in result
        assert message in captured.err and "pip check" not in captured.err
        assert not list(state.iterdir())


def test_base_only_consumer_checks_original_store(tmp_path, monkeypatch, capsys):
    answer = b"2921\n"
    state = tmp_path / "state"
    state.mkdir()
    expected = tmp_path / "independent.json"
    receipt = tmp_path / "original.json"
    identity = {**evaluator.TASK, "snapshot_id": "snapshot", "context": "trial"}
    frozen = {"schema_version": 1, **identity, "candidate_sha256": sha256(answer).hexdigest()}
    cpu.save(expected, frozen)
    cpu.save(state / "expected.json", frozen)
    out = cpu.evaluate(state / "host", identity, answer, timeout=120, resume=False)["output"]
    cpu.save(receipt, out)
    cpu.save(state / "receipt.json", out)
    before = _files(state)
    monkeypatch.setattr(installation, "check", lambda: pytest.fail("optional package preflight"))
    monkeypatch.setattr(cpu, "invoke", lambda *_: pytest.fail("unexpected publication"))
    monkeypatch.chdir(tmp_path)
    argv = ["corsi", "verify", "--state", str(state), "--expected", str(expected),
            "--receipt", str(receipt)]
    assert main(argv) == 0
    data = json.loads(capsys.readouterr().out)
    assert data == {"schema_version": 1, "status": "verified", "output": out}
    for path, original, key, change in (
        (expected, frozen, "context", "other"),
        (expected, frozen, "schema_version", True),
        (expected, frozen, "candidate_sha256", "0" * 64),
        (receipt, out, "namespace", "wrong"),
        (receipt, out, "record_ref", {}),
        (receipt, out, "assessment_ref", {}),
        (receipt, out, "prepared_ref", {}),
        (receipt, out, "request_digest", "0" * 64),
        (receipt, out, "repetition", False),
        (receipt, out, "schema_version", 2),
        (receipt, out, "schema_version", None),
        (receipt, out, "process_outcome", None),
    ):
        changed = dict(original)
        if change is None:
            del changed[key]
        else:
            changed[key] = change
        path.write_bytes(encode(changed))
        assert main(argv) == 2
        rejected = json.loads(capsys.readouterr().out)
        assert rejected["status"] == "rejected" and "score" not in rejected
        path.write_bytes(encode(original))
    assert _files(state) == before
    (tmp_path / "answer").write_bytes(answer)
    assert main(["corsi", "evaluate", "--state", str(state),
                 "--answer", "answer", "--context", "other"]) == 4
    retained = json.loads(capsys.readouterr().out)
    assert "score" not in retained
    for key in ("attempt_id", "prepared_ref", "record_ref", "assessment_ref", "request_digest"):
        assert retained[key] == out[key]
    assert _files(state) == before


@pytest.mark.skipif(os.environ.get("RUN_CORSI") != "1", reason="optional CO-RSI installation")
def test_lost_stdout_cross_process_verify_and_recovery(tmp_path):
    state = tmp_path / "state"
    producer = tmp_path / "producer"
    consumer = tmp_path / "consumer"
    producer.mkdir()
    consumer.mkdir()
    answer = producer / "answer"
    answer.write_bytes(b"2921\n")
    cmd = ["evaluate", "--state", str(state), "--answer", "answer", "--context", "one"]
    dropped = _invoke(producer, *cmd)
    assert dropped["score"] == 1 and dropped["stages"] == ["execute", "grade"]
    runtime = dropped["runtime"]
    assert runtime["inferrsi"]["module"] == str(Path(inferrsi.__file__).resolve())
    assert runtime["inferrsi"]["version"] == inferrsi.__version__
    assert runtime["corsi"]["revision"] == installation.REVISION
    del dropped
    before = _files(state)
    expected = state / "expected.json"
    receipt = state / "receipt.json"
    verified = _invoke(consumer, "verify", "--state", str(state),
                       "--expected", str(expected), "--receipt", str(receipt))
    original = decode(receipt.read_bytes())
    assert verified["output"] == original and "score" not in verified
    assert _files(state) == before
    recovered = _invoke(producer, *cmd)
    assert recovered["output"] == original and recovered["score"] == 1
    answer.write_bytes(b"0\n")
    refused = _invoke(producer, *cmd, code=4)
    assert refused["status"] == "unconfirmed" and "score" not in refused
    assert refused["attempt_id"] == original["attempt_id"]
    assert refused["record_ref"] == original["record_ref"]


@pytest.mark.skipif(os.environ.get("RUN_CORSI") != "1", reason="optional CO-RSI installation")
def test_installed_origin_and_release_checked_before_state(tmp_path, monkeypatch, capsys):
    import corsi

    state = tmp_path / "fresh"
    answer = tmp_path / "answer"
    answer.write_bytes(b"2921\n")
    cmd = ["corsi", "evaluate", "--state", str(state),
           "--answer", str(answer), "--context", "new"]
    runtime = installation.check()
    assert runtime["corsi"]["module"] == str(Path(corsi.__file__).resolve())

    def rejected():
        assert main(cmd) == 2
        captured = capsys.readouterr()
        assert json.loads(captured.out)["status"] == "not_run"
        assert "pip check" in captured.err and not state.exists()

    with monkeypatch.context() as patch:
        patch.setattr(installation.platform, "machine", lambda: "unsupported")
        rejected()
    with monkeypatch.context() as patch:
        patch.setattr(installation, "PAYLOAD", "0" * 64)
        rejected()
    with monkeypatch.context() as patch:
        patch.setattr(inferrsi, "__version__", "0+unexpected")
        rejected()
    with monkeypatch.context() as patch:
        patch.setattr(corsi, "__file__", str(tmp_path / "__init__.py"))
        rejected()
