"""The operator owns the simulator. These commands only exchange files."""

import json
import socket
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.contracts.json_v1 import decode, encode
from tests.examples.test_mindie_diagnosis import output


def invoke(capsys, *args):
    assert main(["mindie", *map(str, args)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["schema_version"] == 1
    return result


def refused(capsys, *args):
    with pytest.raises(SystemExit) as exc:
        main(["mindie", *map(str, args)])
    assert exc.value.code == 2
    streams = capsys.readouterr()
    assert streams.err and not streams.out


def test_sample_from_empty_directory_is_labelled_even_on_reimport(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sample = invoke(capsys, "import", "--sample")
    campaign = Path(sample["campaign"])
    assert campaign.parent == tmp_path and campaign.is_dir()
    assert sample["provenance"] == "sample" and "sample" in sample["summary"].lower()
    assert sample["dashboard"] == ["inferrsi", "dashboard", "--input", str(campaign)]
    assert main(sample["dashboard"][1:]) == 0
    capsys.readouterr()
    assert (campaign / "dashboard.html").is_file()
    receipt, raw = [campaign / ref["path"] for ref in sample["source_refs"]]
    duplicate = invoke(capsys, "import", "--campaign", "copy",
                       "--candidate", sample["candidate_id"],
                       "--invocation", sample["invocation_id"],
                       "--receipt", receipt, "--stdout", raw)
    assert duplicate["provenance"] == "sample"
    refused(capsys, "import", "--sample", "--receipt", receipt)
    refused(capsys, "import", "--sample", "--campaign", campaign)
    refused(capsys, "import")


def test_caller_round_trip_and_rejections(tmp_path, monkeypatch, capsys):
    def reject(*args, **kwargs):
        pytest.fail("an offline action attempted to start a process or open a socket")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", reject)
    monkeypatch.setattr(socket, "socket", reject)
    start = ["request", "--candidate", "trial", "--output", "request"]
    first = invoke(capsys, *start)
    before = Path("request").read_bytes()
    assert decode(before)["invocation_id"] == first["invocation_id"]
    assert first["argv"][:3] == ["mindie", "sim", "predict"]
    refused(capsys, *start)
    assert Path("request").read_bytes() == before
    refused(capsys, "request", "--candidate", "../bad", "--output", "bad")
    assert not Path("bad").exists()
    expected = ["--candidate", "trial", "--invocation", first["invocation_id"]]
    raw = json.dumps(output(), indent=1).encode() + b"\r\n"
    Path("raw").write_bytes(raw)
    bind = ["bind", *expected, "--request", "request", "--stdout", "raw", "--returncode", "0",
            "--output", "receipt"]
    wrong = decode(before)
    wrong["argv"][wrong["argv"].index("--tp") + 1] = "8"
    Path("request").write_bytes(encode(wrong))
    refused(capsys, *bind)
    assert not Path("receipt").exists()
    Path("request").write_bytes(before)
    bound = invoke(capsys, *bind)
    receipt = Path("receipt").read_bytes()
    assert bound["op_id"] == output()["op_id"]
    assert decode(receipt)["receipt"]["request_sha256"] == sha256(before).hexdigest()
    refused(capsys, *bind)
    assert Path("receipt").read_bytes() == receipt

    publish = ["import", *expected, "--receipt", "receipt", "--stdout", "raw"]
    for index, invalid in ((2, "other"), (4, "0" * 32)):
        args = publish.copy()
        args[index] = invalid
        refused(capsys, *args, "--campaign", "bad")
        assert not Path("bad").exists()
    Path("raw").write_bytes(raw.rstrip())
    refused(capsys, *publish, "--campaign", "bad")
    assert not Path("bad").exists()
    Path("raw").write_bytes(raw)
    result = invoke(capsys, *publish)
    assert result["provenance"] == "caller-supplied"
    for ref, data in zip(result["source_refs"], (receipt, raw), strict=True):
        assert (Path(result["campaign"]) / ref["path"]).read_bytes() == data
        assert ref["sha256"] == sha256(data).hexdigest()
    refused(capsys, *publish)


@pytest.mark.parametrize("raw", [b"", b"not json", json.dumps(output()).encode()])
def test_failed_caller_keeps_actual_exit_and_exact_bytes_without_diagnosis(
    tmp_path, monkeypatch, capsys, raw,
):
    monkeypatch.chdir(tmp_path)
    first = invoke(capsys, "request", "--candidate", "trial", "--output", "request")
    Path("raw").write_bytes(raw)
    expected = ["--candidate", "trial", "--invocation", first["invocation_id"]]
    invoke(capsys, "bind", *expected, "--request", "request", "--stdout", "raw",
           "--returncode", "17", "--output", "receipt")
    receipt = decode(Path("receipt").read_bytes())["receipt"]
    assert receipt["returncode"] == 17 and receipt["stdout_sha256"] == sha256(raw).hexdigest()
    refused(capsys, "import", *expected, "--receipt", "receipt", "--stdout", "raw",
            "--campaign", "bad")
    assert not Path("bad").exists()


def test_compatibility_launcher_publishes_identical_files(tmp_path, capsys, monkeypatch):
    from tools.experiments import mindie_diagnosis as legacy

    monkeypatch.chdir(tmp_path)
    request = legacy.begin("same", legacy.VERSION, legacy.REVISION, legacy.COMMAND)
    invocation = decode(request)["invocation_id"]
    raw = json.dumps(output()).encode()
    Path("raw").write_bytes(raw)
    Path("receipt").write_bytes(legacy.finish(request, 0, raw))
    common = ["--candidate", "same", "--invocation", invocation, "--stdout", "raw"]
    monkeypatch.setattr(sys, "argv", ["legacy", "old", *common, "--capture", "receipt"])
    legacy.main()
    invoke(capsys, "import", *common, "--campaign", "new", "--receipt", "receipt")
    paths = [entry.relative_to("old") for entry in Path("old").rglob("*") if entry.is_file()]
    assert len(paths) == 5
    assert {path: (Path("old") / path).read_bytes() for path in paths} == {
        entry.relative_to("new"): entry.read_bytes()
        for entry in Path("new").rglob("*") if entry.is_file()
    }
    Path("raw").write_bytes(raw + b" ")
    monkeypatch.setattr(sys, "argv", ["legacy", "bad", *common, "--capture", "receipt"])
    with pytest.raises(SystemExit) as exc:
        legacy.main()
    assert exc.value.code == 2
    refused(capsys, "import", *common, "--campaign", "bad", "--receipt", "receipt")
    assert not Path("bad").exists()
