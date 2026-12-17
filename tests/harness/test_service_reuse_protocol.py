"""Exercise the standalone synthetic client without racing two processes."""

import builtins
import errno
import io
import json
import runpy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

PROTOCOL = Path(__file__).parents[1] / "fixtures/service_reuse_protocol.py"
ENDPOINT = '{"endpoint":"http://127.0.0.1:8080"}'


@pytest.mark.parametrize(("phase", "platform", "reads", "error"), [
    ("ready", "nt", [PermissionError(errno.EACCES, "busy"), ENDPOINT], None),
    ("ready", "posix", [FileNotFoundError(), ENDPOINT], None),
    ("ready", "nt", [PermissionError(errno.EACCES, "busy"),
                     PermissionError(errno.EACCES, "still busy")], PermissionError),
    ("ready", "nt", [FileNotFoundError(), FileNotFoundError()], FileNotFoundError),
    ("ready", "nt", [FileNotFoundError(), PermissionError(errno.EACCES, "late")], PermissionError),
    ("ready", "nt", [PermissionError(errno.EACCES, "late"), FileNotFoundError()],
     FileNotFoundError),
    ("ready", "posix", [PermissionError(errno.EACCES, "denied")], PermissionError),
    ("ready", "nt", [PermissionError(errno.EPERM, "denied")], PermissionError),
    ("stop", "nt", [PermissionError(errno.EACCES, "denied")], PermissionError),
    ("measure", "nt", [FileNotFoundError()], FileNotFoundError),
    ("ready", "nt", ["{"], json.JSONDecodeError),
    ("ready", "nt", ['{"endpoint":"invalid"}'], ValueError),
    ("ready", "nt", [ENDPOINT], PermissionError),
])
def test_receipt_read_retries_only_before_ready(tmp_path, phase, platform, reads, error):
    receipt, sleep, client = Mock(), Mock(), Mock()
    receipt.read_text.side_effect = reads
    reaches_http = reads[-1] == ENDPOINT
    if reaches_http and error:
        client.request.side_effect = PermissionError(errno.EACCES, "HTTP request")
    with pytest.raises(error) if error else nullcontext() as caught:
        run_client(tmp_path, phase, platform, receipt, sleep, client)
    if isinstance(reads[-1], OSError):
        assert caught.value is reads[-1]
    assert receipt.read_text.call_count == len(reads)
    assert sleep.call_args_list == [call(pytest.approx(0.01))] * (len(reads) - 1)
    assert client.request.call_args_list == ([call("GET", "/ready")] if reaches_http else [])


@pytest.mark.parametrize(("error", "failed_at", "woke_at"), [
    (PermissionError(errno.EACCES, "busy"), 4.99, 5),
    (PermissionError(errno.EACCES, "busy"), 4.99, 5.01),
    (FileNotFoundError(), 4.995, 5),
])
def test_ready_does_not_retry_at_or_after_deadline(tmp_path, error, failed_at, woke_at):
    receipt, sleep, client = Mock(), Mock(), Mock()
    receipt.read_text.side_effect = [error, ENDPOINT]
    with pytest.raises(type(error)) as caught:
        run_client(tmp_path, "ready", "nt", receipt, sleep, client, failed_at, woke_at)
    assert caught.value is error
    sleep.assert_called_once_with(pytest.approx(5 - failed_at))
    receipt.read_text.assert_called_once_with()
    client.request.assert_not_called()


def run_client(tmp_path, phase, platform, receipt, sleep, client, failed_at=4.98, woke_at=4.99):
    def monotonic():
        if not receipt.read_text.called:
            return 0
        if receipt.read_text.call_count > 1:
            return 5
        return woke_at if sleep.called else failed_at

    request = tmp_path / "request.json"
    request.write_text("{}")
    (tmp_path / "engine.py").write_text("CONFIG = {}")
    response = io.BytesIO(b"{}")
    response.status = 200
    client.getresponse.return_value = response
    argv = [str(PROTOCOL), phase, str(tmp_path), "service.json", str(tmp_path / "result.json")]

    modules = {
        "os": SimpleNamespace(name=platform, environ={"INFERRSI_ATTEMPT_REQUEST": str(request)}),
        "sys": SimpleNamespace(argv=argv),
        "time": SimpleNamespace(monotonic=monotonic, sleep=sleep),
        "pathlib": SimpleNamespace(Path=lambda p: receipt if p == "service.json" else Path(p)),
        "http.client": SimpleNamespace(HTTPConnection=Mock(return_value=client)),
    }

    def local_import(name, *args):
        return modules[name] if name in modules else __import__(name, *args)

    scope = {"__builtins__": {**vars(builtins), "__import__": local_import}}
    runpy.run_path(str(PROTOCOL), init_globals=scope)
