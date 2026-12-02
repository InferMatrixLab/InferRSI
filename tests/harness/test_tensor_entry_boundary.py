"""CPU-only checks for local bindings and structured entry failures."""

import json
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import _device_probes as probe
from inferrsi.harness.evaluator._tensor_entry import CoverageGap, load_entry


def test_local_names_do_not_replace_runtime_stream_controls():
    calls = []
    stream = object()
    api = SimpleNamespace(Stream=None, stream=lambda value: nullcontext(value))
    source = b"""import torch
def forward(op, x):
    new_stream = x
    on_stream_enter = torch.npu.Stream()
    with torch.npu.stream(on_stream_enter):
        y = op(new_stream)
    return y
"""
    run = load_entry(source, "npu", "L1_A").bind(
        None, api, lambda value: value * 2,
        new_stream=lambda: stream, on_stream_enter=lambda: calls.append("entered"),
    )
    assert run(3) == 6
    assert calls == ["entered"]


@pytest.mark.parametrize("side", [0, 1], ids=["baseline", "candidate"])
@pytest.mark.parametrize("exception", [ZeroDivisionError, IndexError, KeyError])
def test_entry_errors_return_structured_inconclusive(tmp_path, monkeypatch, side, exception):
    adapter = tmp_path / "adapter.json"
    adapter.write_text(json.dumps({"schema_version": 1, "model": "qwen2",
                                   "graph_required": False, "entries": {"L1_A": "op.py"}}))
    manifest = {"backend": "npu", "probes": ["L1_A"], "assets": {"adapter": str(adapter)}}
    monkeypatch.setattr(probe, "missing_probe_assets", lambda *args, **kwargs: [])
    (tmp_path / "op.py").write_bytes(b"def forward(op, x):\n    return op(x)\n")
    entry = load_entry(b"def forward(op, x):\n    return op(x)\n", "npu", "L1_A")

    def fail(value):
        raise exception("untrusted entry detail")

    def entries(*args):
        for index in range(2):
            op = fail if index == side else lambda value: value
            entry.bind(None, SimpleNamespace(Stream=None), op)(3)
        pytest.fail("entry error escaped the execution boundary")

    monkeypatch.setattr(probe, "_entries", entries)
    evidence = probe.run_device_probes(
        manifest, {"required_probes": ["L1_A"]}, tmp_path, tmp_path, time.time() + 10,
    )
    assert evidence["status"] == "inconclusive"
    assert evidence["device_executed"] is False
    assert evidence["coverage_gaps"] == ["entry_execution_error:" + exception.__name__]
    assert "untrusted entry detail" not in json.dumps(evidence)


@pytest.mark.parametrize("source,value,error", [
    (b"def forward(op, x):\n    scale = 1 / 0\n    return x * scale\n", 3, "ZeroDivisionError"),
    (b"def forward(op, x):\n    return x * x.shape[-1]\n", SimpleNamespace(shape=()), "IndexError"),
])
def test_scalar_and_shape_errors_are_coverage_gaps(source, value, error):
    run = load_entry(source, "npu", "L1_A").bind(None, SimpleNamespace(Stream=None), None)
    with pytest.raises(CoverageGap, match="entry_execution_error:" + error):
        run(value)
