"""Exercise real audited source bytes and complete metadata without importing VBench."""

import hashlib
import zipfile
from pathlib import Path

import pytest

from inferrsi.benchmark.artifacts import sha256
from inferrsi.benchmark.validators import vbench
from inferrsi.benchmark.validators import vbench_sequential as seq

REFERENCE = Path(__file__).parents[1] / "fixtures/vbench-classic-source"


def pinned_checkout(tmp_path, *, crlf):
    manifest = vbench.read(REFERENCE / "manifest.json")
    archive = REFERENCE / "reference.zip"
    assert sha256(archive) == manifest["archive_sha256"]
    with zipfile.ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == set(manifest["files"])
        for name, expected in manifest["files"].items():
            data = bundle.read(name)
            assert hashlib.sha256(data).hexdigest() == expected["sha256"]
            blob = b"blob " + str(len(data)).encode() + b"\0" + data
            blob_sha = hashlib.sha1(blob, usedforsecurity=False).hexdigest()
            assert blob_sha == expected["git_blob_sha1"]
            relative = Path(name)
            assert not relative.is_absolute() and ".." not in relative.parts
            output = tmp_path / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            if crlf and name.startswith("vbench/") and name.endswith(".py"):
                data = data.replace(b"\n", b"\r\n")
            output.write_bytes(data)
            if name.endswith(".py"):
                assert seq.source_hash(output) == expected["normalized_sha256"]
    return tmp_path


def complete_plan(upstream):
    return vbench.make_plan(
        vbench.read(upstream / "vbench/VBench_full_info.json"),
        vbench.normalization((upstream / "scripts/constant.py").read_text(encoding="utf-8")),
        prompt_count=944, selection_seed=0, max_loss_pct=1,
        generation={"layout": "metadata inspection only"},
        media_contract={"width": 8, "height": 8, "frames": 16, "fps": "8/1"},
        provenance={"purpose": "read-only pinned-source qualification test"})


@pytest.mark.parametrize("crlf", [False, True])
def test_pinned_real_source_enables_the_complete_metadata_sampling_path(tmp_path, crlf):
    upstream = pinned_checkout(tmp_path, crlf=crlf)
    plan = complete_plan(upstream)
    seq.configure(plan, upstream, risk_pct=1, batch_size=16)
    assert plan["sequential"]["bounded_dimensions"] == sorted(seq.COUNT_SOURCES)
    exact, mandatory, eligible = seq.layout(plan)
    assert len(exact) == 12
    assert len(mandatory) == 683
    assert len(eligible) == 261
    assert len(plan["requests"]) == len(set(mandatory + eligible)) == 944


def test_modified_shared_loader_keeps_the_exact_only_fallback(tmp_path):
    upstream = pinned_checkout(tmp_path, crlf=False)
    loader = upstream / "vbench/utils.py"
    loader.write_bytes(loader.read_bytes() + b"\n")
    plan = complete_plan(upstream)
    seq.configure(plan, upstream, risk_pct=1, batch_size=16)
    assert plan["sequential"]["bounded_dimensions"] == []
    _, mandatory, eligible = seq.layout(plan)
    assert len(mandatory) == 944 and eligible == []
