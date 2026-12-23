"""Exercise existing gates, with the original binding held fixed across substitutions."""

import hashlib
import json
import os
from io import BytesIO

import pytest

from inferrsi.apps.storage.artifact_reader import ArtifactReader
from inferrsi.benchmark import assessment
from inferrsi.benchmark.omni_http.offline import interpret_omni_report
from inferrsi.benchmark.omni_http.trial import measured_reference
from inferrsi.box import protocol
from inferrsi.harness.manager import _parallel_round
from tests.benchmark.test_benchmark_assessment import NOW
from tests.benchmark.test_benchmark_assessment import retained as retained
from tests.benchmark.test_benchmark_preparation import preparation as preparation

RAW = b'{"completed_requests":1,"latency_mean":4}'
BOUND = b'{"metrics":{"one":{"latency_mean":4}}}'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _replacements(original):
    # Same JSON value, different bytes. Also try the projection and a copied binding
    # with no diagnostic type marker. Neither grants a measurement receipt.
    equivalent = json.dumps(json.loads(original), indent=2).encode()
    assert original != equivalent
    yield equivalent
    report = interpret_omni_report(RAW)
    yield json.dumps(report.to_dict()).encode()
    yield json.dumps({"metrics": json.loads(BOUND)["metrics"], "raw_sha256": report.digest,
                      "pointer": "/latency_mean"}).encode()


def test_omni_reference_rechecks_the_bound_measurement(tmp_path):
    name = "execution/measurement-one-baseline/result.json"
    result = tmp_path / name
    result.parent.mkdir(parents=True)
    result.write_bytes(BOUND)
    observation = json.dumps({"assessment": {"evidence_files": {name: _sha(BOUND)}}}).encode()
    (tmp_path / "observation.json").write_bytes(observation)
    (tmp_path / "state.json").write_text(json.dumps({
        "initial_reference": {"attempt_id": "a", "observation": "observation.json"},
        "attempts": [{"attempt_id": "a", "observation_sha256": _sha(observation)}],
    }))
    assert measured_reference(tmp_path, ["latency_mean"]) == {"one": {"latency_mean": 4}}
    for replacement in _replacements(BOUND):
        result.write_bytes(replacement)
        before = _files(tmp_path)
        with pytest.raises(ValueError, match="Local baseline measurement changed"):
            measured_reference(tmp_path, ["latency_mean"])
        assert _files(tmp_path) == before


def _files(root):
    return {p.relative_to(root): _sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()}


def test_box_rechecks_the_source_with_the_same_command_and_identity():
    owner = protocol.Identity("box", "lease", "worker", 0, "activation")
    command = protocol.Command("source", "op", "tx", 5.0, owner, {"module": "sample"})
    known = {"sample": (protocol.source_hash(RAW.decode()), {})}

    def validate(data):
        text = data.decode()
        details = {"module": "sample", "elapsed_seconds": 1, "source": text,
                   "source_hash": protocol.source_hash(text), "bindings": {}, "patch_stack": []}
        receipt = protocol.receipt(command, owner, "ok", phase="observed", details=details)
        return protocol.validate_receipt(command, protocol.encode(receipt), {}, known, ())

    assert validate(RAW)[1] == owner
    for replacement in _replacements(RAW):
        with pytest.raises(protocol.BoxError):
            validate(replacement)
    assert known == {"sample": (protocol.source_hash(RAW.decode()), {})}


def test_validator_requires_the_captured_samples_even_for_the_same_attempt(retained):
    case = retained
    _, evidence = case["seal"]()
    samples = next(c for c in case["record"]["checks"] if c["check_id"] == "samples")
    target = samples["evidence_refs"][0]
    reader = ArtifactReader(case["config"])
    original = reader.open(target).read()
    service = assessment.AssessmentService(clock=lambda: NOW)

    def assess(artifacts):
        result = service.assess(case["prepared"], evidence, artifacts=artifacts)
        assessment.validate_assessment(result)
        return result

    class Substitute:
        def __init__(self, data):
            self.data = data

        def open(self, ref):
            return BytesIO(self.data) if ref == target else reader.open(ref)

    before = _files(case["directory"])
    assert assess(reader)["eligibility"][0]["status"] == "eligible"
    for data in _replacements(original):
        result = assess(Substitute(data))
        assert any("samples" in claim["missing_evidence"] for claim in result["claims"])
        assert result["eligibility"][0]["status"] != "eligible"
    assert _files(case["directory"]) == before


@pytest.mark.skipif(os.name == "nt", reason="POSIX descriptor-relative snapshot promotion")
def test_promotion_uses_the_measured_tree_not_repeated_values(tmp_path):
    source = tmp_path / "candidate"
    source.mkdir()
    (source / "report.json").write_bytes(RAW)
    expected = _parallel_round._tree_digest(source)
    _parallel_round._promote_snapshot(source, tmp_path / "accepted", expected)
    assert (tmp_path / "accepted/report.json").read_bytes() == RAW
    for replacement in _replacements(RAW):
        (source / "report.json").write_bytes(replacement)
        before = _files(tmp_path)
        with pytest.raises(ValueError, match="measured snapshot"):
            _parallel_round._promote_snapshot(source, tmp_path / "rejected", expected)
        assert not (tmp_path / "rejected").exists()
        assert _files(tmp_path) == before
