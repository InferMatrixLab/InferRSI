import gzip
import hashlib
import io
import json
import tarfile
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from inferrsi.harness.analyzer import profile_diagnostics as analyzer_profiles
from inferrsi.harness.analyzer import replay_profile
from inferrsi.harness.evaluator import MIN_PAIRS, explain
from inferrsi.harness.evaluator.profile_diagnostics import DiagnosticCapture, compare_diagnostics
from inferrsi.harness.profiler import decode_profile, project, summarize
from inferrsi.harness.profiler.decoders import decode_bytes
from inferrsi.harness.records import ProfileReceipt, retain_profile

_FIXTURES = Path(__file__).parents[1] / "fixtures/profile"
_RAW = (_FIXTURES / "single-trace.json").read_bytes()
_MECHANISM = {
    "mechanism": "shorter stage",
    "expect": [{"region": "stage", "direction": "decrease"}],
}


def _receipt(raw, version, revision="base", rep=0):
    ident = f"{revision}-{rep}"
    return ProfileReceipt(
        f"capture-{ident}",
        f"attempt-{ident}",
        "service",
        revision,
        "latency",
        "us",
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:01Z",
        "2026-01-01T00:00:02Z",
        hashlib.sha256(raw).hexdigest(),
        version,
    )


@pytest.mark.parametrize("compressed", [False, True])
def test_versioned_offline_bytes_and_legacy_overview(tmp_path, compressed):
    raw = gzip.compress(_RAW) if compressed else _RAW
    path = tmp_path / "source"
    path.write_bytes(raw)
    receipt = _receipt(raw, "kineto-summary-v1")
    retain_profile(tmp_path, path, receipt, decode=decode_profile)
    legacy = _receipt(raw, "chrome-trace-gzip-v1" if compressed else "chrome-trace-json-v1", "old")
    retain_profile(tmp_path, path, legacy)
    path.unlink()

    actual = replay_profile(tmp_path, receipt)
    assert (json.dumps(actual, sort_keys=True, indent=2) + "\n").encode() == (
        _FIXTURES / "kineto-summary-v1.json"
    ).read_bytes()
    old = json.dumps(replay_profile(tmp_path, legacy), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(old.encode()).hexdigest() == (
        "71d3be6d78b1ecc05d01ccacc868c4d482c64cef34f7ef45da1a9eb34fb7491f"
    )


@pytest.mark.parametrize(
    "raw",
    [
        gzip.compress(_RAW)[:-4],
        _RAW[:-2],
        b"[]",
        b"not a trace",
        _RAW.replace(b'"rank": 0', b'"rank": NaN'),
        b'{"traceEvents":[],"traceEvents":[]}',
    ],
    ids=["truncated-gzip", "truncated-json", "array", "text", "nan", "duplicate-key"],
)
def test_bad_kineto_bytes_do_not_publish_any_artifact(tmp_path, raw):
    path = tmp_path / "source"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        retain_profile(tmp_path, path, _receipt(raw, "kineto-summary-v1"), decode=decode_profile)
    assert list(tmp_path.iterdir()) == [path]


def test_crossing_ranges_and_separate_processes_limit_coverage():
    events = json.loads(_RAW)["traceEvents"]
    stage = events[1]
    events.extend(
        [
            dict(stage, name="cross", ts=28, dur=5),
            dict(events[3], pid=11),
            dict(events[7], ts=40, pid=1),
        ]
    )
    result = summarize(json.dumps(events).encode())
    assert len(result["devices"]) == 2
    assert [d["idle_gap_count"] for d in result["devices"]] == [1, 0]
    assert all(d["idle_with_host_preparation_us"] is None for d in result["devices"])
    with pytest.raises(ValueError, match="incomplete"):
        project(result, ["stage"])


def test_projection_rejects_ambiguous_or_missing_scope_and_omits_partial_counters():
    events = json.loads(_RAW)["traceEvents"]
    events.append(dict(events[1], tid=3))
    copy = next(e for e in events if e.get("cat") == "gpu_memcpy")
    events.append(dict(copy, ts=30, args={}))
    summary = summarize(json.dumps(events).encode())
    for name in ("stage", "absent"):
        with pytest.raises(ValueError, match="missing or ambiguous"):
            project(summary, [name])
    assert project(summary, ["stage.prepare"]) == {
        "breakdown": {"stage.prepare": 10},
        "counters": {"kernel_launches": 1, "synchronizations": 0},
    }


def test_summary_bounds_and_deterministic_order():
    events = [
        dict(ph="X", cat="cpu_op", name=f"op-{i}", pid=1, tid=1, ts=i, dur=1) for i in range(200)
    ]
    events += [dict(e, cat="user_annotation") for e in events]
    summary = summarize(json.dumps(events).encode())
    assert len(summary["operators"]) == 32
    assert summary["coverage"]["omitted_operator_groups"] == 168
    assert len(summary["scopes"]) == 128
    assert summarize(json.dumps(events[::-1]).encode()) == summary
    with pytest.raises(ValueError, match="incomplete"):
        project(summary, ["op-0"])


def test_legacy_comparison_imports_use_analyzer():
    assert DiagnosticCapture is analyzer_profiles.DiagnosticCapture
    assert compare_diagnostics is analyzer_profiles.compare_diagnostics


def _captures(
    root, revision, duration, *, category="user_annotation", nested=False, archive=False,
    other_scopes=(),
):
    result = []
    for rep in range(MIN_PAIRS):
        event = dict(ph="X", cat=category, name="stage", pid=1, tid=1, ts=20 * rep, dur=duration)
        events = [event]
        if nested:
            events.append(dict(event, name="parent", dur=duration + 1))
        start = event["ts"] + duration + 10
        for name, elapsed in other_scopes:
            events.append(dict(event, name=name, ts=start, dur=elapsed))
            start += elapsed
        raw = json.dumps({"traceEvents": events, "distributedInfo": {"rank": 0}}).encode()
        version = "kineto-summary-v1"
        member = None
        if archive:
            from inferrsi.harness.profiler.capture import collect_traces

            directory = root / "workers"
            directory.mkdir(exist_ok=True)
            member = "worker-a.json"
            (directory / member).write_bytes(raw)
            other = json.loads(raw)
            other["traceEvents"][0]["dur"] += 5
            (directory / "worker-b.json").write_text(json.dumps(other))
            raw = collect_traces(directory, 1 << 20, archive=True)
            version = "kineto-dir-tar-v1"
        receipt = _receipt(raw, version, revision, rep)
        path = root / "source"
        path.write_bytes(raw)
        retain_profile(root, path, receipt, decode=decode_profile)
        result.append(
            DiagnosticCapture(
                receipt.capture_id,
                rep,
                "comparison",
                "load",
                "0",
                "single_trace_us",
                "one request",
                member,
            )
        )
    return result


def _frozen_plan(root, *, member=None):
    plan = {
        f"attempt-{rev}-{rep}": {
            "capture_id": f"capture-{rev}-{rep}",
            **({"member": member} if member is not None else {}),
            "revision": rev,
            "repetition": rep,
            "comparison": "comparison",
            "workload": "load",
            "rank": "0",
            "clock": "single_trace_us",
            "window": "one request",
        }
        for rev in ("base", "candidate")
        for rep in range(MIN_PAIRS)
    }
    path = root / "diagnostic-manifest.json"
    raw = json.dumps(plan).encode()
    path.write_bytes(raw)
    return {"manifest": path, "manifest_sha256": hashlib.sha256(raw).hexdigest()}


def test_only_complete_independent_pairs_can_explain_a_mechanism(tmp_path):
    plan = _frozen_plan(tmp_path)
    baseline = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10)
    observation = tmp_path / "rounds" / "1" / "observation.json"
    observation.parent.mkdir(parents=True)
    observation.write_text(
        json.dumps(
            {"assessment": {"verdict": "PASS"}, "measurements": [120], "quality": {"passed": True}}
        )
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    def compare(captures, *, scopes=("stage",), base=baseline, frozen=plan):
        return compare_diagnostics(
            tmp_path,
            base,
            captures,
            baseline_revision="base",
            candidate_revision="candidate",
            repetitions=range(MIN_PAIRS),
            scopes=scopes,
            **frozen,
        )

    evidence = compare(candidate[::-1])
    assert evidence["pairs"] == MIN_PAIRS
    assert explain(_MECHANISM, evidence)["status"] == "explained"
    reverse = {
        "mechanism": "longer stage",
        "expect": [{"region": "stage", "direction": "increase"}],
    }
    assert explain(reverse, evidence)["status"] == "contradicted"
    swapped = [
        replace(candidate[0], capture_id=candidate[1].capture_id),
        replace(candidate[1], capture_id=candidate[0].capture_id),
        *candidate[2:],
    ]
    swapped_evidence = compare(swapped)
    assert "frozen diagnostic binding" in swapped_evidence["reason"]
    cases = [candidate[:-1], [candidate[0], *candidate[:-1]]]
    for change in (
        {"capture_id": candidate[0].capture_id},
        {"clock": "external wall clock"},
        {"workload": "other"},
        {"rank": "rank1"},
        {"window": "two requests"},
        {"comparison": "other"},
        {"capture_id": baseline[0].capture_id},
    ):
        cases.append([*candidate[:-1], replace(candidate[-1], **change)])
    wrong_rank = [replace(c, rank="1") for c in candidate]
    wrong_base = [replace(c, rank="1") for c in baseline]
    assert "rank does not match" in compare(wrong_rank, base=wrong_base)["reason"]
    for observed in [
        *(compare(c) for c in cases),
        swapped_evidence,
        compare(candidate, frozen={}),
        compare(candidate, frozen={**plan, "manifest_sha256": "0" * 64}),
        compare(
            [replace(c, workload="another load") for c in candidate],
            base=[replace(c, workload="another load") for c in baseline],
        ),
        compare(candidate, scopes=["absent"]),
        compare(candidate[:-1], base=baseline[:-1]),
    ]:
        assert observed["status"] == "unavailable"
        assert explain(_MECHANISM, observed)["status"] == "unverifiable"
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    ("category", "nested"), [("gpu_user_annotation", False), ("user_annotation", True)]
)
def test_same_leaf_in_different_scope_or_domain_cannot_explain(tmp_path, category, nested):
    plan = _frozen_plan(tmp_path)
    baseline = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10, category=category, nested=nested)
    observed = compare_diagnostics(
        tmp_path,
        baseline,
        candidate,
        baseline_revision="base",
        candidate_revision="candidate",
        repetitions=range(MIN_PAIRS),
        scopes=["stage"],
        **plan,
    )
    assert observed["status"] == "unavailable"
    assert explain(_MECHANISM, observed)["status"] == "unverifiable"


def _tar_bytes(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


@pytest.mark.parametrize("kind", ["truncated", "corrupt-deflate", "bad-header"])
@pytest.mark.parametrize("decoder", ["torch-npu-trace-v1", "msprof-tar-v1"])
def test_ascend_decoders_normalize_corrupt_gzip_streams_to_value_error(kind, decoder):
    trace = json.dumps(
        [{"ph": "X", "cat": "kernel", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 5}]
    ).encode()
    compressed = gzip.compress(trace, mtime=0)
    payloads = {
        "truncated": compressed[:-4],
        "corrupt-deflate": compressed[:10] + b"\xff\xff\xff\xff" + b"\x00" * 8,
        "bad-header": b"\x1f\x8b" + b"\x00" * 16,
    }
    raw = payloads[kind]
    if decoder == "msprof-tar-v1":
        raw = _tar_bytes({"msprof_0.json.gz": raw})
    with pytest.raises(ValueError, match="invalid compressed profile"):
        decode_bytes(raw, decoder)


def test_torch_npu_ignores_null_process_name_args():
    trace = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": None},
        {"ph": "M", "name": "process_name", "pid": 13, "args": "not-a-dict"},
        {"ph": "X", "cat": "kernel", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 5},
    ]
    summary = decode_bytes(json.dumps(trace).encode(), "torch-npu-trace-v1")
    assert summary["operators"] == [{"kind": "device", "name": "MatMul", "self_us": 5, "calls": 1}]


@pytest.mark.parametrize("decoder", ["msprof-tar-v1", "kineto-dir-tar-v1"])
def test_directory_decoders_reject_non_tar_payload_as_value_error(decoder):
    with pytest.raises(ValueError, match="malformed profile archive"):
        decode_bytes(b"not a tar archive", decoder)


def test_torch_npu_guards_non_scalar_and_bool_pids():
    trace = [
        {"ph": "M", "name": "process_name", "pid": [12], "args": {"name": "Ascend Hardware"}},
        {"ph": "M", "name": "process_name", "pid": True, "args": {"name": "Ascend Hardware"}},
        {"ph": "X", "name": "IgnoredHostEvent", "pid": 1, "tid": 1, "ts": 0, "dur": 2},
        {"ph": "X", "cat": "kernel", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 5},
    ]
    summary = decode_bytes(json.dumps(trace).encode(), "torch-npu-trace-v1")
    assert summary["operators"] == [{"kind": "device", "name": "MatMul", "self_us": 5, "calls": 1}]
    assert [d["pid"] for d in summary["devices"]] == ["12"]


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(
            {"ph": "X", "cat": "cpu_op", "name": "mm", "pid": [12], "tid": 2, "ts": 10, "dur": 5},
            id="cpu-op-list-pid",
        ),
        pytest.param(
            {"ph": "X", "name": "MatMul", "pid": [12], "tid": 2, "ts": 10, "dur": 5},
            id="unclassified-list-pid",
        ),
    ],
)
def test_torch_npu_rejects_unhashable_event_pid_as_value_error(event):
    trace = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": {"name": "Ascend Hardware"}},
        event,
    ]
    with pytest.raises(ValueError):
        decode_bytes(json.dumps(trace).encode(), "torch-npu-trace-v1")


@pytest.mark.parametrize(
    "family_size",
    [10**15, 10**18, 10**400],
    ids=["1e15", "1e18", "1e400"],
)
def test_compare_manifest_reports_unavailable_for_oversized_family_size(tmp_path, family_size):
    base = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10)
    plan = _frozen_plan(tmp_path)
    plan["manifest"].rename(tmp_path / "profile-evidence" / "diagnostic-bindings.json")
    doc = {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in candidate],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(MIN_PAIRS)),
        "scopes": ["stage"],
        "family_size": family_size,
        "mechanism": _MECHANISM,
    }
    result = analyzer_profiles.compare_manifest(
        tmp_path, doc, bindings_sha256=plan["manifest_sha256"], include_analysis=True
    )
    assert result["evidence"] == {
        "status": "unavailable",
        "reason": "family_size exceeds supported confidence precision",
    }
    assert result["mechanism"]["status"] == "unverifiable"
    assert result["analysis_report"]["status"] == "unavailable"
    assert result["analysis_report"]["coverage_gaps"] == [
        "family_size exceeds supported confidence precision"
    ]
    json.dumps(result, allow_nan=False)
