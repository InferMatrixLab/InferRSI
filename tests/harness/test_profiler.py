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


def test_kineto_domain_keeps_projection_shape_and_requires_one_path():
    events = json.loads(_RAW)["traceEvents"]
    stage = events[1]
    events.append(dict(stage, cat="gpu_user_annotation", dur=7))
    summary = summarize(json.dumps(events).encode())
    with pytest.raises(ValueError, match="missing or ambiguous"):
        project(summary, ["stage"])
    assert project(summary, ["stage"], scope_domain="device") == {
        "breakdown": {"stage": 7}, "counters": summary["counters"]
    }
    events.append(dict(stage, ts=40, dur=3, name="stage.prepare"))
    with pytest.raises(ValueError, match="missing or ambiguous"):
        project(summarize(json.dumps(events).encode()), ["stage.prepare"], scope_domain="host")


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
    other_scopes=(), extra_events=(),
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
        events.extend(extra_events)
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
            for span in other["traceEvents"]:
                if span["name"] == "stage":
                    span["dur"] /= 2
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


def _frozen_plan(root, *, member=None, scope_domain=None):
    plan = {
        f"attempt-{rev}-{rep}": {
            "capture_id": f"capture-{rev}-{rep}",
            **({"member": member} if member is not None else {}),
            **({"scope_domain": scope_domain} if scope_domain is not None else {}),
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


def _paired_manifest(base, candidate, **options):
    return {
        "baseline": [asdict(c) for c in base],
        "candidate": [asdict(c) for c in candidate],
        "baseline_revision": "base",
        "candidate_revision": "candidate",
        "repetitions": list(range(MIN_PAIRS)),
        "scopes": ["stage"],
        "mechanism": _MECHANISM,
        **options,
    }


@pytest.mark.parametrize("archive", [False, True])
def test_kineto_domain_binds_duration_path_and_reference_to_one_trace(tmp_path, archive):
    def capture(revision, host, device, reference):
        gpu = dict(ph="X", cat="gpu_user_annotation", pid=0, tid=7)
        return _captures(
            tmp_path, revision, host, nested=True, archive=archive, other_scopes=[("ref", 4)],
            extra_events=[
                dict(gpu, name="stream", ts=0, dur=30),
                dict(gpu, name="stage", ts=1, dur=device),
                dict(gpu, name="ref", ts=40, dur=reference),
            ],
        )

    base = capture("base", 20, 10, 2)
    candidate = capture("candidate", 10, 20, 3)
    doc = _paired_manifest(base, candidate, scopes=["stage", "ref"], reference_regions=["ref"])
    member = "worker-a.json" if archive else None
    bindings = tmp_path / "profile-evidence/diagnostic-bindings.json"
    for domain, parent, before, after, ratio, status in (
        ("host", "parent", 20, 10, 0.5, "explained"),
        ("device", "stream", 10, 20, 4 / 3, "contradicted"),
    ):
        plan = _frozen_plan(tmp_path, member=member, scope_domain=domain)
        plan["manifest"].replace(bindings)
        qualified = dict(doc, scope_domain=domain)

        def compare(manifest):
            return analyzer_profiles.compare_manifest(
                tmp_path, manifest, bindings_sha256=plan["manifest_sha256"], include_analysis=True
            )

        result = compare(qualified)
        reversed_doc = dict(
            qualified, baseline=doc["baseline"][::-1], candidate=doc["candidate"][::-1]
        )
        assert compare(reversed_doc) == result
        assert result["mechanism"]["status"] == status
        stage = result["evidence"]["regions"]["stage"]
        assert stage["normalized"]["ratio_median"] == pytest.approx(ratio)
        report = result["analysis_report"]
        assert report["conditions"]["scope_domain"] == domain
        assert report["conditions"]["clock"] == "single_trace_us"
        assert report["formal_evidence"] is False
        assert report["hotspots"][0] == {
            "scope": "stage", "path": [parent, "stage"], "clock_domain": domain,
            "baseline_median_us": before, "candidate_median_us": after,
        }
        assert {r["member"] for r in report["evidence_references"]} == {member}


def test_scope_domain_requires_an_independent_pin_on_every_attempt(tmp_path):
    base = _captures(tmp_path, "base", 20)
    candidate = _captures(tmp_path, "candidate", 10)
    doc = _paired_manifest(base, candidate, scope_domain="host")
    plan = _frozen_plan(tmp_path, scope_domain="host")
    frozen = plan["manifest"].read_bytes()
    path = tmp_path / "profile-evidence/diagnostic-bindings.json"
    path.write_bytes(frozen)

    def check_unavailable(manifest, digest):
        result = analyzer_profiles.compare_manifest(
            tmp_path, manifest, bindings_sha256=digest, include_analysis=True
        )
        assert result["evidence"]["status"] == "unavailable"
        assert result["mechanism"]["status"] == "unverifiable"
        assert result["analysis_report"]["hotspots"] == []
        assert result["analysis_report"]["status"] == "unavailable"

    check_unavailable(doc, "0" * 64)
    check_unavailable(_paired_manifest(base, candidate), plan["manifest_sha256"])
    for invalid in ("device", "cpu", "", None, False, ["host"]):
        check_unavailable(dict(doc, scope_domain=invalid), plan["manifest_sha256"])
    for replacement in ({}, {"scope_domain": "device"}, {"scope_domain": None}):
        bindings = json.loads(frozen)
        last = bindings[f"attempt-candidate-{MIN_PAIRS - 1}"]
        del last["scope_domain"]
        last.update(replacement)
        raw = json.dumps(bindings).encode()
        path.write_bytes(raw)
        check_unavailable(doc, hashlib.sha256(raw).hexdigest())

    legacy = _frozen_plan(tmp_path)
    legacy["manifest"].replace(path)
    check_unavailable(doc, legacy["manifest_sha256"])
    check_unavailable(dict(doc, scope_domain=None), legacy["manifest_sha256"])
    unqualified = analyzer_profiles.compare_manifest(
        tmp_path, _paired_manifest(base, candidate),
        bindings_sha256=legacy["manifest_sha256"], include_analysis=True,
    )
    assert unqualified["mechanism"]["status"] == "explained"
    assert "scope_domain" not in unqualified["analysis_report"]["conditions"]


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("missing", "missing or ambiguous"),
        ("duplicate", "missing or ambiguous"),
        ("incomplete", "incomplete scope coverage"),
        ("path", "scope path or clock domain mismatch"),
    ],
)
def test_qualified_scope_never_falls_back_to_another_row(tmp_path, failure, reason):
    event = dict(ph="X", cat="user_annotation", name="stage", ts=1, dur=15, pid=1, tid=1)
    base = _captures(tmp_path, "base", 20)
    candidate = _captures(
        tmp_path, "candidate", 10, nested=failure == "path",
        category="gpu_user_annotation" if failure == "missing" else "user_annotation",
        extra_events={
            "duplicate": [dict(event, tid=2)],
            "incomplete": [dict(event, name="cross")],
        }.get(failure, []),
    )
    plan = _frozen_plan(tmp_path, scope_domain="host")
    result = compare_diagnostics(
        tmp_path, base, candidate, baseline_revision="base", candidate_revision="candidate",
        repetitions=range(MIN_PAIRS), scopes=["stage"], scope_domain="host", **plan,
    )
    assert result["status"] == "unavailable"
    assert reason in result["reason"]
    assert explain(_MECHANISM, result)["status"] == "unverifiable"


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
    doc = _paired_manifest(base, candidate, family_size=family_size)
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
