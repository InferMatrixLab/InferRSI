"""Offline receipt auditor for the #937 Ascend 910B1 vLLM-Omni T2VA pilot.

Verifies all six arms produced by ``run_omni_npu_pilot.py`` against the frozen
#937 acceptance contract:
- >= 2 independent cold-parent baselines derive the frozen ``ParityRule``
  (strict ``exact`` when cold-to-cold decoded frames/audio/timestamps match).
- Same-request positive witness (on-path DiT target) and zero witness (off-path
  registered target) bound to the same activation, stage, rank, and worker PID.
- Mandatory in-process no-op ``install`` -> ``check`` -> ``uninstall`` -> ``check``
  rollback attribution control; if the no-op control fails against ``cold-parent``
  under the derived rule, the rolled-back arm verdict is ``"unattributable"``
  rather than ``"pass"`` / ``"fail"``.
- Hot visible candidate matches independent ``cold-candidate`` and differs from
  ``cold-parent``; rolled-back arm restores ``code_hash`` and matches ``cold-parent``.
- In-flight ``/v1/videos/sync`` drain proves server-side admission before drain
  start, an active concurrent ``/v1/videos/sync`` HTTP ``503`` probe strictly
  inside ``drain_window`` on the same host kernel boot, old-activation output on
  the in-flight request, and post-settle retry admitted under the new activation.
- Unqualified async ``POST /v1/videos`` returns ``404``; non-eager startup fails
  closed with ``restart_required``; recoverable target refusal keeps the service
  alive; unrecoverable drain timeout enters isolation (HTTP ``503``) until
  verified ``reset("respawn")`` and ``domain_empty`` cleanup.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tests.box.vllm_omni.media_parity import (
    DecodedMedia,
    compare_decoded_media,
    decode_mp4_with_pyav,
    derive_parity_rule,
    evaluate_parity,
)

REQUIRED_ARMS = (
    "cold-parent-1",
    "cold-parent-2",
    "hot",
    "cold-candidate",
    "graph-refusal",
    "fault-isolation",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_same_request_witness(
    receipt: dict[str, Any],
    *,
    target: str,
    zero_target: str,
    expected_calls: int,
    expected_stage: int,
    expected_rank: int,
    expected_pid: int,
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    if receipt.get("code") != "ok":
        issues.append(f"check receipt code={receipt.get('code')!r} != 'ok'")
        return False, issues
    details = receipt.get("details") or {}
    witnesses = details.get("witnesses") or {}
    on_path = witnesses.get(target)
    off_path = witnesses.get(zero_target)
    if not isinstance(on_path, dict):
        issues.append(f"missing on-path witness for {target}")
    else:
        if on_path.get("hit") is not True or on_path.get("calls") != expected_calls:
            issues.append(
                f"on-path witness hit={on_path.get('hit')} calls={on_path.get('calls')} "
                f"(expected True, {expected_calls})"
            )
        for field, expected in (
            ("stage_id", expected_stage),
            ("rank", expected_rank),
            ("pid", expected_pid),
        ):
            if on_path.get(field) != expected:
                issues.append(
                    f"on-path witness {field}={on_path.get(field)!r} != {expected!r}"
                )
    if not isinstance(off_path, dict):
        issues.append(f"missing off-path zero witness for {zero_target}")
    else:
        if off_path.get("hit") is not False or off_path.get("calls") != 0:
            issues.append(
                f"off-path witness hit={off_path.get('hit')} calls={off_path.get('calls')} "
                "(expected False, 0)"
            )
        for field, expected in (
            ("stage_id", expected_stage),
            ("rank", expected_rank),
            ("pid", expected_pid),
        ):
            if off_path.get(field) != expected:
                issues.append(
                    f"off-path witness {field}={off_path.get(field)!r} != {expected!r}"
                )
    return len(issues) == 0, issues


def audit_pilot_bundle(
    root_dir: Path,
    *,
    decoder: Callable[[str | Path], DecodedMedia] = decode_mp4_with_pyav,
    expected_calls: int | None = None,
) -> dict[str, Any]:
    """Audit all six Ascend 910B1 pilot arms and return a structured verdict."""
    root = Path(root_dir)
    missing_arms = [
        arm for arm in REQUIRED_ARMS if not (root / arm / "evidence.json").is_file()
    ]
    if missing_arms:
        return {
            "verified": False,
            "rollback_verdict": "unattributable",
            "missing_arms": missing_arms,
            "checks": {},
            "failures": [f"missing evidence.json for arms: {missing_arms}"],
        }

    arms = {arm: _load_json(root / arm / "evidence.json") for arm in REQUIRED_ARMS}
    cold1, cold2 = arms["cold-parent-1"], arms["cold-parent-2"]
    hot, cold_cand = arms["hot"], arms["cold-candidate"]
    graph_ref, fault_iso = arms["graph-refusal"], arms["fault-isolation"]

    target = cold1["target"]
    zero_target = cold1["zero_target"]
    if expected_calls is None:
        observed_calls = (
            cold1.get("check_receipt", {})
            .get("details", {})
            .get("witnesses", {})
            .get(target, {})
            .get("calls")
        )
        expected_calls = int(observed_calls) if isinstance(observed_calls, int) else 0

    failures: list[str] = []
    checks: dict[str, Any] = {}

    # 1. Cold-to-cold parity rule derivation (requires >= 2 valid T2VA cold runs).
    def _resolve_mp4(arm_name: str, recorded_path: str | None, fallback_name: str) -> Path:
        local_candidate = root / arm_name / fallback_name
        if local_candidate.is_file():
            return local_candidate
        if recorded_path:
            return Path(recorded_path)
        return local_candidate

    m_cold1 = decoder(_resolve_mp4("cold-parent-1", cold1.get("mp4_path"), "cold-parent-1.mp4"))
    m_cold2 = decoder(_resolve_mp4("cold-parent-2", cold2.get("mp4_path"), "cold-parent-2.mp4"))
    m_cold_cand = decoder(
        _resolve_mp4("cold-candidate", cold_cand.get("mp4_path"), "cold-candidate.mp4")
    )
    rule = derive_parity_rule([m_cold1, m_cold2], require_video=True, require_audio=True)

    comparisons: dict[str, Any] = {}

    def _compare(label: str, ref: DecodedMedia, arm_name: str, entry_path: str | None, name: str):
        cand = decoder(_resolve_mp4(arm_name, entry_path, name))
        metrics = compare_decoded_media(ref, cand, require_video=True, require_audio=True)
        ok, reasons = evaluate_parity(metrics, rule, require_video=True, require_audio=True)
        comparisons[label] = {
            "pass": ok,
            "reasons": reasons,
            "metrics": metrics.to_dict(),
        }
        return ok

    cold_pair_ok = _compare(
        "cold_parent_1_vs_2", m_cold1, "cold-parent-2", cold2.get("mp4_path"), "cold-parent-2.mp4"
    )
    hot_base_ok = _compare(
        "hot_parent_vs_cold_parent",
        m_cold1,
        "hot",
        hot["base"].get("mp4_path"),
        "hot_parent.mp4",
    )
    noop_ok = _compare(
        "hot_noop_vs_cold_parent",
        m_cold1,
        "hot",
        hot["noop"].get("mp4_path"),
        "hot_noop.mp4",
    )
    noop_undo_ok = _compare(
        "hot_after_noop_undo_vs_cold_parent",
        m_cold1,
        "hot",
        hot["after_noop_undo"].get("mp4_path"),
        "hot_after_noop_undo.mp4",
    )
    control_ok = noop_ok and noop_undo_ok

    hot_vis_ok = _compare(
        "hot_visible_vs_cold_candidate",
        m_cold_cand,
        "hot",
        hot["visible"].get("mp4_path"),
        "hot_visible.mp4",
    )
    restored_raw_ok = _compare(
        "hot_restored_vs_cold_parent",
        m_cold1,
        "hot",
        hot["restored"].get("mp4_path"),
        "hot_restored.mp4",
    )
    inflight_ok = _compare(
        "inflight_old_vs_cold_parent",
        m_cold1,
        "hot",
        hot["inflight_drain"].get("inflight_mp4_path"),
        "inflight_old_activation.mp4",
    )
    post_settle_ok = _compare(
        "post_settle_new_vs_cold_candidate",
        m_cold_cand,
        "hot",
        hot["inflight_drain"].get("post_settle_mp4_path"),
        "post_settle_new_activation.mp4",
    )

    # Mandatory rollback attribution rule from #937:
    # if the in-process no-op install -> uninstall control fails against cold-parent,
    # the rolled-back arm is reported as "unattributable" rather than pass/fail.
    rollback_verdict = (
        "unattributable" if not control_ok else ("pass" if restored_raw_ok else "fail")
    )

    vis_vs_parent = compare_decoded_media(
        m_cold1,
        decoder(_resolve_mp4("hot", hot["visible"].get("mp4_path"), "hot_visible.mp4")),
        require_video=True,
        require_audio=True,
    )
    vis_changed = (not vis_vs_parent.video_bit_exact) or (not vis_vs_parent.audio_bit_exact)

    checks["cold_baseline_parity"] = cold_pair_ok
    checks["hot_parent_parity"] = hot_base_ok
    checks["noop_control_passed"] = control_ok
    checks["hot_visible_matches_cold_candidate"] = hot_vis_ok
    checks["visible_patch_changed_output"] = vis_changed
    checks["rollback_verdict"] = rollback_verdict
    checks["inflight_old_matches_cold_parent"] = inflight_ok
    checks["post_settle_matches_cold_candidate"] = post_settle_ok

    for label, ok in (
        ("cold_baseline_parity", cold_pair_ok),
        ("hot_parent_parity", hot_base_ok),
        ("noop_control_passed", control_ok),
        ("hot_visible_matches_cold_candidate", hot_vis_ok),
        ("visible_patch_changed_output", vis_changed),
        ("inflight_old_matches_cold_parent", inflight_ok),
        ("post_settle_matches_cold_candidate", post_settle_ok),
    ):
        if not ok:
            failures.append(f"{label} failed")
    if rollback_verdict != "pass":
        failures.append(f"rollback_verdict={rollback_verdict!r} (expected 'pass')")

    # 2. Witness, effective eager, code_hash restoration, and same-request zero witness.
    witness_issues: list[str] = []
    if expected_calls <= 0:
        witness_issues.append(f"expected_calls must be positive, got {expected_calls}")

    for arm_name, arm_doc in (
        ("cold-parent-1", cold1),
        ("cold-parent-2", cold2),
        ("cold-candidate", cold_cand),
    ):
        worker = (arm_doc.get("startup") or {}).get("worker") or {}
        if (
            worker.get("enforce_eager") is not True
            or worker.get("diffusion_use_graph") is not False
        ):
            witness_issues.append(f"{arm_name}: effective eager flags invalid ({worker})")
        ok_w, w_errs = _check_same_request_witness(
            arm_doc["check_receipt"],
            target=target,
            zero_target=zero_target,
            expected_calls=expected_calls,
            expected_stage=int(worker.get("stage_id", -1)),
            expected_rank=int(worker.get("rank", -1)),
            expected_pid=int(worker.get("pid", -1)),
        )
        if not ok_w:
            witness_issues.extend(f"{arm_name}: {e}" for e in w_errs)

    hot_worker = (hot.get("startup") or {}).get("worker") or {}
    if (
        hot_worker.get("enforce_eager") is not True
        or hot_worker.get("diffusion_use_graph") is not False
    ):
        witness_issues.append(f"hot: effective eager flags invalid ({hot_worker})")
    for step_name in ("base", "noop", "after_noop_undo", "visible", "restored"):
        ok_w, w_errs = _check_same_request_witness(
            hot[step_name]["receipt"],
            target=target,
            zero_target=zero_target,
            expected_calls=expected_calls,
            expected_stage=int(hot_worker.get("stage_id", -1)),
            expected_rank=int(hot_worker.get("rank", -1)),
            expected_pid=int(hot_worker.get("pid", -1)),
        )
        if not ok_w:
            witness_issues.extend(f"hot.{step_name}: {e}" for e in w_errs)

    code_restored = (
        hot.get("parent_code_hash") == hot.get("restored_code_hash")
        and hot.get("parent_code_hash") == cold1.get("code_hash")
        and cold_cand.get("code_hash") != cold1.get("code_hash")
    )
    checks["witnesses_valid"] = len(witness_issues) == 0
    checks["code_hash_restored"] = code_restored
    if witness_issues:
        failures.extend(witness_issues)
    if not code_restored:
        failures.append("code_hash restoration or candidate code_hash divergence failed")

    # 3. Drain boundary, server admission order, 503 probe inside drain_window, same-host boot.
    dr = hot.get("inflight_drain") or {}
    dw = dr.get("drain_window") or {}
    probe = dr.get("probe_503") or {}
    hot_boot = (hot.get("host_clock") or {}).get("kernel_boot_id")
    drain_boot = (dr.get("host_clock") or {}).get("kernel_boot_id")
    same_host_clock = (
        bool(hot_boot)
        and hot_boot == drain_boot
        and (dr.get("host_clock") or {}).get("clock_source") == "CLOCK_MONOTONIC"
    )
    srv_in = dr.get("inflight_server_admitted_monotonic")
    srv_post = dr.get("post_settle_server_admitted_monotonic")
    drain_order_ok = (
        same_host_clock
        and isinstance(srv_in, (int, float))
        and isinstance(srv_post, (int, float))
        and isinstance(dw.get("started_monotonic"), (int, float))
        and isinstance(dw.get("leases_drained_monotonic"), (int, float))
        and isinstance(dw.get("settled_monotonic"), (int, float))
        and probe.get("status") == 503
        and isinstance(probe.get("sent_monotonic"), (int, float))
        and isinstance(probe.get("answered_monotonic"), (int, float))
        and srv_in < dw["started_monotonic"]
        and dw["started_monotonic"] <= probe["sent_monotonic"]
        and probe["answered_monotonic"] <= dw["settled_monotonic"]
        and dw["leases_drained_monotonic"] <= dw["settled_monotonic"]
        and srv_post >= dw["settled_monotonic"]
        and dr.get("inflight_status") == 200
        and dr.get("post_settle_status") == 200
        and (dr.get("drain_install_receipt") or {}).get("code") == "ok"
        and (dr.get("drain_undo_receipt") or {}).get("code") == "ok"
    )
    checks["inflight_drain_503_order"] = drain_order_ok
    if not drain_order_ok:
        failures.append("inflight drain / 503 probe / server admission timestamp ordering failed")

    # 4. Async refusal, recoverable refusal, graph refusal, fault isolation + respawn, cleanup.
    async_refused = hot.get("async_videos_route_status") == 404
    recoverable_ok = (
        (hot.get("recoverable_refusal") or {}).get("code")
        in {"restart_required", "invalid_request", "binding_mismatch"}
        and (hot.get("post_refusal_models") or {}).get("code") == "ok"
    )
    graph_refused_ok = (
        graph_ref.get("refused_code") == "restart_required"
        and (graph_ref.get("cleanup_proof") or {}).get("domain_empty") is True
    )
    fault_iso_ok = (
        fault_iso.get("isolated_after_timeout") is True
        and fault_iso.get("isolated_public_http_status") == 503
        and (fault_iso.get("cleanup_before_respawn") or {}).get("domain_empty") is True
        and (fault_iso.get("respawn_receipt") or {}).get("code") == "ok"
        and (fault_iso.get("post_respawn_models") or {}).get("code") == "ok"
        and fault_iso.get("cleanup_ok") is True
        and (fault_iso.get("cleanup_proof") or {}).get("domain_empty") is True
    )
    all_cleanup_ok = all(
        (arms[a].get("cleanup_proof") or {}).get("domain_empty") is True for a in REQUIRED_ARMS
    )

    checks["async_videos_refused_404"] = async_refused
    checks["recoverable_refusal_stays_live"] = recoverable_ok
    checks["graph_refusal_verified"] = graph_refused_ok
    checks["fault_isolation_and_respawn"] = fault_iso_ok
    checks["all_arms_domain_empty"] = all_cleanup_ok

    for label, ok in (
        ("async_videos_refused_404", async_refused),
        ("recoverable_refusal_stays_live", recoverable_ok),
        ("graph_refusal_verified", graph_refused_ok),
        ("fault_isolation_and_respawn", fault_iso_ok),
        ("all_arms_domain_empty", all_cleanup_ok),
    ):
        if not ok:
            failures.append(f"{label} failed")

    return {
        "verified": len(failures) == 0,
        "expected_on_path_calls": expected_calls,
        "parity_rule": rule.to_dict(),
        "rollback_verdict": rollback_verdict,
        "checks": checks,
        "comparisons": comparisons,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit #937 vLLM-Omni Ascend 910B1 pilot bundle")
    parser.add_argument("--root", required=True, help="Pilot run directory containing arm folders")
    parser.add_argument("--output", help="Optional path to write JSON audit report")
    args = parser.parse_args(argv)

    report = audit_pilot_bundle(Path(args.root))
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
