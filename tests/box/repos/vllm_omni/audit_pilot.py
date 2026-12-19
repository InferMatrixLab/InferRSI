"""Offline receipt auditor for the #937 Ascend 910B1 vLLM-Omni T2VA pilot.

Verifies the six frozen arms produced by ``run_omni_npu_pilot.py`` plus every
extra ``cold-parent-N`` arm the bundle carries against the frozen #937
acceptance contract:
- Every ``cold-parent-N`` arm the bundle carries is an independent cold-parent
  baseline, and all of them derive the frozen ``ParityRule`` (strict ``exact``
  when every cold-to-cold decoded frame/audio/timestamp pair matches). The CUDA
  acceptance contract of #1138 requires four cold parents, so the rule is
  derived from six cold-to-cold pairs; the auditor's own minimum defaults to two
  so the Ascend #937 archive and every two-parent bundle replay unchanged, and
  ``--min-cold-parents`` raises that floor. A floor above the legacy two is a new
  CUDA calibration, so it also refuses a bundle whose cold parents record no
  generation request at all: the compatibility that lets a bundle with no
  recorded fields replay unchanged belongs to the legacy two-arm replay only.
- Independence is proven from the launch identity the cold receipts retain, not
  counted from directory names: an arm that ran in the same Box instance as an
  earlier cold parent is a second request on one boot, and is refused before any
  rule is derived. The cold parents must also record one identical generation
  request, because a parent generated under another seed would widen the frozen
  tolerance with variation that is not cold-start variation.
- Same-request positive witness (on-path DiT target) and zero witness (off-path
  registered target) bound to the same activation, stage, rank, and worker PID.
- Multi-rank receipts are validated rank by rank first: every participant rank
  must carry its own witness counts, a distinct PID, the receipt activation and
  operation, and (for an HSDP topology) the frozen ``(shard, replicate)`` group
  identity the worker reports from its own resolved parallel configuration; only
  then is the sum of the rank counts compared to the merged aggregate, and the
  merged coverage must span every expected rank. A receipt with more than one
  participant must declare ``witness_policy="all_ranks"``: the ``any_rank``
  default lets one rank alone qualify the whole stage.
- Every participant is bound to the startup worker of its own rank, not only to
  the startup lead: the participant rank must exist in the arm's own startup
  record, and its PID, stage, device and HSDP group must equal that worker's. A
  multi-rank arm's booted rank set must equal the frozen topology rank set, so a
  startup that booted more or fewer ranks than ``topology.num_gpus`` refuses the
  bundle instead of replaying as consistent.
- Every arm records the backend (``device_prefix``) and the frozen topology it
  was launched with, and all arms must agree on both. An archive that records
  no topology at all replays unchanged only while it is confirmed single-rank:
  every arm of a multi-rank bundle must carry a verifiable topology, because the
  independent expected-rank-set check derives its expectation from ``num_gpus``.
  An HSDP topology that records a replicate factor must record one equal to
  ``num_gpus / hsdp_shard_size``: the per-rank group check reads only the shard
  factor, so a contradictory replicate factor would otherwise go unnoticed.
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
- Every decoded MP4 (including in-flight and post-settle captures) is bound to
  the SHA-256 recorded in its receipt before decoding; a missing or mismatched
  digest rejects the bundle. Rollback acceptance requires valid sha256
  ``code_hash`` receipts, so absent digests cannot pass vacuously.
- Unqualified async ``POST /v1/videos`` returns ``404``; non-eager startup fails
  closed with ``restart_required``; recoverable target refusal keeps the service
  alive; unrecoverable drain timeout enters isolation (HTTP ``503``) until
  verified ``reset("respawn")`` and ``domain_empty`` cleanup.
- The cold-start and hot-switch timings are derived from the receipts, not from
  prose: the ``cold-candidate`` arm's own ``startup_s`` and the hot arm's
  in-flight drain window. Either side missing, non-finite, or not a forward
  interval refuses the bundle. The two sides do not share a trigger and neither
  ends at a request succeeding, so the artefact reports them side by side and
  derives no ratio from them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_omni import verify_hsdp_rank_groups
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

_COLD_PARENT_PREFIX = "cold-parent-"
_COLD_PARENT_ARM = re.compile(r"cold-parent-([1-9][0-9]*)")
# The legacy two-arm replay: the #937 Ascend archive and every two-parent bundle
# audit at this floor and replay unchanged even without recorded request fields.
_LEGACY_COLD_PARENT_MINIMUM = 2


def _cold_parent_arms(root: Path) -> tuple[str, ...]:
    """Every ``cold-parent-N`` arm directory the bundle carries, ordered by ``N``.

    The CUDA contract of #1138 needs four independent cold parents, so an arm
    beyond the frozen two must be discovered from the bundle instead of being
    dropped from the report.
    """
    found: list[tuple[int, str]] = []
    if root.is_dir():
        for path in root.iterdir():
            match = _COLD_PARENT_ARM.fullmatch(path.name)
            if match is None or not (path / "evidence.json").is_file():
                continue
            found.append((int(match.group(1)), path.name))
    return tuple(name for _, name in sorted(found))


def _bundle_arms(root: Path) -> tuple[str, ...]:
    """The six frozen arms plus every extra ``cold-parent-N`` arm present."""
    required_cold = tuple(arm for arm in REQUIRED_ARMS if arm.startswith(_COLD_PARENT_PREFIX))
    extra = [arm for arm in _cold_parent_arms(root) if arm not in REQUIRED_ARMS]
    rest = tuple(arm for arm in REQUIRED_ARMS if not arm.startswith(_COLD_PARENT_PREFIX))
    return (*required_cold, *extra, *rest)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


_SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}")


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_HEX.fullmatch(value) is not None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _activation(receipt: dict[str, Any]) -> tuple[str | None, int | None]:
    identity = receipt.get("identity") or {}
    activation = identity.get("activation_id")
    generation = identity.get("generation")
    if not isinstance(activation, str) or not activation:
        activation = None
    if not isinstance(generation, int):
        generation = None
    return activation, generation


_REQUEST_ID = re.compile(r"video_sync-[0-9a-f]{16}")
_PARTICIPANT_LABEL = re.compile(r"stage(\d+)/rank(\d+)")


def _participant_hsdp_issues(
    label: str,
    part_label: str,
    rank: int,
    part: dict[str, Any],
    topology: dict[str, Any] | None,
) -> list[str]:
    """Bind one rank's reported HSDP group identity to the frozen rank mapping.

    ``_validate_hsdp_topology`` refuses an HSDP stage whose resolved
    ``parallel.world_size`` differs from ``num_gpus``, so the recorded
    ``num_gpus`` is the world size the receipt ranks were booted against.

    The worker reports its own ``(shard, replicate)`` groups from its resolved
    parallel configuration, and reports ``None`` explicitly when it has none. An
    absent key is therefore a receipt from a worker that predates the producer,
    which is tolerated only for a topology that declares no HSDP at all.
    """
    hsdp = isinstance(topology, dict) and topology.get("use_hsdp") is True
    if "hsdp_groups" not in part:
        if hsdp:
            return [f"{label}: participant {part_label} does not report its HSDP groups"]
        return []
    reported = part["hsdp_groups"]
    if reported is None:
        if hsdp:
            return [
                f"{label}: participant {part_label} reports no HSDP groups while the arm "
                "topology declares HSDP"
            ]
        return []
    if not hsdp:
        return [f"{label}: participant {part_label} reports HSDP groups without an HSDP arm"]
    if not isinstance(reported, (list, tuple)) or len(reported) != 2:
        return [f"{label}: participant {part_label} hsdp_groups={reported!r} is not a pair"]
    parallel = SimpleNamespace(
        use_hsdp=True,
        hsdp_shard_size=topology.get("hsdp_shard_size"),
        world_size=topology.get("num_gpus"),
    )
    try:
        verify_hsdp_rank_groups(parallel, rank, tuple(reported))
    except BoxError as exc:
        return [f"{label}: participant {part_label} {exc}"]
    return []


def _hsdp_topology_issues(arms: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Flag an HSDP topology whose recorded replicate factor contradicts its mesh.

    ``_validate_hsdp_topology`` refuses an HSDP stage whose resolved
    ``parallel.world_size`` differs from ``num_gpus``, and the mesh is
    ``arange(world_size).reshape(replicate, shard)``, so a recorded replicate
    factor must be ``num_gpus // hsdp_shard_size``. The per-rank group check
    above only reads the shard factor, so a record whose replicate factor
    disagrees with it would otherwise pass unnoticed. An archive that records no
    replicate factor states nothing to contradict.

    Every issue is returned with the arm it refuses, so a per-arm trial row can
    carry the failure of the arm it names instead of keying on the message.
    """
    issues: list[tuple[str, str]] = []
    for arm, doc in arms.items():
        topology = doc.get("topology")
        if not isinstance(topology, dict) or topology.get("use_hsdp") is not True:
            continue
        replicate = topology.get("hsdp_replicate_size")
        if replicate is None:
            continue
        num_gpus = topology.get("num_gpus")
        shard = topology.get("hsdp_shard_size")
        if type(num_gpus) is not int or type(shard) is not int or shard < 1 or num_gpus % shard:
            issues.append(
                (
                    arm,
                    f"topology: arm {arm} records hsdp_replicate_size={replicate!r} without a mesh "
                    f"it can be checked against (num_gpus={num_gpus!r}, "
                    f"hsdp_shard_size={shard!r})",
                )
            )
            continue
        expected = num_gpus // shard
        if type(replicate) is not int or replicate != expected:
            issues.append(
                (
                    arm,
                    f"topology: arm {arm} records hsdp_replicate_size={replicate!r} but num_gpus "
                    f"{num_gpus} / hsdp_shard_size {shard} = {expected}; the recorded HSDP mesh "
                    "does not describe the ranks the arm booted",
                )
            )
    return issues


def _check_receipt_binding(
    receipt: dict[str, Any],
    *,
    label: str,
    media_sha256: str,
    expected_stage: int,
    expected_rank: int,
    expected_pid: int,
    target: str,
    zero_target: str,
    expected_calls: int,
    startup_workers: dict[int, dict[str, Any]],
    topology: dict[str, Any] | None = None,
) -> tuple[list[str], str | None, int | None, str | None]:
    """Bind a check receipt to the media bytes and the stage it claims to cover.

    The two request identifiers live in different namespaces:
    ``details.request_id`` is the Box operation id, also carried by every
    participant as ``operation_id``, while ``details.output.request_id`` is the
    server-issued ``X-Request-Id`` (``video_sync-<hex>``). They are not equal by
    design, so the binding is proven by their co-presence in one receipt, the
    per-participant operation id and witness counts, the output digest matching
    the decoded bytes, and uniqueness of the server request id across the bundle.

    ``expected_calls`` is the frozen on-path count of a single rank. Every
    participant rank is validated against it, and only then is the merged
    aggregate required to equal the sum of the rank counts.

    ``startup_workers`` maps each rank this arm booted to its own startup worker
    record, so every participant is bound to the worker of its own rank instead
    of to the startup lead alone. The boot record and the participant frame come
    from the same worker process, so the PID, stage, device and HSDP group must
    agree; the activation identity is deliberately not compared, because the hot
    arm re-activates the same workers under a new activation per phase.
    """
    issues: list[str] = []
    if receipt.get("operation") != "check":
        issues.append(f"{label}: operation={receipt.get('operation')!r} != 'check'")
    details = receipt.get("details") or {}
    output = details.get("output") or {}
    if output.get("sha256") != media_sha256:
        issues.append(f"{label}: check output sha256 does not match the media bytes")
    if details.get("stage_id") != expected_stage:
        issues.append(
            f"{label}: check stage_id={details.get('stage_id')!r} != {expected_stage!r}"
        )
    output_request_id = output.get("request_id")
    if not isinstance(output_request_id, str) or not _REQUEST_ID.fullmatch(output_request_id):
        issues.append(f"{label}: check output request id is not a video_sync request id")
        output_request_id = None
    if output_request_id is not None and output_request_id == details.get("request_id"):
        issues.append(f"{label}: output and operation request ids share a namespace")
    activation, generation = _activation(receipt)
    if activation is None or generation is None:
        issues.append(f"{label}: check receipt has no activation identity")

    participants = details.get("participants") or {}
    summary = details.get("witnesses") or {}
    if not participants:
        issues.append(f"{label}: check receipt has no participants")
    ranks: list[int] = []
    pids: dict[int, str] = {}
    totals = {target: 0, zero_target: 0}
    for part_label, raw_part in sorted(participants.items()):
        part = raw_part or {}
        match = _PARTICIPANT_LABEL.fullmatch(part_label)
        if match is None:
            issues.append(f"{label}: participant label {part_label!r} is not stage<id>/rank<id>")
            continue
        stage, rank = int(match.group(1)), int(match.group(2))
        ranks.append(rank)
        if part.get("stage_id") != stage or part.get("rank") != rank:
            issues.append(f"{label}: participant {part_label} disagrees with its own label")
        if stage != expected_stage:
            issues.append(
                f"{label}: participant {part_label} stage_id={stage!r} != {expected_stage!r}"
            )
        if part.get("activation_id") != activation:
            issues.append(
                f"{label}: participant {part_label} activation differs from the receipt identity"
            )
        if part.get("operation_id") != details.get("request_id"):
            issues.append(
                f"{label}: participant {part_label} operation differs from the check request"
            )
        pid = part.get("pid")
        if type(pid) is not int or pid <= 0:
            issues.append(f"{label}: participant {part_label} pid={pid!r} is not a process id")
        elif pid in pids:
            issues.append(
                f"{label}: participants {pids[pid]} and {part_label} share one PID {pid}"
            )
        else:
            pids[pid] = part_label
        if rank == expected_rank and pid != expected_pid:
            issues.append(
                f"{label}: participant {part_label} pid={pid!r} != startup worker "
                f"pid {expected_pid!r}"
            )
        startup_worker = startup_workers.get(rank)
        if startup_worker is None:
            issues.append(
                f"{label}: participant {part_label} rank={rank} has no startup worker; the "
                "startup record does not prove this rank booted"
            )
        else:
            if pid != startup_worker.get("pid"):
                issues.append(
                    f"{label}: participant {part_label} pid={pid!r} != startup worker "
                    f"pid {startup_worker.get('pid')!r} of rank {rank}"
                )
            for field in ("stage_id", "device", "hsdp_groups"):
                if field not in part or field not in startup_worker:
                    continue
                if part[field] != startup_worker[field]:
                    issues.append(
                        f"{label}: participant {part_label} {field}={part[field]!r} != "
                        f"startup worker {field} {startup_worker[field]!r} of rank {rank}"
                    )
        counts = part.get("witnesses") or {}
        for name, expected in ((target, expected_calls), (zero_target, 0)):
            recorded = counts.get(name)
            if recorded != expected:
                issues.append(
                    f"{label}: participant {part_label} {name} calls={recorded!r} != {expected!r}"
                )
            if type(recorded) is int:
                totals[name] += recorded
        issues.extend(_participant_hsdp_issues(label, part_label, rank, part, topology))

    if expected_rank not in ranks:
        issues.append(f"{label}: participants missing stage{expected_stage}/rank{expected_rank}")
    if len(set(ranks)) != len(ranks):
        issues.append(f"{label}: participants repeat a rank in {ranks}")
    if isinstance(topology, dict) and type(topology.get("num_gpus")) is int:
        expected_ranks = list(range(topology["num_gpus"]))
        if sorted(ranks) != expected_ranks:
            issues.append(
                f"{label}: participants cover ranks {sorted(ranks)} != {expected_ranks} "
                f"from the frozen num_gpus"
            )

    policy = details.get("witness_policy")
    if len(ranks) > 1 and policy != "all_ranks":
        issues.append(
            f"{label}: multi-rank witness policy {policy!r} is not 'all_ranks'; a positive "
            "total from one rank alone does not qualify the stage"
        )
    for name, hit in ((target, True), (zero_target, False)):
        merged = summary.get(name)
        if not isinstance(merged, dict):
            continue
        recorded = merged.get("calls")
        if recorded != totals[name]:
            issues.append(
                f"{label}: witness summary {name} calls={recorded!r} != rank total {totals[name]!r}"
            )
        expected_ranks = merged.get("expected_ranks")
        if isinstance(expected_ranks, list) and sorted(expected_ranks) != sorted(ranks):
            issues.append(
                f"{label}: witness summary {name} expected_ranks={expected_ranks!r} "
                f"!= {sorted(ranks)!r}"
            )
        ranks_hit = merged.get("ranks_hit")
        if isinstance(ranks_hit, list) and sorted(ranks_hit) != (sorted(ranks) if hit else []):
            issues.append(
                f"{label}: witness summary {name} ranks_hit={ranks_hit!r} does not cover "
                f"{'every rank' if hit else 'no rank'}"
            )
        satisfied = merged.get("policy_satisfied")
        if isinstance(satisfied, bool) and satisfied is not hit:
            issues.append(
                f"{label}: witness summary {name} policy_satisfied={satisfied!r} != {hit!r}"
            )
    return issues, activation, generation, output_request_id


def _operation_binding(
    receipt: dict[str, Any] | None,
    *,
    label: str,
    expected_operation: str,
    expected_activation: str | None,
    expected_instance: str | None = None,
    expected_generation: int | None = None,
) -> list[str]:
    if not isinstance(receipt, dict):
        return [f"{label}: missing {expected_operation} receipt"]
    issues: list[str] = []
    if receipt.get("code") != "ok":
        issues.append(f"{label}: {expected_operation} code={receipt.get('code')!r}")
    if receipt.get("operation") != expected_operation:
        issues.append(
            f"{label}: operation={receipt.get('operation')!r} != {expected_operation!r}"
        )
    activation, generation = _activation(receipt)
    if activation is None:
        issues.append(f"{label}: {expected_operation} receipt has no activation identity")
    elif expected_activation is not None and activation != expected_activation:
        issues.append(f"{label}: {expected_operation} does not match the checked activation")
    instance = (receipt.get("identity") or {}).get("instance_id")
    if expected_instance is not None and instance != expected_instance:
        issues.append(f"{label}: {expected_operation} ran in a different instance")
    if expected_generation is not None and generation != expected_generation:
        issues.append(
            f"{label}: {expected_operation} generation={generation!r} != {expected_generation!r}"
        )
    return issues


def _check_same_request_witness(
    receipt: dict[str, Any],
    *,
    target: str,
    zero_target: str,
    expected_calls: int,
    expected_stage: int,
) -> tuple[bool, list[str]]:
    """Check the merged witness summary against the per-rank evidence.

    ``expected_calls`` is the frozen per-rank count, so the merged aggregate of a
    multi-rank receipt must equal ``expected_calls`` times the number of
    participants. The merged witness inherits the rank and PID of one real
    participant, which the per-rank binding has already validated.
    """
    issues: list[str] = []
    if receipt.get("code") != "ok":
        issues.append(f"check receipt code={receipt.get('code')!r} != 'ok'")
        return False, issues
    details = receipt.get("details") or {}
    witnesses = details.get("witnesses") or {}
    participants = details.get("participants") or {}
    identities = {
        (part.get("rank"), part.get("pid")) for part in participants.values() if part
    }
    on_path = witnesses.get(target)
    off_path = witnesses.get(zero_target)
    if not isinstance(on_path, dict):
        issues.append(f"missing on-path witness for {target}")
    else:
        if on_path.get("hit") is not True or on_path.get("calls") != expected_calls * len(
            participants
        ):
            issues.append(
                f"on-path witness hit={on_path.get('hit')} calls={on_path.get('calls')} "
                f"(expected True, {expected_calls} per rank x {len(participants)} ranks)"
            )
        if on_path.get("stage_id") != expected_stage:
            issues.append(
                f"on-path witness stage_id={on_path.get('stage_id')!r} != {expected_stage!r}"
            )
        if (on_path.get("rank"), on_path.get("pid")) not in identities:
            issues.append(
                f"on-path witness rank/pid={(on_path.get('rank'), on_path.get('pid'))!r} "
                "is not one of the participants"
            )
    if not isinstance(off_path, dict):
        issues.append(f"missing off-path zero witness for {zero_target}")
    else:
        if off_path.get("hit") is not False or off_path.get("calls") != 0:
            issues.append(
                f"off-path witness hit={off_path.get('hit')} calls={off_path.get('calls')} "
                "(expected False, 0)"
            )
        if off_path.get("stage_id") != expected_stage:
            issues.append(
                f"off-path witness stage_id={off_path.get('stage_id')!r} != {expected_stage!r}"
            )
        if (off_path.get("rank"), off_path.get("pid")) not in identities:
            issues.append(
                f"off-path witness rank/pid={(off_path.get('rank'), off_path.get('pid'))!r} "
                "is not one of the participants"
            )
    return len(issues) == 0, issues


def _observed_rank_calls(receipt: dict[str, Any], target: str) -> int | None:
    """Per-rank on-path count of one receipt, or None when the ranks disagree."""
    participants = (receipt.get("details") or {}).get("participants") or {}
    counts = []
    for part in participants.values():
        value = ((part or {}).get("witnesses") or {}).get(target)
        if type(value) is not int:
            return None
        counts.append(value)
    if not counts or len(set(counts)) != 1:
        return None
    return counts[0]


def _cross_arm_consistency(arms: dict[str, dict[str, Any]]) -> list[str]:
    """Require every arm to declare the same backend and frozen topology.

    Archives produced before the runner recorded these fields replay unchanged:
    a field no arm records is not a mismatch. ``_multi_rank_topology_issues``
    separately refuses that compatibility path for a multi-rank bundle.
    """
    issues: list[str] = []
    for key in ("device_prefix", "topology"):
        recorded = {arm: doc.get(key) for arm, doc in arms.items() if doc.get(key) is not None}
        if not recorded:
            continue
        silent = [arm for arm, doc in arms.items() if doc.get(key) is None]
        if silent:
            issues.append(f"{key}: arms {silent} do not record it while {sorted(recorded)} do")
            continue
        rendered = {arm: json.dumps(value, sort_keys=True) for arm, value in recorded.items()}
        if len(set(rendered.values())) > 1:
            issues.append(
                f"{key} differs across arms: "
                + ", ".join(f"{arm}={rendered[arm]}" for arm in sorted(rendered))
            )
    return issues


_HOT_CHECK_STEPS = ("base", "noop", "after_noop_undo", "visible", "restored")


def _arm_check_receipts(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Every check receipt one arm carries, across its cold receipt and hot phases."""
    found = [doc.get("check_receipt")]
    for step in _HOT_CHECK_STEPS:
        entry = doc.get(step)
        found.append(entry.get("receipt") if isinstance(entry, dict) else None)
    return [item for item in found if isinstance(item, dict)]


def _is_multi_rank(receipt: dict[str, Any]) -> bool:
    """True when one receipt proves more than one participating rank."""
    details = receipt.get("details") or {}
    if len(details.get("participants") or {}) > 1:
        return True
    witnesses = details.get("witnesses")
    if not isinstance(witnesses, dict):
        return False
    return any(
        isinstance(item, dict)
        and isinstance(item.get("expected_ranks"), list)
        and len(item["expected_ranks"]) > 1
        for item in witnesses.values()
    )


def _declared_rank_count(doc: dict[str, Any]) -> int:
    """Ranks one arm's own startup record booted, independent of its receipts."""
    workers = (doc.get("startup") or {}).get("workers")
    return len(workers) if isinstance(workers, list) else 0


def _startup_workers(doc: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], list[str]]:
    """Rank -> worker record of one arm's own startup record, plus its problems.

    ``startup.workers`` is the readiness frame the runner accepted, so it proves
    which ranks the arm actually booted; a legacy single-rank archive records
    only ``startup.worker``. A rank is trusted only when its worker carries an
    integer rank and a positive PID, and a repeated rank proves nothing.
    """
    startup = doc.get("startup")
    if not isinstance(startup, dict):
        return {}, []
    workers = startup.get("workers")
    if not isinstance(workers, list):
        single = startup.get("worker")
        workers = [single] if isinstance(single, dict) else []
    by_rank: dict[int, dict[str, Any]] = {}
    problems: list[str] = []
    for worker in workers:
        rank = worker.get("rank") if isinstance(worker, dict) else None
        pid = worker.get("pid") if isinstance(worker, dict) else None
        if type(rank) is not int or type(pid) is not int or pid <= 0:
            problems.append(
                f"startup worker rank={rank!r} pid={pid!r} does not carry an integer rank "
                "and a positive pid"
            )
            continue
        if rank in by_rank:
            problems.append(f"startup workers repeat rank {rank}")
            continue
        by_rank[rank] = worker
    return by_rank, problems


def _arm_is_multi_rank(doc: dict[str, Any]) -> bool:
    """True when one arm proves more than one rank, by its receipts or its startup."""
    return any(_is_multi_rank(receipt) for receipt in _arm_check_receipts(doc)) or (
        _declared_rank_count(doc) > 1
    )


def _multi_rank_startup_rank_set_issues(
    arms: dict[str, dict[str, Any]],
) -> list[tuple[str, str]]:
    """Bind every multi-rank arm's booted rank set to the frozen topology rank set.

    ``_declared_rank_count`` only decided whether the bundle was multi-rank, and
    the expected rank set came from ``num_gpus`` alone, so an archive whose
    startup booted four workers while its recorded topology and receipts both say
    two replayed as consistent. The runner enforces ``len(workers) == num_gpus``
    when it records the startup, so a disagreement is an inconsistent or edited
    archive. An arm whose topology is not verifiable is left to
    ``_multi_rank_topology_issues`` rather than reported twice.

    Every issue is returned with the arm it refuses, so a per-arm trial row can
    carry the failure of the arm it names instead of keying on the message.
    """
    issues: list[tuple[str, str]] = []
    for arm, doc in arms.items():
        ranks, problems = _startup_workers(doc)
        issues.extend((arm, f"startup: arm {arm} {problem}") for problem in problems)
        if not _arm_is_multi_rank(doc):
            continue
        topology = doc.get("topology")
        if not (
            isinstance(topology, dict)
            and type(topology.get("num_gpus")) is int
            and topology["num_gpus"] >= 1
        ):
            continue
        expected = list(range(topology["num_gpus"]))
        if sorted(ranks) != expected:
            issues.append(
                (
                    arm,
                    f"startup: arm {arm} booted ranks {sorted(ranks)} != {expected} from the "
                    "frozen topology num_gpus; the startup rank set must equal the frozen "
                    "topology rank set",
                )
            )
    return issues


def _multi_rank_topology_issues(arms: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Require a verifiable frozen topology on every arm of a multi-rank bundle.

    The independent expected-rank-set check derives its expectation from
    ``topology.num_gpus``, so a multi-rank receipt that omits ``topology`` would
    skip that check entirely. The missing-field compatibility path is therefore
    allowed only for a bundle confirmed to be a legacy single-rank archive: no
    receipt may carry more than one participant or expect more than one rank, and
    no arm may have booted more than one worker.

    Every issue is returned with the arm it refuses, so a per-arm trial row can
    carry the failure of the arm it names instead of keying on the message.
    """
    multi_rank = any(_arm_is_multi_rank(doc) for doc in arms.values())
    if not multi_rank:
        return []
    issues: list[tuple[str, str]] = []
    for arm, doc in arms.items():
        topology = doc.get("topology")
        if (
            isinstance(topology, dict)
            and type(topology.get("num_gpus")) is int
            and topology["num_gpus"] >= 1
        ):
            continue
        issues.append(
            (
                arm,
                f"topology: arm {arm} does not record a verifiable topology (a mapping with a "
                "positive integer num_gpus) although the bundle is multi-rank; the independent "
                "expected-rank-set check has no expectation without it",
            )
        )
    return issues


def _cold_parent_launch_issues(
    arms: dict[str, dict[str, Any]], cold_parents: tuple[str, ...]
) -> list[tuple[str, str]]:
    """Refuse cold parents that were served by one boot instead of separate cold starts.

    Counting ``cold-parent-N`` directories proves nothing about independence: N
    requests served by one boot clear any floor, and the pairs derived from them
    then measure request-to-request variation instead of cold-start variation.
    Every cold receipt retains the launch identity of the Box instance the arm
    ran in, so two arms sharing one ``identity.instance_id`` are the same boot.
    ``activation_id`` / ``generation`` are reported with it but do not prove a
    fresh boot on their own, because one boot re-activates in place (the hot arm
    does exactly that across its five phases), and ``host_clock.kernel_boot_id``
    is a property of the machine, not of the arm. Independence is deliberately
    not keyed on the media: two independent cold starts may legitimately decode
    to identical bytes.

    Every issue is returned with the arm it refuses, so a per-arm trial row can
    carry the failure of the arm it names instead of keying on the message.
    """
    issues: list[tuple[str, str]] = []
    booted: dict[str, str] = {}
    for arm in cold_parents:
        receipt = arms[arm].get("check_receipt") or {}
        instance = (receipt.get("identity") or {}).get("instance_id")
        activation, generation = _activation(receipt)
        if not isinstance(instance, str) or not instance:
            issues.append(
                (
                    arm,
                    f"launch: arm {arm} records no instance identity; its cold start cannot be "
                    "shown independent of the other cold parents",
                )
            )
            continue
        first = booted.setdefault(instance, arm)
        if first != arm:
            issues.append(
                (
                    arm,
                    f"launch: arm {arm} ran in the same instance {instance!r} as {first} "
                    f"(activation {activation!r}, generation {generation!r}); a second request "
                    "on one boot is not an independent cold parent",
                )
            )
    return issues


def _cold_parent_request_issues(
    arms: dict[str, dict[str, Any]],
    cold_parents: tuple[str, ...],
    *,
    require_recorded: bool = False,
) -> list[tuple[str, str]]:
    """Refuse a cold parent that was generated from a different recorded request.

    ``run_cold_arm`` records the ``/v1/videos/sync`` fields each arm was served,
    so a parent generated under another seed, prompt or step count would widen
    the frozen rule with variation that is not cold-start variation. The
    reference is the first cold parent, the arm every hot and candidate
    comparison already uses. An archive that records no request at all states
    nothing to compare and replays unchanged; an arm that records one while a
    sibling does not is a gap rather than a match.

    ``require_recorded`` is the new CUDA calibration, declared by the caller and
    never inferred from the bundle: it demands more cold parents than the legacy
    two-arm replay, so its pairs must be shown to come from one frozen input and
    an arm that records no request, or records an empty one, is refused instead
    of replaying. An archive cannot satisfy it by omitting the fields, because
    the requirement comes from the declared floor and not from what the bundle
    happens to carry.

    Every issue is returned with the arm it refuses, so a per-arm trial row can
    carry the failure of the arm it names instead of keying on the message.
    """
    recorded = {arm: arms[arm].get("request_fields") for arm in cold_parents}
    present = [arm for arm in cold_parents if isinstance(recorded[arm], dict)]
    if not present and not require_recorded:
        return []
    issues: list[tuple[str, str]] = []
    reference_arm = cold_parents[0]
    reference = recorded[reference_arm]
    for arm in cold_parents:
        fields = recorded[arm]
        if not isinstance(fields, dict) or (require_recorded and not fields):
            issues.append(
                (
                    arm,
                    (
                        f"request: arm {arm} records no frozen generation request although this "
                        "calibration requires every cold parent to record one; the cold-to-cold "
                        "pairs cannot be shown to come from one frozen input"
                    )
                    if require_recorded
                    else (
                        f"request: arm {arm} records no generation request while {present} do; "
                        "its input cannot be compared with the other cold parents"
                    ),
                )
            )
            continue
        if not isinstance(reference, dict):
            continue
        differing = sorted(
            key
            for key in set(fields) | set(reference)
            if key not in fields or key not in reference or fields[key] != reference[key]
        )
        if differing:
            rendered = ", ".join(
                f"{key}={fields.get(key)!r} != {reference.get(key)!r}" for key in differing
            )
            issues.append(
                (
                    arm,
                    f"request: arm {arm} was generated from a different request than "
                    f"{reference_arm}: {rendered}",
                )
            )
    return issues


def _cold_parent_code_hash_issues(
    arms: dict[str, dict[str, Any]],
    cold_parents: tuple[str, ...],
    agreed_parent_hash: Any,
) -> list[tuple[str, str]]:
    """Attribute a parent code-hash mismatch to the parent that carries it.

    ``checks["code_hash_restored"]`` compares every cold parent with
    ``cold-parent-1`` and refuses the bundle without naming an arm, so the parent
    that actually disagrees still replayed as ``pass`` / ``verified``. The
    reference is the hot arm's ``parent_code_hash``, the parent code the rollback
    restores, so a parent whose own receipt disagrees with it is the arm the
    refusal belongs to.

    Every issue is returned with the arm it refuses, so a per-arm trial row can
    carry the failure of the arm it names instead of keying on the message.
    """
    return [
        (
            arm,
            f"code_hash: arm {arm} records {arms[arm].get('code_hash')!r} != the agreed hot "
            f"parent code_hash {agreed_parent_hash!r}",
        )
        for arm in cold_parents
        if arms[arm].get("code_hash") != agreed_parent_hash
    ]


def _refuse_cold_parents(
    arm_names: tuple[str, ...],
    *,
    check: str,
    message: str,
    issues: list[tuple[str, str]],
    expected_calls: int,
    expected_calls_source: str,
    timing: dict[str, Any],
    timing_issues: list[tuple[str, str]],
) -> dict[str, Any]:
    """Refuse the bundle before any parity rule is derived from its cold parents.

    The floor, the launch identity and the recorded generation request all
    qualify the cold parents themselves, so a bundle that fails one of them must
    not freeze a rule at all. Every arm's row carries the bundle-level refusal
    and the arms it names carry their own, so no trial row replays as ``pass``
    while the bundle is refused.

    ``timing`` / ``timing_issues`` keep the paired switch artefact and its own
    refusals in this report as well, so a bundle refused here is written to
    ``trials.jsonl`` with the same artefact every other refused bundle carries
    instead of an empty one.
    """
    timing_failures = {
        arm: [issue for named, issue in timing_issues if named == arm] for arm in arm_names
    }
    return {
        "verified": False,
        "expected_on_path_calls": expected_calls,
        "expected_calls_source": expected_calls_source,
        "parity_rule": {},
        "rollback_verdict": "unattributable",
        "paired_switch_timing": timing,
        "checks": {check: False, "paired_switch_timing": not timing_issues},
        "arm_checks": {
            arm: {check: False, "paired_switch_timing": not timing_failures[arm]}
            for arm in arm_names
        },
        "arm_failures": {
            arm: [
                message,
                *(issue for named, issue in issues if named == arm),
                *timing_failures[arm],
            ]
            for arm in arm_names
        },
        "comparisons": {},
        "failures": [
            message,
            *(issue for _, issue in issues),
            *(issue for _, issue in timing_issues),
        ],
    }


def _attribute_bundle_issues(
    cross_arm_issues: list[str],
    per_arm_issues: dict[str, list[tuple[str, str]]],
    arm_names: tuple[str, ...],
) -> tuple[dict[str, list[str]], dict[str, dict[str, bool]]]:
    """Split bundle-level refusals into the per-arm rows each one invalidates.

    A cross-arm refusal invalidates the whole bundle, so it reaches every arm's
    row; a per-arm refusal reaches only the row of the arm it names. The per-arm
    check map mirrors the bundle-level checks, so a failing bundle-level check
    cannot be dropped by a row whose own message filter never sees its text.

    ``arm_names`` carries every arm this bundle has, so an extra cold parent
    gets its own row instead of being silently dropped from the report.
    """
    failures = {arm: list(cross_arm_issues) for arm in arm_names}
    checks = {
        arm: {
            **dict.fromkeys(per_arm_issues, True),
            "cross_arm_backend_topology": not cross_arm_issues,
        }
        for arm in arm_names
    }
    for name, issues in per_arm_issues.items():
        for arm, issue in issues:
            failures[arm].append(issue)
            checks[arm][name] = False
    return failures, checks


def _is_timing_number(value: Any) -> bool:
    """True when a receipt field is a real number a timing can be read from.

    ``bool`` subclasses ``int``, so ``isinstance(True, (int, float))`` is True and a
    receipt recording ``startup_s: true`` would read as one second while
    ``startup_s: false`` reads as zero. A boolean is a flag, never a measurement,
    so every timing guard refuses one here instead of reading it as a number.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _paired_switch_timing(
    arms: dict[str, dict[str, Any]],
    arm_names: tuple[str, ...],
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Derive the cold-start and hot-switch timings from the arm receipts.

    The two sides are separate measurements and are never divided by each other.
    Cold restart is the ``cold-candidate`` arm's own ``startup_s``: the wall time
    the runner measured from constructing ``Box(lab)`` to a ready service, so a
    fresh process paying worker start and model load. Hot switch is the hot arm's
    in-flight drain window, from the drain install's own ``started_monotonic`` to
    ``settled_monotonic``: the interval a resident instance spends between the
    admission gate closing and the new activation settling. That window includes
    waiting for the in-flight lease to drain, so it bounds the switch from above
    instead of isolating the switch itself.

    The pair is not like-for-like and is not a recovery comparison: the two sides
    start from different events and neither ends at a request succeeding, and no
    receipt records a first successful probe after a shared trigger on both arms.
    ``recovery_comparison`` records that in the artefact, and no ratio of the two
    is emitted. The useful numbers are the drain/settle split of the hot window
    and the spread of ``startup_s`` across the arms that boot a service, because a
    single sample of either side is not a measurement of the campaign.

    Returns the artefact plus the ``(arm, refusal)`` pairs that keep it from being
    a complete, self-consistent measurement. A side the bundle does not record is
    emitted as ``None`` and refused, never substituted from another measurement.
    A timing structure that is not an object is one of those refusals and never an
    exception: the caller derives the timing before the cold-parent gates, so a
    raise here would lose the refusal those gates must still write.

    ``arm_names`` is every arm this bundle carries, not the frozen six: a bundle
    with more than two cold parents boots a service for each of them, so those
    cold starts belong in the spread instead of being dropped from the report.
    ``cold_restart_s`` is unaffected and stays the cold-candidate arm's own value.
    """
    issues: list[tuple[str, str]] = []
    artefact: dict[str, Any] = {
        "cold_restart_source": "cold-candidate/evidence.json:startup_s",
        "hot_switch_source": (
            "hot/evidence.json:inflight_drain.drain_window"
            "[settled_monotonic-started_monotonic]"
        ),
        "cold_restart_measures": (
            "a fresh process from Box(lab) construction to a ready service, "
            "including worker start and model load"
        ),
        "hot_switch_measures": (
            "a resident instance from the admission gate closing to the new "
            "activation settling, including the wait for the in-flight lease to drain"
        ),
        "recovery_comparison": False,
        "cold_restart_s": None,
        "hot_switch_s": None,
        "hot_drain_wait_s": None,
        "hot_settle_s": None,
        "cold_startup_s_by_arm": {},
        "cold_startup_spread_s": {"min": None, "max": None},
    }

    cold_restart_s = (arms.get("cold-candidate") or {}).get("startup_s")
    if (
        not _is_timing_number(cold_restart_s)
        or not math.isfinite(cold_restart_s)
        or cold_restart_s <= 0
    ):
        issues.append(
            (
                "cold-candidate",
                "paired_switch_timing: cold-candidate records no positive finite startup_s",
            )
        )
    else:
        artefact["cold_restart_s"] = cold_restart_s

    # Every arm that boots a service records its own cold ``startup_s``. The spread
    # over those cold starts is the useful cold figure; an arm that records no
    # usable startup is simply absent from it, and nothing here ever feeds
    # ``cold_restart_s``, which stays the cold-candidate arm's own value.
    startup_by_arm: dict[str, Any] = {}
    for arm in arm_names:
        startup_s = (arms.get(arm) or {}).get("startup_s")
        if _is_timing_number(startup_s) and math.isfinite(startup_s) and startup_s > 0:
            startup_by_arm[arm] = startup_s
    artefact["cold_startup_s_by_arm"] = startup_by_arm
    if startup_by_arm:
        artefact["cold_startup_spread_s"] = {
            "min": min(startup_by_arm.values()),
            "max": max(startup_by_arm.values()),
        }

    drain = (arms.get("hot") or {}).get("inflight_drain") or {}
    window = (drain.get("drain_window") if isinstance(drain, dict) else drain) or {}
    if not isinstance(window, dict):
        # An archive whose timing structure is not an object cannot be read at
        # all, and this helper runs before the cold-parent gates: raising here
        # would lose the refusal those gates must still write. Refuse the hot arm
        # and leave every duration empty instead.
        issues.append(
            (
                "hot",
                "paired_switch_timing: hot inflight_drain.drain_window is not an object",
            )
        )
        return artefact, issues
    started = window.get("started_monotonic")
    drained = window.get("leases_drained_monotonic")
    settled = window.get("settled_monotonic")
    if not all(
        _is_timing_number(mark) and math.isfinite(mark)
        for mark in (started, drained, settled)
    ):
        issues.append(
            (
                "hot",
                "paired_switch_timing: hot drain_window records no finite "
                "started/leases_drained/settled monotonic marks",
            )
        )
    elif not started <= drained <= settled:
        issues.append(
            (
                "hot",
                "paired_switch_timing: hot drain_window is not ordered "
                "started <= leases_drained <= settled",
            )
        )
    else:
        # Finite marks do not make a finite interval: two extreme floats subtract
        # to ``inf``, and ``inf > 0`` would read as a positive interval. Derive the
        # total and both halves first, then validate the derived values as well.
        hot_switch_s = settled - started
        hot_drain_wait_s = drained - started
        hot_settle_s = settled - drained
        if not all(
            math.isfinite(duration)
            for duration in (hot_switch_s, hot_drain_wait_s, hot_settle_s)
        ):
            issues.append(
                (
                    "hot",
                    "paired_switch_timing: hot drain_window durations are not finite",
                )
            )
        elif hot_switch_s <= 0:
            issues.append(
                ("hot", "paired_switch_timing: hot drain_window is not a positive interval")
            )
        else:
            artefact["hot_switch_s"] = hot_switch_s
            artefact["hot_drain_wait_s"] = hot_drain_wait_s
            artefact["hot_settle_s"] = hot_settle_s

    return artefact, issues


def audit_pilot_bundle(
    root_dir: Path,
    *,
    decoder: Callable[[str | Path], DecodedMedia] = decode_mp4_with_pyav,
    expected_calls: int | None = None,
    min_cold_parents: int = _LEGACY_COLD_PARENT_MINIMUM,
) -> dict[str, Any]:
    """Audit the frozen pilot arms plus every extra cold parent, and return a verdict.

    ``min_cold_parents`` is the floor on how many independent ``cold-parent-N``
    arms the bundle must carry. It defaults to two so the Ascend #937 archive and
    every two-parent bundle replay unchanged; the CUDA contract of #1138 raises
    it to four. The six frozen arm names stay required either way. A floor above
    the legacy two is a new CUDA calibration, so every cold parent must then
    record its frozen generation request: the pairs such a bundle derives cannot
    be shown to come from one frozen input when no arm records one.
    """
    root = Path(root_dir)
    arm_names = _bundle_arms(root)
    missing_arms = [
        arm for arm in REQUIRED_ARMS if not (root / arm / "evidence.json").is_file()
    ]
    if missing_arms:
        return {
            "verified": False,
            "rollback_verdict": "unattributable",
            "missing_arms": missing_arms,
            "checks": {},
            "arm_checks": {arm: {} for arm in arm_names},
            "arm_failures": {arm: [] for arm in arm_names},
            "failures": [f"missing evidence.json for arms: {missing_arms}"],
        }

    arms = {arm: _load_json(root / arm / "evidence.json") for arm in arm_names}
    cold_parents = tuple(arm for arm in arm_names if arm.startswith(_COLD_PARENT_PREFIX))
    cold1 = arms["cold-parent-1"]
    hot, cold_cand = arms["hot"], arms["cold-candidate"]
    graph_ref, fault_iso = arms["graph-refusal"], arms["fault-isolation"]
    timing, timing_issues = _paired_switch_timing(arms, arm_names)

    target = cold1["target"]
    zero_target = cold1["zero_target"]
    if expected_calls is None:
        observed_calls = _observed_rank_calls(cold1.get("check_receipt", {}), target)
        expected_calls = observed_calls if isinstance(observed_calls, int) else 0
        expected_calls_source = "cold-parent-1"
    else:
        expected_calls_source = "cli"

    if len(cold_parents) < min_cold_parents:
        # Too few independent cold parents cannot derive a rule this contract
        # accepts, so the whole bundle is refused and every arm's row carries it.
        message = (
            f"bundle carries {len(cold_parents)} cold-parent arm(s) {list(cold_parents)} but "
            f"--min-cold-parents {min_cold_parents} requires at least {min_cold_parents}"
        )
        timing_failures = {
            arm: [issue for named, issue in timing_issues if named == arm] for arm in arm_names
        }
        return {
            "verified": False,
            "expected_on_path_calls": expected_calls,
            "expected_calls_source": expected_calls_source,
            "parity_rule": {},
            "rollback_verdict": "unattributable",
            "paired_switch_timing": timing,
            "checks": {
                "cold_parent_minimum": False,
                "paired_switch_timing": not timing_issues,
            },
            "arm_checks": {
                arm: {
                    "cold_parent_minimum": False,
                    "paired_switch_timing": not timing_failures[arm],
                }
                for arm in arm_names
            },
            "arm_failures": {arm: [message, *timing_failures[arm]] for arm in arm_names},
            "comparisons": {},
            "failures": [message, *(issue for _, issue in timing_issues)],
        }

    launch_issues = _cold_parent_launch_issues(arms, cold_parents)
    if launch_issues:
        # A repeated boot is refused before the rule is derived, so the pairs the
        # bundle would otherwise freeze never measure request-to-request variation.
        return _refuse_cold_parents(
            arm_names,
            check="cold_parent_independent",
            message=(
                "cold parents are not independent cold starts: "
                + "; ".join(issue for _, issue in launch_issues)
            ),
            issues=launch_issues,
            expected_calls=expected_calls,
            expected_calls_source=expected_calls_source,
            timing=timing,
            timing_issues=timing_issues,
        )

    request_issues = _cold_parent_request_issues(
        arms,
        cold_parents,
        require_recorded=min_cold_parents > _LEGACY_COLD_PARENT_MINIMUM,
    )
    if request_issues:
        # A parent generated from another request is refused before calibration, so
        # its variation is never frozen as a cold-start tolerance. A raised floor
        # also refuses a parent that records no request at all, because that
        # calibration has no other proof of one frozen input.
        return _refuse_cold_parents(
            arm_names,
            check="cold_parent_request_fields",
            message=(
                "cold parents were not generated from one request: "
                + "; ".join(issue for _, issue in request_issues)
            ),
            issues=request_issues,
            expected_calls=expected_calls,
            expected_calls_source=expected_calls_source,
            timing=timing,
            timing_issues=timing_issues,
        )

    failures: list[str] = []
    checks: dict[str, Any] = {}

    consistency_issues = _cross_arm_consistency(arms)
    checks["cross_arm_backend_topology"] = not consistency_issues
    failures.extend(consistency_issues)

    topology_issues = _multi_rank_topology_issues(arms)
    checks["multi_rank_topology_recorded"] = not topology_issues
    failures.extend(issue for _, issue in topology_issues)

    startup_rank_issues = _multi_rank_startup_rank_set_issues(arms)
    checks["multi_rank_startup_rank_set"] = not startup_rank_issues
    failures.extend(issue for _, issue in startup_rank_issues)

    hsdp_issues = _hsdp_topology_issues(arms)
    checks["hsdp_topology_consistent"] = not hsdp_issues
    failures.extend(issue for _, issue in hsdp_issues)

    checks["paired_switch_timing"] = not timing_issues
    failures.extend(issue for _, issue in timing_issues)

    arm_failures, arm_checks = _attribute_bundle_issues(
        consistency_issues,
        {
            "multi_rank_topology_recorded": topology_issues,
            "multi_rank_startup_rank_set": startup_rank_issues,
            "hsdp_topology_consistent": hsdp_issues,
            "paired_switch_timing": timing_issues,
        },
        arm_names,
    )

    # 1. Bind every decoded media file to its recorded SHA-256 before decoding.
    media_bindings: dict[str, tuple[Any, str, Any]] = {
        arm: (arms[arm].get("mp4_path"), f"{arm}.mp4", arms[arm].get("mp4_sha256"))
        for arm in cold_parents
    }
    media_bindings.update(
        {
            "cold-candidate": (
                cold_cand.get("mp4_path"),
                "cold-candidate.mp4",
                cold_cand.get("mp4_sha256"),
            ),
            "hot.base": (
                hot["base"].get("mp4_path"),
                "hot_parent.mp4",
                hot["base"].get("mp4_sha256"),
            ),
            "hot.noop": (
                hot["noop"].get("mp4_path"),
                "hot_noop.mp4",
                hot["noop"].get("mp4_sha256"),
            ),
            "hot.after_noop_undo": (
                hot["after_noop_undo"].get("mp4_path"),
                "hot_after_noop_undo.mp4",
                hot["after_noop_undo"].get("mp4_sha256"),
            ),
            "hot.visible": (
                hot["visible"].get("mp4_path"),
                "hot_visible.mp4",
                hot["visible"].get("mp4_sha256"),
            ),
            "hot.restored": (
                hot["restored"].get("mp4_path"),
                "hot_restored.mp4",
                hot["restored"].get("mp4_sha256"),
            ),
            "hot.inflight": (
                hot["inflight_drain"].get("inflight_mp4_path"),
                "inflight_old_activation.mp4",
                hot["inflight_drain"].get("inflight_mp4_sha256"),
            ),
            "hot.post_settle": (
                hot["inflight_drain"].get("post_settle_mp4_path"),
                "post_settle_new_activation.mp4",
                hot["inflight_drain"].get("post_settle_mp4_sha256"),
            ),
        }
    )
    media_issues: list[str] = []
    media_paths: dict[str, Path] = {}
    for label, (recorded_path, fallback_name, expected_sha) in media_bindings.items():
        arm_dir, _, _filename = label.partition(".")
        resolved = root / arm_dir / fallback_name
        if not resolved.is_file() and recorded_path:
            resolved = Path(recorded_path)
        media_paths[label] = resolved
        if not _is_sha256_hex(expected_sha):
            media_issues.append(f"{label}: missing or invalid recorded sha256")
        elif not resolved.is_file():
            media_issues.append(f"{label}: media file not found at {resolved}")
        else:
            actual_sha = _sha256_file(resolved)
            if actual_sha != expected_sha.lower():
                media_issues.append(
                    f"{label}: sha256 {actual_sha} does not match recorded {expected_sha}"
                )
    if media_issues:
        # An unbound capture invalidates the whole bundle, not one arm: no parity
        # rule can be derived from media whose bytes are absent or unverified, so
        # every arm's trial row must carry the refusal instead of replaying as
        # pass. The per-arm check map mirrors the bundle-level check above.
        return {
            "verified": False,
            "expected_on_path_calls": expected_calls,
            "expected_calls_source": expected_calls_source,
            "parity_rule": {},
            "rollback_verdict": "unattributable",
            "paired_switch_timing": timing,
            "checks": {
                "media_digest_binding": False,
                "paired_switch_timing": not timing_issues,
            },
            "arm_checks": {
                arm: {**arm_checks[arm], "media_digest_binding": False} for arm in arm_names
            },
            "arm_failures": {
                arm: list(media_issues) + arm_failures[arm] for arm in arm_names
            },
            "comparisons": {},
            "failures": media_issues + [issue for _, issue in timing_issues],
        }

    # 1b. Bind every check receipt to its media bytes, stage, participant and activation.
    binding_issues: list[str] = []
    activations: dict[str, tuple[str | None, int | None]] = {}

    def _worker_of(doc: dict[str, Any], label: str) -> dict[str, Any]:
        worker = (doc.get("startup") or {}).get("worker") or {}
        if not isinstance(worker.get("stage_id"), int) or not isinstance(worker.get("rank"), int):
            binding_issues.append(f"{label}: startup worker is missing stage/rank")
            return {"stage_id": -1, "rank": -1, "pid": -1}
        return worker

    receipt_map: dict[str, tuple[dict[str, Any], dict[str, Any], str]] = {
        arm: (arms[arm]["check_receipt"], arms[arm], arm) for arm in cold_parents
    }
    receipt_map.update(
        {
            "cold-candidate": (cold_cand["check_receipt"], cold_cand, "cold-candidate"),
            "hot.base": (hot["base"]["receipt"], hot, "hot.base"),
            "hot.noop": (hot["noop"]["receipt"], hot, "hot.noop"),
            "hot.after_noop_undo": (
                hot["after_noop_undo"]["receipt"],
                hot,
                "hot.after_noop_undo",
            ),
            "hot.visible": (hot["visible"]["receipt"], hot, "hot.visible"),
            "hot.restored": (hot["restored"]["receipt"], hot, "hot.restored"),
        }
    )
    output_request_ids: dict[str, str] = {}
    for media_key, (receipt, doc, label) in receipt_map.items():
        worker = _worker_of(doc, label)
        issues, activation, generation, output_request_id = _check_receipt_binding(
            receipt,
            label=label,
            media_sha256=media_bindings[media_key][2] or "",
            expected_stage=int(worker.get("stage_id", -1)),
            expected_rank=int(worker.get("rank", -1)),
            expected_pid=int(worker.get("pid", -1)),
            target=target,
            zero_target=zero_target,
            expected_calls=expected_calls,
            startup_workers=_startup_workers(doc)[0],
            topology=doc.get("topology"),
        )
        binding_issues.extend(issues)
        activations[media_key] = (activation, generation)
        if output_request_id is not None:
            if output_request_id in output_request_ids:
                binding_issues.append(
                    f"{label}: output request id reused by {output_request_ids[output_request_id]}"
                )
            else:
                output_request_ids[output_request_id] = label

    hot_instance = (hot["base"]["receipt"].get("identity") or {}).get("instance_id")
    if not isinstance(hot_instance, str) or not hot_instance:
        binding_issues.append("hot.base: check receipt has no instance identity")
        hot_instance = None
    else:
        for media_key in (
            "hot.noop",
            "hot.after_noop_undo",
            "hot.visible",
            "hot.restored",
        ):
            receipt = receipt_map[media_key][0]
            instance = (receipt.get("identity") or {}).get("instance_id")
            if instance != hot_instance:
                binding_issues.append(
                    f"{media_key}: check ran in a different instance than hot.base"
                )

    hot_activations = [activations[key][1] for key in (
        "hot.base",
        "hot.noop",
        "hot.after_noop_undo",
        "hot.visible",
        "hot.restored",
    )]
    if None in hot_activations or len(set(hot_activations)) != len(hot_activations):
        binding_issues.append("hot: check phases do not use distinct activations")
    elif hot_activations != sorted(hot_activations):
        binding_issues.append("hot: check activations are not monotonic across phases")

    visible_generation = activations["hot.visible"][1]
    operations = (
        ("hot.noop_install", hot.get("noop_install"), "install", "hot.noop", hot_instance, None),
        (
            "hot.noop_uninstall",
            hot.get("noop_uninstall"),
            "uninstall",
            "hot.after_noop_undo",
            hot_instance,
            None,
        ),
        (
            "hot.visible_install",
            hot.get("visible_install"),
            "install",
            "hot.visible",
            hot_instance,
            None,
        ),
        ("hot.visible_uninstall", hot.get("visible_uninstall"), "uninstall", "hot.restored",
         hot_instance, None),
        (
            "hot.state_reset",
            hot.get("state_reset"),
            "reset_state",
            None,
            hot_instance,
            visible_generation + 1 if visible_generation is not None else None,
        ),
    )
    for label, receipt, operation, activation_key, instance, generation in operations:
        expected_activation = (
            activations[activation_key][0] if activation_key is not None else None
        )
        expected_generation = (
            activations[activation_key][1]
            if activation_key is not None and generation is None
            else generation
        )
        binding_issues.extend(
            _operation_binding(
                receipt,
                label=label,
                expected_operation=operation,
                expected_activation=expected_activation,
                expected_instance=instance,
                expected_generation=expected_generation,
            )
        )

    m_cold = {arm: decoder(media_paths[arm]) for arm in cold_parents}
    m_cold1 = m_cold["cold-parent-1"]
    m_cold_cand = decoder(media_paths["cold-candidate"])
    rule = derive_parity_rule(
        [m_cold[arm] for arm in cold_parents], require_video=True, require_audio=True
    )

    comparisons: dict[str, Any] = {}

    def _compare(label: str, ref: DecodedMedia, media_key: str) -> bool:
        cand = decoder(media_paths[media_key])
        metrics = compare_decoded_media(ref, cand, require_video=True, require_audio=True)
        ok, reasons = evaluate_parity(metrics, rule, require_video=True, require_audio=True)
        comparisons[label] = {
            "pass": ok,
            "reasons": reasons,
            "metrics": metrics.to_dict(),
        }
        return ok

    def _cold_label(ref_arm: str, cand_arm: str) -> str:
        return (
            f"cold_parent_{ref_arm.removeprefix(_COLD_PARENT_PREFIX)}"
            f"_vs_{cand_arm.removeprefix(_COLD_PARENT_PREFIX)}"
        )

    # Every cold-to-cold pair the rule was derived from is replayed against it, so
    # an extra cold parent is compared instead of only widening the tolerances.
    cold_pair_ok = True
    for index, ref_arm in enumerate(cold_parents):
        for cand_arm in cold_parents[index + 1 :]:
            cold_pair_ok = (
                _compare(_cold_label(ref_arm, cand_arm), m_cold[ref_arm], cand_arm)
                and cold_pair_ok
            )
    hot_base_ok = _compare("hot_parent_vs_cold_parent", m_cold1, "hot.base")
    noop_ok = _compare("hot_noop_vs_cold_parent", m_cold1, "hot.noop")
    noop_undo_ok = _compare("hot_after_noop_undo_vs_cold_parent", m_cold1, "hot.after_noop_undo")
    noop_operation_ok = not any(
        issue.startswith(
            (
                "hot.noop_install",
                "hot.noop_uninstall",
                "hot.noop:",
                "hot.after_noop_undo:",
            )
        )
        for issue in binding_issues
    )
    control_ok = noop_ok and noop_undo_ok and noop_operation_ok

    hot_vis_ok = _compare("hot_visible_vs_cold_candidate", m_cold_cand, "hot.visible")
    restored_raw_ok = _compare("hot_restored_vs_cold_parent", m_cold1, "hot.restored")
    inflight_ok = _compare("inflight_old_vs_cold_parent", m_cold1, "hot.inflight")
    post_settle_ok = _compare("post_settle_new_vs_cold_candidate", m_cold_cand, "hot.post_settle")

    # Mandatory rollback attribution rule from #937: the no-op control and the
    # restored code hash are both required before the rollback may be "pass".
    # The verdict itself is finalized after the code hash check below.

    vis_vs_parent = compare_decoded_media(
        m_cold1,
        decoder(media_paths["hot.visible"]),
        require_video=True,
        require_audio=True,
    )
    vis_changed = (not vis_vs_parent.video_bit_exact) or (not vis_vs_parent.audio_bit_exact)

    checks["media_digest_binding"] = True
    checks["check_receipt_binding"] = len(binding_issues) == 0
    checks["cold_baseline_parity"] = cold_pair_ok
    checks["hot_parent_parity"] = hot_base_ok
    checks["noop_control_passed"] = control_ok
    checks["hot_visible_matches_cold_candidate"] = hot_vis_ok
    checks["visible_patch_changed_output"] = vis_changed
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
    failures.extend(binding_issues)

    # 2. Witness, effective eager, code_hash restoration, and same-request zero witness.
    witness_issues: list[str] = []
    if expected_calls <= 0:
        witness_issues.append(f"expected_calls must be positive, got {expected_calls}")

    for arm_name in (*cold_parents, "cold-candidate"):
        arm_doc = arms[arm_name]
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
        )
        if not ok_w:
            witness_issues.extend(f"hot.{step_name}: {e}" for e in w_errs)

    code_hashes_valid = all(
        _is_sha256_hex(value)
        for value in (
            hot.get("parent_code_hash"),
            hot.get("restored_code_hash"),
            *(arms[arm].get("code_hash") for arm in cold_parents),
            cold_cand.get("code_hash"),
        )
    )
    code_restored = (
        code_hashes_valid
        and all(arms[arm].get("code_hash") == cold1.get("code_hash") for arm in cold_parents)
        and hot.get("parent_code_hash") == hot.get("restored_code_hash")
        and hot.get("parent_code_hash") == cold1.get("code_hash")
        and cold_cand.get("code_hash") != cold1.get("code_hash")
    )
    checks["code_hashes_present"] = code_hashes_valid
    checks["witnesses_valid"] = len(witness_issues) == 0
    checks["code_hash_restored"] = code_restored
    if witness_issues:
        failures.extend(witness_issues)
    if not code_hashes_valid:
        failures.append("code_hash receipts missing or not sha256 digests")
    if not code_restored:
        failures.append("code_hash restoration or candidate code_hash divergence failed")
    code_hash_issues = _cold_parent_code_hash_issues(
        arms, cold_parents, hot.get("parent_code_hash")
    )
    for arm, issue in code_hash_issues:
        # The bundle-level refusal above names no arm, so the parent that actually
        # disagrees must be attributed here or its trial row replays as ``pass``.
        arm_failures[arm].append(issue)
        arm_checks[arm]["code_hash_restored"] = False
        failures.append(issue)

    # Rollback is "pass" only when the media control and the restored code hash
    # both hold; a failed no-op control stays "unattributable".
    rollback_verdict = (
        "unattributable"
        if not control_ok
        else ("pass" if restored_raw_ok and code_restored else "fail")
    )
    checks["rollback_verdict"] = rollback_verdict
    if rollback_verdict != "pass":
        failures.append(f"rollback_verdict={rollback_verdict!r} (expected 'pass')")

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
    inflight_answered = dr.get("inflight_answered_monotonic")
    drain_order_ok = (
        same_host_clock
        and _is_timing_number(srv_in)
        and _is_timing_number(srv_post)
        and _is_timing_number(inflight_answered)
        and _is_timing_number(dw.get("started_monotonic"))
        and _is_timing_number(dw.get("leases_drained_monotonic"))
        and _is_timing_number(dw.get("settled_monotonic"))
        and probe.get("status") == 503
        and _is_timing_number(probe.get("sent_monotonic"))
        and _is_timing_number(probe.get("answered_monotonic"))
        and srv_in < dw["started_monotonic"]
        and dw["started_monotonic"] <= dw["leases_drained_monotonic"]
        and dw["started_monotonic"] <= inflight_answered <= dw["leases_drained_monotonic"]
        and dw["started_monotonic"] <= probe["sent_monotonic"]
        and probe["sent_monotonic"] <= probe["answered_monotonic"]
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
        (arms[a].get("cleanup_proof") or {}).get("domain_empty") is True for a in arm_names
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
        "expected_calls_source": expected_calls_source,
        "parity_rule": rule.to_dict(),
        "rollback_verdict": rollback_verdict,
        "paired_switch_timing": timing,
        "checks": checks,
        "arm_checks": arm_checks,
        "arm_failures": arm_failures,
        "comparisons": comparisons,
        "failures": failures,
    }


_INDEX_EXCLUDED = {"receipt_index.json", "full_audit.json"}


def _bundle_path(value: Any, root: Path) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def build_receipt_index(root_dir: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Build an immutable, path-relative index of a pilot run bundle.

    Run this after every file in the bundle is final. The index records the bytes that
    exist when it is written, so generating it before a replay rewrites results/ leaves
    a stale digest that readers cannot reproduce.
    """
    root = Path(root_dir)
    files, excluded = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if path.name in _INDEX_EXCLUDED:
            excluded.append(relative)
            continue
        files.append(
            {
                "path": relative,
                "size": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    arms = {}
    for arm in _bundle_arms(root):
        doc = _load_json(root / arm / "evidence.json")
        arms[arm] = {
            "target": doc.get("target"),
            "zero_target": doc.get("zero_target"),
            "code_hash": doc.get("code_hash"),
            "mp4_file": _bundle_path(doc.get("mp4_path"), root),
            "mp4_sha256": doc.get("mp4_sha256"),
            "device_prefix": doc.get("device_prefix"),
            "topology": doc.get("topology"),
            "environment": doc.get("environment"),
        }
    return {
        "run": root.name,
        "files": files,
        "excluded": excluded,
        "arms": arms,
        "audit": {
            "verified": report["verified"],
            "rollback_verdict": report["rollback_verdict"],
            "parity_rule": report["parity_rule"],
            "failures": report["failures"],
        },
    }


SCOPE = "single-stage single-card eager MiniMax-H3 T2VA via /v1/videos/sync"
LIMITS = (
    "One exclusive Ascend 910B1 card; multi-card, multi-stage and ACLGraph paths are not covered.",
    "Media and runtime logs are archived outside Git; the repository keeps the audit, index and "
    "summary.",
    "Host paths and the host name are redacted in the published archive.",
)


def _arm_result(
    arm: str, doc: dict[str, Any], report: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Derive one arm's own verdict plus every bundle-level refusal that reaches it.

    ``arm_failures`` carries the bundle-level refusals this arm is answerable
    for: the ones naming it, and the ones that invalidate the whole bundle.
    ``arm_checks`` mirrors the bundle-level checks per arm, so a failing
    bundle-level check reaches the row it names without a message filter.

    ``failures`` is required. ``arm_failures`` and ``arm_checks`` are optional:
    a report that omits either map, or omits this arm from it, attributes
    nothing to that arm, so a hand-built report that predates the structural
    attribution still derives a verdict instead of raising ``KeyError``.
    """
    failures = report["failures"]
    attributed = report.get("arm_failures", {}).get(arm, [])
    arm_checks = report.get("arm_checks", {}).get(arm, {})
    cleanup = (doc.get("cleanup_proof") or {}).get("domain_empty") is True
    if arm == "graph-refusal":
        ok = doc.get("refused_code") == "restart_required" and cleanup and not attributed
        return ok, [f for f in failures if "graph_refusal" in f] + attributed
    if arm == "fault-isolation":
        ok = (
            doc.get("isolated_after_timeout") is True
            and doc.get("isolated_public_http_status") == 503
            and (doc.get("cleanup_before_respawn") or {}).get("domain_empty") is True
            and (doc.get("respawn_receipt") or {}).get("code") == "ok"
            and (doc.get("post_respawn_models") or {}).get("code") == "ok"
            and doc.get("cleanup_ok") is True
            and cleanup
            and not attributed
        )
        reasons = [f for f in failures if "fault_isolation" in f or "domain_empty" in f]
        return ok, reasons + attributed
    if arm == "hot":
        reasons = [
            f
            for f in failures
            if f.startswith("hot")
            or "rollback" in f
            or "code_hash" in f
            or "witness" in f
        ]
        reasons = list(dict.fromkeys(reasons + attributed))
        checks = report["checks"]
        hot_checks = (
            "hot_parent_parity",
            "noop_control_passed",
            "hot_visible_matches_cold_candidate",
            "visible_patch_changed_output",
            "inflight_old_matches_cold_parent",
            "post_settle_matches_cold_candidate",
            "inflight_drain_503_order",
        )
        failed_checks = [name for name in hot_checks if checks.get(name) is not True]
        failed_checks += [name for name, passed in arm_checks.items() if passed is not True]
        if doc.get("async_videos_route_status") != 404:
            failed_checks.append("async_videos_route_status")
        if (doc.get("recoverable_refusal") or {}).get("code") not in {
            "restart_required",
            "invalid_request",
            "binding_mismatch",
        }:
            failed_checks.append("recoverable_refusal")
        if (doc.get("post_refusal_models") or {}).get("code") != "ok":
            failed_checks.append("post_refusal_models")
        if not cleanup:
            failed_checks.append("cleanup_proof.domain_empty")
        ok = (
            report["rollback_verdict"] == "pass"
            and not reasons
            and not failed_checks
        )
        return ok, reasons + [f"hot check failed: {name}" for name in failed_checks]
    reasons = [
        f
        for f in failures
        if arm in f or ("cold_baseline_parity" in f and arm.startswith("cold-parent"))
    ]
    reasons = list(dict.fromkeys(reasons + attributed))
    ok = (doc.get("check_receipt") or {}).get("code") == "ok" and cleanup and not reasons
    return ok, reasons


def _replay_rows(root: Path, report: dict[str, Any], archive_id: str) -> list[dict[str, Any]]:
    rows = []
    for arm in _bundle_arms(root):
        doc = _load_json(root / arm / "evidence.json")
        worker = (doc.get("startup") or {}).get("worker") or {}
        ok, reasons = _arm_result(arm, doc, report)
        rows.append(
            {
                "id": arm,
                "status": "pass" if ok else "fail",
                "conclusion": "verified" if ok else "; ".join(reasons[:2]) or "arm checks failed",
                "artifact_id": archive_id,
                "source_record": f"{arm}/evidence.json",
                "configuration": {
                    "stage_id": worker.get("stage_id"),
                    "rank": worker.get("rank"),
                    "enforce_eager": worker.get("enforce_eager"),
                    "diffusion_use_graph": worker.get("diffusion_use_graph"),
                },
                "paired_switch_timing": report.get("paired_switch_timing", {}),
            }
        )
    return rows


def replay_summary(root: Path, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "campaign": root.name,
        "verdict": "PASS" if report["verified"] else "FAIL",
        "scope": SCOPE,
        "verified": report["verified"],
        "rollback_verdict": report["rollback_verdict"],
        "checks": report["checks"],
        "comparisons": len(report["comparisons"]),
        "parity_rule_mode": report["parity_rule"].get("mode"),
        "expected_on_path_calls": report["expected_on_path_calls"],
        "expected_calls_source": report["expected_calls_source"],
        "paired_switch_timing": report.get("paired_switch_timing", {}),
        "failures": report["failures"],
        "limits": list(LIMITS),
    }


def write_replay_results(
    root_dir: Path, report: dict[str, Any], out_dir: Path, archive_id: str
) -> None:
    """Write the verifier-contract trial index and summary from receipts alone."""
    root = Path(root_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = _replay_rows(root, report, archive_id)
    (out / "trials.jsonl").write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out / "summary.json").write_text(
        json.dumps(replay_summary(root, report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit #937 vLLM-Omni Ascend 910B1 pilot bundle")
    parser.add_argument("--root", required=True, help="Pilot run directory containing arm folders")
    parser.add_argument("--output", help="Optional path to write JSON audit report")
    parser.add_argument(
        "--index-out",
        help="Optional path to write the path-relative receipt index (sha256 of every file)",
    )
    parser.add_argument(
        "--results-dir",
        help="Optional directory to write trials.jsonl and summary.json for verifier replay",
    )
    parser.add_argument(
        "--archive-id",
        default="",
        help="Archive identifier recorded in each trial (defaults to the root directory name)",
    )
    parser.add_argument(
        "--expected-calls",
        type=int,
        default=None,
        help="Frozen per-rank on-path call count; defaults to the cold-parent-1 observation",
    )
    parser.add_argument(
        "--min-cold-parents",
        type=int,
        default=_LEGACY_COLD_PARENT_MINIMUM,
        help=(
            "Minimum number of independent cold-parent-N arms the bundle must carry "
            "(default: 2, so the #937 Ascend archive replays unchanged); the CUDA "
            "acceptance contract of #1138 requires 4, and any floor above 2 also "
            "requires every cold parent to record its frozen generation request"
        ),
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    report = audit_pilot_bundle(
        root, expected_calls=args.expected_calls, min_cold_parents=args.min_cold_parents
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8", newline="\n")
    if args.results_dir:
        write_replay_results(root, report, Path(args.results_dir), args.archive_id or root.name)
    if args.index_out:
        index = build_receipt_index(root, report)
        Path(args.index_out).write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    print(rendered)
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
