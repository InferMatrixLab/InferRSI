"""Compose Harness parallel-round orchestration with Benchmark v0 gates.

Harness owns prepare / submit / serve / close scheduling. This package binds the
legacy assess port and backend-specific device qualification for the Manager.
"""

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from inferrsi.apps.host.platforms import (
    PLATFORM_QUALIFIERS,
    PLATFORM_RESERVATION_ENV,
    get_platform_qualifier,
)
from inferrsi.apps.host.platforms.cuda import qualify_devices
from inferrsi.apps.legacy.evaluation import run_rules
from inferrsi.benchmark.legacy_run_v0 import evaluate as _evaluate
from inferrsi.contracts import RunSpec

_JOINT_COMPOSITION = "joint-replica-pairs"


def _resolve_qualification(round_dir: Path) -> tuple[Callable | None, str | None, str | None]:
    """Resolve ``(qualify_devices, device_env_var, rejection_reason)`` from ``round-plan.json``.

    Plans omitting ``backend`` or setting ``backend == "cuda"`` keep existing CUDA
    default semantics (including module-level ``qualify_devices`` monkeypatches).
    Non-CUDA plans must name a registered backend, declare ``device_model``, and
    bind ``env[device_env_var] == "{device}"`` so workers receive the exact reserved
    device map qualified by the coordinator; otherwise they fail closed before any
    device lease or ledger entry is allocated.
    """
    plan_path = round_dir / "round-plan.json"
    if not plan_path.is_file():
        return qualify_devices, PLATFORM_RESERVATION_ENV["cuda"], None
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return qualify_devices, PLATFORM_RESERVATION_ENV["cuda"], None
    if not isinstance(plan, dict) or "backend" not in plan or plan["backend"] is None:
        return qualify_devices, PLATFORM_RESERVATION_ENV["cuda"], None

    raw_backend = plan["backend"]
    if type(raw_backend) is not str or not raw_backend.strip():
        return None, None, "round plan backend must be a non-empty string"
    plan_backend = raw_backend.strip()
    if plan_backend == "cuda":
        return qualify_devices, PLATFORM_RESERVATION_ENV["cuda"], None
    if plan_backend not in PLATFORM_QUALIFIERS:
        return None, None, f"Device qualification is not supported for backend: {plan_backend}"

    qualifier, device_env_var = get_platform_qualifier(plan_backend)
    device_model = plan.get("device_model")
    if not isinstance(device_model, str) or not device_model.strip():
        return None, None, f"{plan_backend} parallel-round plan requires device_model"
    env = plan.get("env")
    if not isinstance(env, dict) or env.get(device_env_var) != "{device}":
        return (
            None,
            None,
            f"{plan_backend} parallel-round plan must set env[{device_env_var!r}] = '{{device}}'",
        )
    return qualifier, device_env_var, None


def make_assess(spec: RunSpec) -> Callable:
    """Bind v0 gates for one ``RunSpec``; the returned port matches ``runner.run_experiment``."""
    rules = run_rules(spec)

    def assess(baseline, candidate, validation, integrity, error):
        return _evaluate(
            rules, baseline, candidate, validation, integrity, run_error=error
        )

    return assess


def serve_ticket(
    round_dir: Path,
    ticket: str,
    incumbent: Path,
    *,
    backend,
    now: datetime | None = None,
    clock=None,
) -> dict:
    """Serve one ticket with the v0 assess composition."""
    from inferrsi.harness.manager import serve_parallel_ticket

    qualifier, device_env_var, rejection = _resolve_qualification(round_dir)
    if rejection is not None:
        return {"ticket": ticket, "status": "rejected", "reason": rejection}
    return serve_parallel_ticket(
        round_dir,
        ticket,
        incumbent,
        backend=backend,
        make_assess=make_assess,
        qualify_devices=qualifier,
        device_env_var=device_env_var,
        now=now,
        clock=clock,
    )


def close_round(
    round_dir: Path,
    incumbent: Path,
    *,
    backend,
    now: datetime | None = None,
    clock=None,
) -> dict:
    """Close one round with the v0 assess composition."""
    from inferrsi.harness.manager import close_parallel_round

    qualifier, device_env_var, rejection = _resolve_qualification(round_dir)
    if rejection is not None:
        return {
            "status": "refused",
            "composition": _JOINT_COMPOSITION,
            "reason": rejection,
        }
    return close_parallel_round(
        round_dir,
        incumbent,
        backend=backend,
        make_assess=make_assess,
        qualify_devices=qualifier,
        device_env_var=device_env_var,
        now=now,
        clock=clock,
    )
