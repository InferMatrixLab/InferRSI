"""Record only target executions observed during an admitted workload."""

import sys
from collections.abc import Callable
from time import monotonic


def observe(workload: Callable, payload: object, targets: dict) -> dict:
    codes = {
        id(binding.function.__code__): (name, binding.function.__globals__)
        for name, binding in targets.items()
    }
    hits = dict.fromkeys(targets, 0)
    prior_profile = sys.getprofile()

    def profile(frame, event, arg):
        target = codes.get(id(frame.f_code))
        if event == "call" and target is not None and frame.f_globals is target[1]:
            hits[target[0]] += 1
        if prior_profile is not None:
            prior_profile(frame, event, arg)

    started = monotonic()
    sys.setprofile(profile)
    try:
        output = workload(payload)
    finally:
        sys.setprofile(prior_profile)
    return {
        "output": output,
        "elapsed_seconds": monotonic() - started,
        "witnesses": {name: {"hit": count > 0, "calls": count} for name, count in hits.items()},
    }
