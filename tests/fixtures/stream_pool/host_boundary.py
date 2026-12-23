"""Execute only the small scheduler literals defined in the unit tests."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from stream_pool_cpu import host_kv, pressure

from inferrsi.harness.manager.stream_pool.admission import MissingEvidence


def reset_count(literal, *args, entry="schedule"):
    """Exercise the worker probe and the controller check on an in-memory fixture."""
    namespace = {}
    exec(literal.removeprefix("from vllm.v1.core.kv_cache_manager import KvCacheManager\n"),
         namespace)
    scheduler = namespace["Scheduler"]
    fixture = scheduler.__new__(scheduler)
    fixture.manager = SimpleNamespace(allocate=lambda blocks: blocks)
    engine = SimpleNamespace(connector=None, structured_output_manager=SimpleNamespace(),
                             reset_connector_cache=lambda: True)
    observer = pressure.Boundary(engine)
    fixture.connector = SimpleNamespace(reset_cache=engine.reset_connector_cache)
    try:
        getattr(fixture, entry)(*deepcopy(args))
        observation = observer.progress()
    finally:
        observer.restore()
    event = dict(stage="schedule", outputs={}, boundary=observation)
    calls = observation["running_resets"]
    if calls:
        with pytest.raises(MissingEvidence, match="unverified connector reset"):
            host_kv._boundary(event, None)
    else:
        host_kv._boundary(event, None)
    return len(calls)
