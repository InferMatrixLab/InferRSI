"""Synthetic contract data, not a hardware result."""

from collections.abc import Iterator

from ...records.service_io import no_fingerprints
from ...records.stream_pool.receipts import identifier, sequence


def deliveries(pool_id: str, events: object) -> Iterator[dict]:
    """Deliver one scripted input at a time, retaining misrouting, delays and retries.

    The fixture order is the only clock. A missing stage produces no implicit completion.
    """
    if not isinstance(events, list):
        raise ValueError("Expected an ordered list of events")
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Expected a stream pool event object")
        no_fingerprints(event)
        event = {"pool_id": pool_id, **event}
        identifier(event, "pool_id")
        identifier(event, "slot_id")
        sequence(event, "slot_generation")
        kind = identifier(event, "event_kind")
        if kind == "quality" and not isinstance(event.get("assessment"), dict):
            raise ValueError("Expected a synthetic assessment")
        if kind == "cleanup" and type(event.get("cleanup_verified")) is not bool:
            raise ValueError("Expected a Boolean cleanup_verified")
        yield event
