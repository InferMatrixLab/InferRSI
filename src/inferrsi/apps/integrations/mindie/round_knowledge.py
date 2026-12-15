"""Connect managed knowledge to the approved MindIE native reader."""

import math
import re
import time

from ....knowledge.atomic.channels import (
    CHANNEL_STATES,
    NOT_ENABLED,
    TIMEOUT,
    ChannelRegistry,
    ChannelRequest,
    search_channels,
)
from .context import UNIT_REFERENCE
from .navigation import MindieNavigationChannel
from .project import FIND_BACKEND


def _unit(record):
    locator = record.get("locator")
    if not isinstance(locator, str) or len(locator) > 256:
        return None
    match = UNIT_REFERENCE.fullmatch(locator)
    if match is None or record.get("revision") != match["revision"]:
        return None
    return {"locator": locator, "revision": match["revision"]}


def search_metadata(record):
    if (
        not isinstance(record, dict) or record.get("channel") != MindieNavigationChannel.name
        or record.get("backend") != FIND_BACKEND or record.get("platform") is not None
        or record.get("state") not in CHANNEL_STATES or not isinstance(record.get("items"), list)
    ):
        return None
    items = []
    if record["state"] == "ok":
        for row in record["items"]:
            unit = _unit(row) if isinstance(row, dict) else None
            if unit is None:
                continue
            score = row.get("score")
            if type(score) not in (int, float) or not -math.inf < score < math.inf:
                score = None
            items.append({**unit, "score": score})
    count = record.get("count")
    elapsed = record.get("elapsed_ms")
    return {
        "channel": record["channel"], "backend": FIND_BACKEND, "platform": None,
        "state": record["state"], "items": items,
        "count": count if type(count) is int and len(items) <= count <= 200 else None,
        "elapsed_ms": elapsed if type(elapsed) is int and elapsed >= 0 else None,
    }


def read_metadata(record):
    if not isinstance(record, dict) or record.get("channel") != MindieNavigationChannel.name:
        return None
    unit = _unit(record)
    digest = record.get("content_sha256")
    if (unit is None or record.get("status") != "delivered"
            or type(record.get("page")) is not int or record["page"] != 1
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        return None
    return {**unit, "channel": record["channel"], "page": 1, "content_sha256": digest}


class MindieRoundKnowledge:
    def __init__(self, channel):
        self.channel = channel

    def assert_current(self) -> None:
        self.channel.assert_current()

    def search(self, query, *, settings, limit, timeout):
        if timeout <= 0:
            return {"state": TIMEOUT, "items": [], "count": 0}
        if self.channel is None:
            return {"state": NOT_ENABLED, "items": [], "count": 0}
        result, = search_channels(
            ChannelRegistry([self.channel]), query, backend=FIND_BACKEND,
            limit=limit, timeout=min(8.0, timeout),
        )
        return search_metadata({
            **settings, "state": result.status.state, "elapsed_ms": result.elapsed_ms,
            "count": len(result.items), "items": [
                {"locator": hit.locator, "revision": hit.revision, "score": hit.score}
                for hit in result.items
            ],
        })

    def read(self, locator, *, revision, expected_sha256, page, timeout):
        if timeout <= 0:
            raise ValueError("MindIE read has insufficient time before the final reserve")
        if self.channel is None:
            raise ValueError("MindIE read is unavailable for this session")
        request = ChannelRequest(time.monotonic() + min(15.0, timeout))
        try:
            result = self.channel.read_page(
                locator, page=page, expected_sha256=expected_sha256,
                expected_revision=revision, request=request,
            )
        except TimeoutError:
            raise ValueError("MindIE read timed out") from None
        finally:
            request.cancel()
        return {
            **{
                key: result[key]
                for key in ("state", "locator", "revision", "text", "page", "pages")
            },
            "content_sha256": result["card_sha256"],
        }
