"""Single-device batch replay shared by CPU screening estimators."""

from ....records import service_io as io


def window_ms(window, table, batches, *, timeline=None):
    """Advance a single virtual device through one equal-work request window."""
    remaining = dict(enumerate(window["requests"]))
    if any(
        type(r["length"]) is not int
        or r["length"] < 1
        or not io.finite_number(r.get("arrival_ms", 0))
        or r.get("arrival_ms", 0) < 0
        for r in remaining.values()
    ):
        raise ValueError("Invalid request window")
    now = 0.0
    covered = True
    for batch in batches:
        if (
            not isinstance(batch, list)
            or not batch
            or not all(type(i) is int and i in remaining for i in batch)
        ):
            raise ValueError("Invalid batch")
        if len(set(batch)) != len(batch):
            raise ValueError("Duplicate request")
        rows = [remaining.pop(i) for i in batch]
        lengths = [r["length"] for r in rows]
        start = max(now, max(r.get("arrival_ms", 0) for r in rows))
        cost = next(
            (
                row["ms"]
                for row in table
                if row["phase"] == window["phase"]
                and row["prefix"] == window.get("prefix", 0)
                and row["lengths"] == lengths
            ),
            None,
        )
        if not io.positive_number(cost):
            covered = False
            continue
        now = start + cost
        if timeline is not None:
            timeline.append((now, cost, batch))
    if remaining or not batches:
        raise ValueError("Incomplete window")
    if not covered:
        return None
    if not io.positive_number(now):
        raise ValueError("Invalid duration")
    return now
