import sys
from collections import Counter
from itertools import chain
from pathlib import Path
from unittest.mock import Mock, patch


def frames(case, fault):
    inventory = dict(usable=[1, 2, 3, 4], reserved=[0], free=4)
    schedule = dict(case=case["id"], stage="schedule", initial=inventory, preempted=[])
    output = dict(case=case["id"], stage="output", cancel=None, aborted=[], confirmation=None)
    first = dict(blocks={"A": [1]}, refs={"1": 1}, free=3)
    start = dict(schedule, **first, batch=1, counts={"A": 2}, total=2, computed={"A": 2},
                 admitted=["A"], waiting=["B"],
                 rows={"A": dict(start=0, prompt=[1, 2, 3], added=[1])})
    if fault in ("rows", "computed"):
        start[fault].clear()
    yield start
    yield dict(output, **first, batch=1, emitted={}, outputs={"A": [], "B": []},
               states={"A": "active", "B": "waiting"})
    share = fault != "untriggered"
    blocks = [1, 3] if share else [4, 3]
    if fault == "alias":
        blocks = [1, 2]
    if fault == "overwrite":
        blocks = [1, 1]
    refs = Counter(str(block) for block in [1, 2, *blocks])
    counts = {"A": 1, "B": 1 if share else 3}
    rows = {"A": dict(start=2, cursor=0, added=[2]),
            "B": dict(start=2 if share else 0, prompt=[1, 2, 4], added=blocks)}
    yield dict(schedule, batch=2, counts=counts, total=sum(counts.values()), rows=rows,
               computed={"A": 3, "B": 3}, admitted=["B"], waiting=[],
               blocks={"A": [1, 2], "B": blocks}, refs=dict(refs), free=4 - len(refs))
    last = dict(blocks={"B": blocks}, refs={str(b): 1 for b in blocks}, free=2)
    yield dict(output, **last, batch=2, emitted={"A": [[7], "length"], "B": [[8], None]},
               outputs={"A": [7], "B": [8]}, states={"A": "length", "B": "active"})
    yield dict(schedule, **last, batch=3, counts={"B": 1}, total=1, computed={"B": 4},
               admitted=[], waiting=[], rows={"B": dict(start=3, cursor=1, added=[])})
    finished = dict(case=case["id"], batch=3, blocks={}, refs={}, free=4,
                    outputs={"A": [7], "B": [8, 9]}, states={"A": "length", "B": "length"})
    yield output | finished | {"emitted": {"B": [[9], "length"]}}
    yield dict(finished, stage="drained", emitted={}, live=[], pending=False, reset=True,
               restored=inventory)


def main(candidate, baseline, result, target, fault):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kv_precheck

    if (candidate / "engine.py").read_bytes() == (baseline / "engine.py").read_bytes():
        fault = "none"

    def collect(*args):
        if fault == "timeout":
            raise TimeoutError()
        requests = {
            "A": dict(prompt=[1, 2, 3], tokens=[7], priority=0, arrival_time=1.0),
            "B": dict(prompt=[1, 2, 4], tokens=[8, 9], priority=0, arrival_time=1.0),
        }
        common = dict(policy="priority", slots=2, budget=4, block_size=2, capacity=4,
                      seed=0, max_steps=4, requests=requests)
        cases = [dict(common, id="shared", trigger="shared_prefix"),
                 dict(common, id="release", trigger="shared_release")]
        channel = Mock()
        events = (frames(case, fault if case["id"] == target else None) for case in cases)
        channel.receive.side_effect = chain([{}], *events)
        observed = kv_precheck.admission.check(channel, cases, {})
        return cases, {"observations": observed}

    with patch.object(kv_precheck, "collect", collect):
        return kv_precheck.precheck(candidate, baseline, result)


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:4]), *sys.argv[4:]))
