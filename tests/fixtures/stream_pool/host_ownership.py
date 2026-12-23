"""Drive the ledger and receipt writer with a partially observed schedule."""

import sys
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_kv

from inferrsi.harness.manager.stream_pool import admission


def evaluate(*_):
    if (candidate / "engine.py").read_bytes() == (baseline / "engine.py").read_bytes():
        return "PASS", "baseline"
    requests = {k: dict(prompt=p, tokens=[9], priority=0, arrival_time=1.0)
                for k, p in (("A", [1, 2]), ("B", [3, 4]))}
    case = dict(id="shared", trigger="shared_prefix", allow_untriggered=True, physical=True,
                policy="priority", slots=2, budget=4, block_size=2, capacity=4,
                seed=0, max_steps=4, requests=requests)
    block = {"alias": 1, "reserved": 0, "foreign": 5}.get(mapping, 2)
    blocks = {"A": [1], "B": [block]}
    refs = {"1": 2} if block == 1 else {"1": 1, str(block): 1}
    rows = {k: dict(start=0, prompt=v["prompt"], added=blocks[k]) for k, v in requests.items()}
    event = dict(case="shared", stage="schedule", batch=1, counts={"A": 2, "B": 2},
                 total=4, computed={"A": 2, "B": 2}, admitted=["A", "B"], waiting=[],
                 preempted=[], blocks=blocks, refs=refs, free=4 - len(refs), rows=rows,
                 linked=True, free_ids=[3, 4], cached_ids=[1, 2],
                 initial=dict(usable=[1, 2, 3, 4], reserved=[0], free=4, linked=True,
                              free_ids=[1, 2, 3, 4], cached_ids=[]))
    events = [{}]
    if mapping == "refs":
        refs["2"] = 2
    elif mapping == "free":
        event["free"] += 1
    elif mapping == "queue":
        event["free_ids"].pop()
    elif mapping == "resume":
        case.update(trigger="resume", capacity=2)
        for request in requests.values():
            request["tokens"].append(10)
        event.update(initial=dict(usable=[1, 2], reserved=[0], free=2, linked=True,
                                  free_ids=[1, 2], cached_ids=[]), free=0, free_ids=[])
        first = dict(case="shared", stage="output", batch=1, cancel=None, aborted=[],
                     confirmation=None, free=0, refs=refs, blocks=blocks,
                     linked=True, free_ids=[], cached_ids=[1, 2],
                     states={"A": "active", "B": "active"}, outputs={"A": [9], "B": [9]},
                     emitted={"A": [[9], None], "B": [[9], None]})
        evict = dict(event, batch=2, preempted=["B"], waiting=["B"], admitted=[],
                     counts={"A": 1}, total=1, computed={"A": 3}, blocks={"A": [1, 2]},
                     cached_ids=[1],
                     rows={"A": dict(start=2, cursor=1, added=[2])})
        second = dict(first, batch=2, free=2, refs={}, blocks={}, free_ids=[2, 1], cached_ids=[1],
                      states={"A": "length", "B": "preempted"}, outputs={"A": [9, 10], "B": [9]},
                      emitted={"A": [[10], "length"]})
        events.extend([event, first, evict, second])
        event = dict(event, batch=3, admitted=[], counts={"B": 3}, total=3, computed={"B": 3},
                     cached_ids=[2],
                     blocks={"B": [2, 1]}, rows={"B": dict(start=0, cursor=1, added=[2, 1],
                                                          resume=[3, 4, 9])})
    for field in gap.split(","):
        del event[field]["B"]
    channel = Mock()
    channel.receive.side_effect = [*events, event]
    observations = admission.check(channel, [case], {})
    return host_kv.assess([case], observations["cases"])


if __name__ == "__main__":
    candidate, baseline, result = map(Path, sys.argv[1:4])
    mapping, gap = sys.argv[4:6]
    with patch.object(host_kv, "evaluate", evaluate):
        sys.exit(host_kv.precheck(candidate, baseline, result, continue_on_coverage=True))
