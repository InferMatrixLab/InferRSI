"""Drive the real ledger and receipt writer with one partially observed schedule."""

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
    case = dict(id="shared", trigger="shared_prefix", allow_untriggered=True,
                policy="priority", slots=2, budget=4, block_size=2, capacity=4,
                seed=0, max_steps=4, requests=requests)
    blocks = {"A": [1], "B": [1 if alias else 2]}
    refs = {"1": 2} if alias else {"1": 1, "2": 1}
    rows = {k: dict(start=0, prompt=v["prompt"], added=blocks[k]) for k, v in requests.items()}
    event = dict(case="shared", stage="schedule", batch=1, counts={"A": 2, "B": 2},
                 total=4, computed={"A": 2, "B": 2}, admitted=["A", "B"], waiting=[],
                 preempted=[], blocks=blocks, refs=refs, free=4 - len(refs), rows=rows,
                 initial=dict(usable=[1, 2, 3, 4], reserved=[0], free=4))
    for field in gap.split(","):
        del event[field]["B"]
    channel = Mock()
    channel.receive.side_effect = [{}, event]
    observations = admission.check(channel, [case], {})
    return host_kv.assess([case], observations["cases"])


if __name__ == "__main__":
    candidate, baseline, result = map(Path, sys.argv[1:4])
    alias, gap = sys.argv[4] == "alias", sys.argv[5]
    with patch.object(host_kv, "evaluate", evaluate):
        sys.exit(host_kv.precheck(candidate, baseline, result, continue_on_coverage=True))
