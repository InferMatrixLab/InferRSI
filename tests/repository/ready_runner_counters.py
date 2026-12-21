"""Best-effort Linux snapshots for Ready's parallel pytest and report upload.

Only group_* measures the current cgroup v2. VM ticks and pressure stall
information include unrelated tasks. A missing or reset counter gives null.
"""

import json
import os
import time
from pathlib import Path


def _read(path):
    try:
        return path.read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return ""


def _number(text):
    return int(text) if text.isascii() and text.isdecimal() and len(text) <= 20 else None


def _pressure(path, kind):
    for line in _read(path).splitlines():
        if line.startswith(kind + " "):
            for field in line.split():
                if field.startswith("total="):
                    return _number(field.removeprefix("total="))
    return None


def _group(proc, mount):
    for line in _read(proc / "self/cgroup").splitlines():
        if line.startswith("0::/"):
            relative = Path(line[4:])
            if not relative.anchor and ".." not in relative.parts:
                return mount / relative
    return None


def _fields(path):
    fields = {}
    for line in _read(path).splitlines():
        parts = line.split()
        if len(parts) == 2:
            fields[parts[0]] = _number(parts[1])
    return fields


def snapshot(proc=Path("/proc"), mount=Path("/sys/fs/cgroup")):
    counters = {
        "vm_cpu_some_usec": _pressure(proc / "pressure/cpu", "some"),
        "vm_io_some_usec": _pressure(proc / "pressure/io", "some"),
        "vm_io_full_usec": _pressure(proc / "pressure/io", "full"),
    }
    # First eight fields through steal. Guest time already counts toward user and nice.
    cpu = _read(proc / "stat").partition("\n")[0].split()
    ticks = [_number(value) for value in cpu[1:9]]
    if cpu[:1] != ["cpu"] or len(ticks) != 8 or None in ticks:
        ticks = [None] * 8
    counters.update(
        vm_total_ticks=sum(ticks) if None not in ticks else None,
        vm_idle_ticks=ticks[3], vm_iowait_ticks=ticks[4], vm_steal_ticks=ticks[7],
    )

    group = _group(proc, mount)
    inode = quota = period = None
    stats = {}
    counters["group_local_throttled_usec"] = None
    if group is not None:
        try:
            inode = group.stat().st_ino
        except OSError:
            pass
        limit = _read(group / "cpu.max").split()
        if len(limit) == 2:
            quota = "max" if limit[0] == "max" else _number(limit[0])
            period = _number(limit[1])
        stats = _fields(group / "cpu.stat")
        # Local runqueue throttling can also reflect limits imposed by ancestors.
        counters["group_local_throttled_usec"] = _fields(group / "cpu.stat.local").get(
            "throttled_usec"
        )
    for key in ("usage_usec", "nr_periods", "nr_throttled", "throttled_usec"):
        counters["group_" + key] = stats.get(key)

    return {
        "monotonic_usec": time.monotonic_ns() // 1000,
        "group_inode": inode, "quota_usec": quota, "period_usec": period,
        "counters": counters,
    }


def interval(start, end):
    same = start["group_inode"] is not None and start["group_inode"] == end["group_inode"]
    elapsed = end["monotonic_usec"] - start["monotonic_usec"]
    result = {"elapsed_usec": elapsed if elapsed > 0 else None, "same_group": same}
    for key, b in end["counters"].items():
        a = start["counters"].get(key)
        valid = elapsed > 0 and a is not None and b is not None and b >= a
        if key.startswith("group_") and not same:
            valid = False
        result[key] = b - a if valid else None
    return result


def main():
    current = snapshot()
    encoded = json.dumps(current, sort_keys=True, separators=(",", ":"))
    print("Runner snapshot", encoded)
    previous = os.environ.get("READY_COUNTER_START")
    if previous is None:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print("snapshot=" + encoded, file=output)
    elif previous:
        print("Runner delta", json.dumps(interval(json.loads(previous), current), sort_keys=True))
    else:
        print("Runner delta unavailable (missing start)")


if __name__ == "__main__":
    main()
