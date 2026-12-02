"""Run and observe one owned Ascend container on the Docker host."""

import fcntl
import re
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

IDLE = re.compile(r"No process in device|No running processes")
HBM = re.compile(r"HBM Usage Rate.*?:\s*(\d+)")
DEVICE_PID = re.compile(r"Process id:\s*(\d+)")
MEMBER_PID = re.compile(r"^\s*(\d+)\s+\S+\s*$", re.M)
DRIVER_PATHS = (
    "/usr/local/Ascend/driver",
    "/usr/local/dcmi",
    "/etc/ascend_install.info",
    "/etc/hdcBasic.cfg",
    "/etc/sys_version.conf",
    "/var/dmp_daemon",
    "/var/slogd",
)


def command(*argv, check=True):
    return subprocess.run(argv, text=True, capture_output=True, check=check, timeout=90)


def bind(source, target, readonly=True):
    if any(ch in str(source) for ch in ',"\n'):
        raise ValueError("Docker bind paths must not contain commas, quotes or newlines")
    spec = f"type=bind,src={source},dst={target}"
    return ["--mount", spec + (",readonly" if readonly else "")]


def create_args(cards, workspace, model, stage):
    devices = [f"/dev/davinci{card}" for card in cards]
    devices.extend(("/dev/davinci_manager", "/dev/hisi_hdc"))
    devices.extend(str(path) for path in Path("/dev/uburma").glob("*") if path.is_char_device())
    if Path("/dev/ummu/tid").is_char_device():
        devices.append("/dev/ummu/tid")
    args = [
        "docker",
        "create",
        "--init",
        "--network",
        "none",
        "--shm-size",
        "2g" if len(cards) == 1 else "4g",
        "--label",
        "inferrsi.ascend-replay=1",
    ]
    for device in devices:
        args.extend(("--device", device))
    for path in DRIVER_PATHS:
        if Path(path).exists() or path in DRIVER_PATHS[:2]:
            args.extend(bind(path, path))
    return args + bind(workspace, "/work") + bind(model, "/model") + bind(stage, "/result", False)


@contextmanager
def lock_cards(cards, prefix):
    prefix.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ExitStack() as stack:
        for card in sorted(set(cards)):
            lock = stack.enter_context(prefix.with_name(f"{prefix.name}{card}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"physical card {card} is locked by another replay") from exc
        yield


def sample(npu_smi, cards, kind):
    return "\n".join(
        command(*npu_smi, "info", "-t", kind, "-i", str(card)).stdout for card in cards
    )


def wait_idle(npu_smi, cards, baseline=None):
    consecutive = 0
    for _ in range(30):
        processes = sample(npu_smi, cards, "proc-mem")
        memory = sample(npu_smi, cards, "usages")
        rates = HBM.findall(memory)
        if len(rates) != len(cards):
            raise RuntimeError("npu-smi did not report an HBM rate for each requested card")
        idle = len(IDLE.findall(processes)) == len(cards) and not DEVICE_PID.search(processes)
        consecutive = consecutive + 1 if idle and (baseline is None or rates == baseline) else 0
        if consecutive == 2:
            return processes, memory
        time.sleep(2)
    raise RuntimeError(f"devices {cards} did not become idle at the required HBM baseline")


def cgroup(pid):
    return command("cat", f"/proc/{pid}/cgroup", check=False).stdout


def watch(cid, stage, cards, npu_smi, deadline):
    known = set()
    with (
        (stage / "device-window.txt").open("w") as devices,
        (stage / "memory-window.txt").open("w") as memory,
    ):
        while (
            command("docker", "inspect", "-f", "{{.State.Running}}", cid).stdout.strip() == "true"
        ):
            if time.monotonic() >= deadline:
                raise RuntimeError("container exceeded the host deadline")
            before = command("docker", "top", cid, "-eo", "pid,comm", check=False).stdout
            report = sample(npu_smi, cards, "proc-mem")
            after = command("docker", "top", cid, "-eo", "pid,comm", check=False).stdout
            known.update(MEMBER_PID.findall(before + after))
            devices.write(f"\n{before}{report}\n{after}")
            memory.write(sample(npu_smi, cards, "usages") + "\n")
            devices.flush()
            memory.flush()
            unknown = set(DEVICE_PID.findall(report)) - known
            if unknown:
                leader = command("docker", "inspect", "-f", "{{.State.Pid}}", cid).stdout.strip()
                owner_group = cgroup(leader)
                attributed = {pid for pid in unknown if owner_group and cgroup(pid) == owner_group}
                known.update(attributed)
                devices.write("".join(f"{pid} owned-cgroup\n" for pid in sorted(attributed)))
                unknown -= attributed
                if unknown:
                    latest = command("docker", "top", cid, "-eo", "pid,comm", check=False).stdout
                    known.update(MEMBER_PID.findall(latest))
                    devices.write(latest)
                    current = sample(npu_smi, cards, "proc-mem")
                    foreign = (unknown - known) & set(DEVICE_PID.findall(current))
                    if foreign:
                        (stage / "foreign-process-observed").write_text(
                            "\n".join(sorted(foreign)) + "\n"
                        )
                        raise RuntimeError("another process is using an assigned device")
                    # A process that exited during the sample cannot be attributed retrospectively.
                    # Keep the raw observations. The legacy audit applies its stricter PID check.
            time.sleep(1)


def run_container(args, stage, cards, npu_smi, seconds, before_start=None):
    processes, memory = wait_idle(npu_smi, cards)
    (stage / "device-before.txt").write_text(processes)
    (stage / "memory-before.txt").write_text(memory)
    cid = command(*args).stdout.strip()
    try:
        mapping = command(
            "docker", "inspect", "-f", "{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}", cid
        )
        (stage / "device-mapping.txt").write_text(mapping.stdout)
        if before_start:
            before_start(cid)
        command("docker", "start", cid)
        watch(cid, stage, cards, npu_smi, time.monotonic() + seconds + 40)
    finally:
        state = command("docker", "inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", cid)
        if state.stdout.startswith("running "):
            command("docker", "stop", "--time", "20", cid, check=False)
            state = command("docker", "inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", cid)
        (stage / "container-exit.txt").write_text(state.stdout)
        log = command("docker", "logs", cid, check=False)
        (stage / "container.log").write_text(log.stdout + log.stderr)
        command("docker", "rm", "-f", cid)
        if command("docker", "inspect", cid, check=False).returncode == 0:
            raise RuntimeError("owned container still exists after removal")
        (stage / "container-cleanup.txt").write_text("removed\n")
    (stage / "device-after.txt").write_text(sample(npu_smi, cards, "proc-mem"))
    (stage / "memory-after.txt").write_text(sample(npu_smi, cards, "usages"))
    processes, final_memory = wait_idle(npu_smi, cards, HBM.findall(memory))
    (stage / "device-settled.txt").write_text(processes)
    (stage / "memory-settled.txt").write_text(final_memory)
    if state.stdout.strip() != "exited 0":
        raise RuntimeError(f"validator {state.stdout.strip()}. See {stage / 'container.log'}")
