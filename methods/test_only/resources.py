"""Reservations cover future peaks. Physical headroom also accounts for the agent."""
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import subprocess

MIB = 1024 ** 2
FIELDS = ("cpu", "ram_mib", "gpu_mib")


@dataclass(frozen=True)
class Resources:
    cpu: int
    ram_mib: int
    gpu_mib: int

    @classmethod
    def requested(cls, request):
        for name in FIELDS:
            value = request.get(name)
            if type(value) is not int or value < (0 if name == "gpu_mib" else 1):
                raise ValueError("invalid resource request")
        return cls(**{k: request[k] for k in FIELDS})

    def limiting(self, need):
        limits = {k: getattr(self, k) // getattr(need, k) for k in FIELDS if getattr(need, k)}
        count = min(limits.values())
        return {"slots": count, "limited_by": [k for k, n in limits.items() if n == count]}


def capacity(budget, need, active, free, headroom):
    """active contains pairs of (reservation, measured usage) for each live worker."""
    remaining = {}
    for name, total in asdict(budget).items():
        booked = sum(getattr(res, name) for res, used in active)
        # Free memory already excludes resident pages. Subtract only unconsumed
        # reservations, per process tree, so that two simultaneous starts fit.
        pending = sum(max(0, getattr(res, name) - getattr(used, name)) for res, used in active)
        physical = getattr(free, name) - getattr(headroom, name) - pending
        remaining[name] = max(0, min(total - booked, physical))
    available = Resources(**remaining)
    return dict(budget=asdict(budget), available=remaining, request=asdict(need),
                ceiling=budget.limiting(need), now=available.limiting(need),
                waiting_for=[k for k in FIELDS if remaining[k] < getattr(need, k)])


def nvidia(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                   text=True, timeout=5).strip()


def gpu_free(uuid):
    return int(nvidia("--id=" + uuid, "--query-gpu=memory.free"))


def ram_available():
    import psutil
    available = psutil.virtual_memory().available
    # On cgroup v2, the GPU step can be inside a tighter job or allocation.
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if not line.startswith("0::/"):
            continue
        group = (root / line[4:]).resolve()
        while root in group.parents:
            try:
                maximum = (group / "memory.max").read_text().strip()
                if maximum.isdigit():
                    current = int((group / "memory.current").read_text())
                    available = min(available, int(maximum) - current)
            except FileNotFoundError:
                pass
            group = group.parent
    return max(0, available // MIB)


class Meter:
    def __init__(self, uuid):
        self.uuid = uuid
        self.cpus = sorted(os.sched_getaffinity(0))
        self.headroom = Resources(0, 2048, 2048)
        ram = int(os.getenv("SLURM_MEM_PER_NODE") or 0)
        if not ram:
            ram = int(os.getenv("SLURM_MEM_PER_CPU") or 0) * len(self.cpus) or 240 * 1024
        self.budget = Resources(len(self.cpus), min(ram, ram_available()), max(0, gpu_free(uuid) - 4096))

    def sample(self, active):
        import psutil
        memory = {}
        if active:
            for line in nvidia("--id=" + self.uuid, "--query-compute-apps=pid,used_gpu_memory").splitlines():
                pid, mb = line.split(",")
                memory[int(pid)] = int(mb)
        used = {}
        for pid in active:
            rss = gpu = 0
            try:
                for child in psutil.Process(pid).children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                        gpu += memory.get(child.pid, 0)
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            used[pid] = Resources(0, rss // MIB, gpu)
        return Resources(len(self.cpus), ram_available(), gpu_free(self.uuid)), used
