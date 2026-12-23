"""
Background queue for the amplitude-mixing study, built to leave the laptop usable.

Every configuration of ampmix.py runs in its own process (so its memory is returned when it ends), at most
`--workers` at a time, each using about one CPU core. The queue itself imports nothing heavy.

Memory guard (macOS), checked every `--poll` seconds:

    pressure "warning", or little free memory   -> no new runs are started and all but one run is paused
    pressure "critical", or very little free    -> every run is paused
    normal again for `--calm` checks in a row   -> paused runs continue, one per check, then new runs start
    a run using more than `--max-run-mb`        -> that run is killed and marked failed (not retried)

A paused run keeps its place; a killed or interrupted run continues later from its last checkpoint.

    python src/ampmix_queue.py --seeds 5 --workers 2
    touch "$AMPMIX_LOG_DIR/STOP"      # stop everything cleanly (the file is removed at the next start)

Progress: $AMPMIX_LOG_DIR/status.txt (rewritten every check), queue.log (events), one log per run.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NORMAL, WARNING, CRITICAL = 1, 2, 4


# ----------------------------------------------------------------------------------------------------
# Readings
# ----------------------------------------------------------------------------------------------------
def _sysctl(name: str) -> str:
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=10).stdout.strip()


def parse_meminfo(text: str) -> dict:
    """Linux (/proc/meminfo): percentage of memory available and swap in use. Linux has no pressure level
    like macOS, so the level is reported as normal and the Guard's free-memory thresholds do the work."""
    kb = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        parts = value.split()
        if parts:
            kb[key.strip()] = float(parts[0])
    total = kb.get("MemTotal", 0.0)
    free = int(100 * kb.get("MemAvailable", total) / total) if total else 100
    swap = (kb.get("SwapTotal", 0.0) - kb.get("SwapFree", 0.0)) / 1024
    return {"level": NORMAL, "free_pct": free, "swap_used_mb": swap}


def read_memory() -> dict:
    """Kernel memory-pressure level (1 normal, 2 warning, 4 critical), percentage of memory the kernel counts
    as available, and swap in use."""
    if sys.platform != "darwin":
        with open("/proc/meminfo") as f:
            return parse_meminfo(f.read())
    level = int(_sysctl("kern.memorystatus_vm_pressure_level") or NORMAL)
    free = int(_sysctl("kern.memorystatus_level") or 100)
    swap = 0.0
    for part in _sysctl("vm.swapusage").split("  "):
        if part.strip().startswith("used"):
            swap = float(part.split("=")[1].strip().rstrip("M"))
    return {"level": level, "free_pct": free, "swap_used_mb": swap}


def rss_mb(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=10).stdout.strip()
    return float(out) / 1024 if out else 0.0


# ----------------------------------------------------------------------------------------------------
# Guard: how many runs may be active, and may a new one start
# ----------------------------------------------------------------------------------------------------
class Guard:
    def __init__(self, workers: int, calm: int = 3, warn_free: int = 12, crit_free: int = 6):
        self.workers, self.calm, self.warn_free, self.crit_free = workers, calm, warn_free, crit_free
        self.normal_streak = 0
        self.state = "normal"

    def update(self, mem: dict) -> None:
        if mem["level"] >= CRITICAL or mem["free_pct"] < self.crit_free:
            self.state = "critical"
        elif mem["level"] >= WARNING or mem["free_pct"] < self.warn_free:
            self.state = "warning"
        else:
            self.state = "normal"
        self.normal_streak = self.normal_streak + 1 if self.state == "normal" else 0

    def allowed_active(self) -> int:
        return {"critical": 0, "warning": 1, "normal": self.workers}[self.state]

    def settled(self) -> bool:
        """Normal for long enough to resume a paused run or start a new one."""
        return self.normal_streak >= self.calm


# ----------------------------------------------------------------------------------------------------
def estimated_minutes(cell: dict) -> float:
    """Rough length of a run, used only to order runs when many run at once (longest first)."""
    return {"UNet": 65.0, "Conv": 25.0, "FNO": 2.0}.get(cell["arch"], 30.0) * cell["N"]


class Run:
    def __init__(self, cell: dict, name: str, proc, log_path: str, cores=()):
        self.cell, self.name, self.proc, self.log_path = cell, name, proc, log_path
        self.cores = list(cores)  # CPU cores this run is pinned to (empty: not pinned)
        self.started = time.time()
        self.paused = False
        self.peak_mb = 0.0


class Queue:
    def __init__(self, cells, *, workers, log_dir, is_complete, spawn, guard, max_run_mb=3000.0,
                 read_memory=read_memory, rss=rss_mb, heartbeat=600.0, say=None, is_trained=None,
                 order="lanes", cores_per_run=0, core_ids=None, estimate=None):
        self.cells = list(cells)  # [(cell dict, name)] in running order
        self.workers, self.log_dir, self.is_complete, self.spawn = workers, log_dir, is_complete, spawn
        self.is_trained = is_trained or (lambda name: False)
        self.order = order  # "lanes": the two-at-a-time laptop order; "longest": longest runs first
        # Pinning: each run gets `cores_per_run` cores of its own (0: no pinning). Without it, every run
        # starts as many threads as the machine has cores and many runs at once fight over them.
        # `cores_per_run` is a number, or a function of the cell when long runs should get several cores.
        self.cores_per_run = cores_per_run
        self.free_cores = list(core_ids or [])
        self.estimate = estimate or estimated_minutes
        if isinstance(cores_per_run, int) and cores_per_run and len(self.free_cores) < cores_per_run * workers:
            raise ValueError(f"{workers} runs of {cores_per_run} cores need more than {len(self.free_cores)} cores")
        self.guard, self.max_run_mb, self.read_memory, self.rss = guard, max_run_mb, read_memory, rss
        self.heartbeat, self._last_beat = heartbeat, 0.0
        self.running: list[Run] = []
        self.failed: dict[str, str] = {}
        self.finished: list[str] = []
        self.stop_requested = False
        self.mem = {"level": NORMAL, "free_pct": 100, "swap_used_mb": 0.0}
        self._say = say or self._log
        os.makedirs(log_dir, exist_ok=True)

    # -- bookkeeping ---------------------------------------------------------------------------------
    def _log(self, message: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + message
        with open(os.path.join(self.log_dir, "queue.log"), "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def pending(self):
        busy = {r.name for r in self.running}
        return [(c, n) for c, n in self.cells if n not in busy and n not in self.failed and not self.is_complete(n)]

    def next_cell(self):
        """Keep one U-Net run going next to the cheaper advection runs. Among the advection runs, those that
        are already trained and only need their amplitude sweep (a minute each) go first."""
        todo = self.pending()
        if not todo:
            return None
        if self.order == "longest":  # many runs at once: the total time is set by the longest runs
            todo = sorted(todo, key=lambda x: (not self.is_trained(x[1]), self.estimate(x[0])), reverse=True)
            if self.cores_per_run:  # the longest run that fits into the cores that are free
                todo = [x for x in todo if self.cores_needed(x[0]) <= len(self.free_cores)]
            return todo[0] if todo else None
        unet = [x for x in todo if x[0]["arch"] == "UNet"]
        rest = [x for x in todo if x[0]["arch"] != "UNet"]
        if unet and not any(r.cell["arch"] == "UNet" for r in self.running):
            return unet[0]
        quick = [x for x in rest if self.is_trained(x[1])]
        return (quick or rest or unet)[0]

    # -- one check -----------------------------------------------------------------------------------
    def tick(self) -> bool:
        """One check. Returns False when there is nothing left to do."""
        self._reap()
        self.mem = self.read_memory()
        self.guard.update(self.mem)
        if os.path.exists(os.path.join(self.log_dir, "STOP")):
            self.stop_requested = True
        if self.stop_requested:
            self._terminate_all("stop requested")
            self._write_status()
            return False
        self._enforce_memory_cap()
        self._pause_or_resume()
        self._start_new()
        self._write_status()
        if time.time() - self._last_beat >= self.heartbeat:
            self._last_beat = time.time()
            self._say(self.summary_line())
        return bool(self.running or self.pending())

    def _reap(self):
        for r in list(self.running):
            code = r.proc.poll()
            if code is None:
                continue
            self.running.remove(r)
            self._release(r)
            minutes = (time.time() - r.started) / 60
            if code == 0 and self.is_complete(r.name):
                self.finished.append(r.name)
                self._say(f"finished {r.name} in {minutes:.0f} min (peak memory {r.peak_mb:.0f} MB)")
            else:
                self.failed[r.name] = f"exit code {code}"
                self._say(f"FAILED {r.name} with exit code {code} after {minutes:.0f} min; see {r.log_path}")

    def _enforce_memory_cap(self):
        for r in list(self.running):
            mb = self.rss(r.proc.pid)
            r.peak_mb = max(r.peak_mb, mb)
            if mb > self.max_run_mb:
                self._signal(r, signal.SIGCONT)
                self._signal(r, signal.SIGKILL)
                r.proc.wait()
                self.running.remove(r)
                self._release(r)
                self.failed[r.name] = f"used {mb:.0f} MB, above the {self.max_run_mb:.0f} MB cap"
                self._say(f"KILLED {r.name}: {self.failed[r.name]}")

    def _pause_or_resume(self):
        active = [r for r in self.running if not r.paused]
        allowed = self.guard.allowed_active()
        for r in sorted(active, key=lambda r: -r.started)[: max(0, len(active) - allowed)]:  # newest first
            self._signal(r, signal.SIGSTOP)
            r.paused = True
            self._say(f"paused {r.name} (memory {self.guard.state}: level {self.mem['level']}, "
                      f"{self.mem['free_pct']}% available)")
        paused = [r for r in self.running if r.paused]
        if paused and self.guard.settled() and len(active) < allowed:
            r = min(paused, key=lambda r: r.started)  # oldest first, one per check
            self._signal(r, signal.SIGCONT)
            r.paused = False
            self.guard.normal_streak = 0  # wait again before resuming or starting the next one
            self._say(f"resumed {r.name} (memory normal)")

    def _start_new(self):
        if any(r.paused for r in self.running) or not self.guard.settled():
            return
        if len(self.running) >= min(self.workers, self.guard.allowed_active()):
            return
        nxt = self.next_cell()
        if nxt is None:
            return
        cell, name = nxt
        log_path = os.path.join(self.log_dir, name + ".log")
        if self.cores_per_run:
            if self.cores_needed(cell) > len(self.free_cores):
                return  # wait for cores
            cores = [self.free_cores.pop(0) for _ in range(self.cores_needed(cell))]
            proc = self.spawn(cell, log_path, cores)
        else:
            cores = []
            proc = self.spawn(cell, log_path)
        self.running.append(Run(cell, name, proc, log_path, cores))
        self.guard.normal_streak = 0  # let the new run reach its working size before starting another
        self._say(f"started {name} (pid {proc.pid}{', core ' + ','.join(map(str, cores)) if cores else ''})")

    def cores_needed(self, cell: dict) -> int:
        return self.cores_per_run(cell) if callable(self.cores_per_run) else self.cores_per_run

    def _release(self, r: Run) -> None:
        self.free_cores = sorted(self.free_cores + r.cores)
        r.cores = []

    def _signal(self, r: Run, sig) -> None:
        try:
            os.kill(r.proc.pid, sig)
        except ProcessLookupError:
            pass

    def _terminate_all(self, reason: str):
        for r in self.running:
            self._signal(r, signal.SIGCONT)
            self._signal(r, signal.SIGTERM)
        deadline = time.time() + 15
        for r in self.running:
            try:
                r.proc.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                self._signal(r, signal.SIGKILL)
                r.proc.wait()
            self._say(f"stopped {r.name} ({reason}); it will continue from its checkpoint")
            self._release(r)
        self.running = []

    # -- reporting -----------------------------------------------------------------------------------
    def summary_line(self) -> str:
        total = len(self.cells)
        done = sum(self.is_complete(n) for _, n in self.cells)
        runs = ", ".join(f"{r.cell['arch']} N={r.cell['N']} seed {r.cell['seed']}"
                         f"{' (paused)' if r.paused else ''} {(time.time() - r.started) / 60:.0f} min "
                         f"{r.peak_mb:.0f} MB" for r in self.running) or "none"
        return (f"{done}/{total} runs complete, {len(self.failed)} failed; running: {runs}; memory "
                f"{self.guard.state} (level {self.mem['level']}, {self.mem['free_pct']}% available, "
                f"swap {self.mem['swap_used_mb']:.0f} MB)")

    def _write_status(self):
        lines = [time.strftime("%Y-%m-%d %H:%M:%S"), self.summary_line()]
        for r in self.running:
            lines.append(f"  {'PAUSED ' if r.paused else 'running'} {r.name}  log: {r.log_path}")
        for name, why in self.failed.items():
            lines.append(f"  FAILED  {name}: {why}")
        tmp = os.path.join(self.log_dir, "status.txt.tmp")
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, os.path.join(self.log_dir, "status.txt"))

    def loop(self, poll: float):
        self._say(f"queue started: {len(self.cells)} runs, {len(self.pending())} to do, {self.workers} at a time")
        while self.tick():
            time.sleep(poll)
        self._say("queue stopped on request" if self.stop_requested else
                  f"queue finished: {self.summary_line()}")


# ----------------------------------------------------------------------------------------------------
def list_cells(python: str, seeds: int):
    """Ask ampmix.py for the configurations (so this process never imports JAX)."""
    out = subprocess.run([python, os.path.join(HERE, "ampmix.py"), "list", "--seeds", str(seeds)],
                         capture_output=True, text=True, check=True).stdout
    cells = []
    for line in out.splitlines():
        if line.startswith(("done  ", "todo  ")):
            start, end = line.index("{"), line.rindex("}") + 1
            cells.append((json.loads(line[start:end]), line[end:].strip()))
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, required=True, help="run seeds 0 .. SEEDS-1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--calm", type=int, default=3)
    ap.add_argument("--max-run-mb", type=float, default=3000.0)
    ap.add_argument("--order", choices=("lanes", "longest"), default="lanes",
                    help="lanes: one U-Net run next to one advection run (laptop); longest: longest runs first")
    ap.add_argument("--cores-per-run", type=int, default=0,
                    help="Linux: pin every run to this many cores of its own (0: no pinning)")
    ap.add_argument("--keep-awake", action="store_true",
                    help="while the queue runs and the laptop is on mains power, do not let it idle-sleep")
    args = ap.parse_args()

    python = os.environ.get("AMPMIX_PYTHON", sys.executable)
    runs_dir = os.environ["EMUSUP_RUNS_DIR"]
    log_dir = os.environ["AMPMIX_LOG_DIR"]
    os.makedirs(log_dir, exist_ok=True)
    stop_file = os.path.join(log_dir, "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)

    def is_complete(name: str) -> bool:
        d = os.path.join(runs_dir, name)
        return os.path.exists(os.path.join(d, "summary.json")) and os.path.exists(os.path.join(d, "amp_sweep.csv"))

    def spawn(cell: dict, log_path: str, cores=None):
        cmd = [python, os.path.join(HERE, "ampmix.py"), "run", "--arch", cell["arch"], "--setting",
               cell["setting"], "--N", str(cell["N"]), "--seed", str(cell["seed"])]
        if cores:
            cmd = ["taskset", "-c", ",".join(map(str, cores))] + cmd
        log = open(log_path, "a")
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=os.path.dirname(HERE))

    def is_trained(name: str) -> bool:
        return os.path.exists(os.path.join(runs_dir, name, "summary.json"))

    queue = Queue(list_cells(python, args.seeds), workers=args.workers, log_dir=log_dir, is_complete=is_complete,
                  spawn=spawn, guard=Guard(args.workers, calm=args.calm), max_run_mb=args.max_run_mb,
                  is_trained=is_trained, order=args.order, cores_per_run=args.cores_per_run,
                  core_ids=sorted(os.sched_getaffinity(0)) if args.cores_per_run else None)

    def on_signal(signum, frame):
        queue.stop_requested = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    awake = None
    if args.keep_awake and sys.platform == "darwin":
        awake = subprocess.Popen(["caffeinate", "-s", "-w", str(os.getpid())])
    try:
        queue.loop(args.poll)
    finally:
        if awake is not None:
            awake.terminate()


if __name__ == "__main__":
    main()
