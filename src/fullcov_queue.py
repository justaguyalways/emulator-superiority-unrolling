"""
Background queue for the full-coverage study (src/fullcov.py).

The queue and its memory guard are the classes of the amplitude-mixing study (ampmix_queue.Queue, Guard):
one process per run, a few at a time, runs paused under memory pressure, a memory cap per run, a stop file.
Only what is listed, started and counted as finished is specific to this study.

It refuses to start while the amplitude-mixing study is running: the two must never share this laptop.

    python src/fullcov_queue.py --seeds 3 --workers 2
    touch "$FULLCOV_LOG_DIR/STOP"       # stop everything cleanly

Needs FULLCOV_RUNS_DIR and FULLCOV_LOG_DIR in the environment (see README_FULLCOV.md).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ampmix_queue import Guard, Queue  # noqa: E402

# command-line fragments of the amplitude-mixing study's processes
OTHER_STUDY_PATTERNS = ("ampmix_queue.py", "src/ampmix.py run")


def parse_cells(listing: str):
    """Lines 'done|todo  {cell json}  <run name>' of `fullcov.py list` -> [(cell, name)]."""
    cells = []
    for line in listing.splitlines():
        if line.startswith(("done  ", "todo  ")):
            start, end = line.index("{"), line.rindex("}") + 1
            cells.append((json.loads(line[start:end]), line[end:].strip()))
    return cells


def list_cells(python: str, seeds: int, archs, extra: str = ""):
    cmd = [python, os.path.join(HERE, "fullcov.py"), "list", "--seeds", str(seeds), "--archs", *archs]
    if extra:
        cmd += ["--extra", extra]
    return parse_cells(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def run_command(python: str, cell: dict):
    cmd = [python, os.path.join(HERE, "fullcov.py"), "run", "--arch", cell["arch"], "--setting", cell["setting"],
           "--N", str(cell["N"]), "--seed", str(cell["seed"])]
    if cell.get("updates", 1) != 1:  # a longer-trained extra run
        cmd += ["--updates", str(cell["updates"])]
    return cmd


def estimated_minutes(cell: dict) -> float:
    """Rough length of a run on one core, used only to order runs (longest first). The Burgers runs have ten
    times the updates of the advection runs."""
    per_step = {"Dil": 30.0, "Conv": 25.0, "FNO": 2.0, "UNet": 12.0}.get(cell["arch"], 30.0)
    return per_step * cell["N"] * (10.0 if cell["setting"] == "burgers" else 1.0) * cell.get("updates", 1)


def parse_cores(spec: str):
    """'burgers:5=3,burgers:2=2' -> a function giving the cores of a run (1 unless listed)."""
    table = {}
    for item in filter(None, (x.strip() for x in spec.split(","))):
        key, _, n = item.partition("=")
        setting, _, steps = key.partition(":")
        table[(setting, int(steps))] = int(n)
    return lambda cell: table.get((cell["setting"], cell["N"]), 1)


def parse_first(spec: str):
    """'explicit_cfl0.9:1:0,implicit_cfl3.0:1:0' -> {(setting, N, seed)}: runs to start before all others
    (short runs used as an early check of the whole set-up)."""
    cells = set()
    for item in filter(None, (x.strip() for x in spec.split(","))):
        setting, steps, seed = item.rsplit(":", 2)
        cells.add((setting, int(steps), int(seed)))
    return cells


def _pgrep(pattern: str) -> bool:
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def other_study_running(pgrep=_pgrep) -> bool:
    return any(pgrep(p) for p in OTHER_STUDY_PATTERNS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, required=True, help="run seeds 0 .. SEEDS-1")
    ap.add_argument("--archs", nargs="+", default=["Dil"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--calm", type=int, default=3)
    ap.add_argument("--max-run-mb", type=float, default=3000.0)
    ap.add_argument("--order", choices=("lanes", "longest"), default="lanes")
    ap.add_argument("--pin", action="store_true",
                    help="Linux: pin every run to cores of its own (one core, or as given by --cores)")
    ap.add_argument("--cores", default="",
                    help="with --pin: runs that get several cores, e.g. 'burgers:5=3,burgers:2=2'")
    ap.add_argument("--extra", default="",
                    help="additional longer-trained runs, e.g. 'Dil:explicit_cfl0.9:1:0:10' (10 times the updates)")
    ap.add_argument("--first", default="",
                    help="runs to start before all others, e.g. 'explicit_cfl0.9:1:0,implicit_cfl3.0:1:0'")
    ap.add_argument("--keep-awake", action="store_true",
                    help="while the queue runs and the laptop is on mains power, do not let it idle-sleep")
    args = ap.parse_args()

    if other_study_running():
        print("the amplitude-mixing study is running on this machine; the full-coverage queue will not start")
        sys.exit(2)
    python = os.environ.get("AMPMIX_PYTHON", sys.executable)
    runs_dir, log_dir = os.environ["FULLCOV_RUNS_DIR"], os.environ["FULLCOV_LOG_DIR"]
    os.environ["EMUSUP_RUNS_DIR"] = runs_dir  # inherited by every run
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(runs_dir, exist_ok=True)
    stop_file = os.path.join(log_dir, "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)

    def is_trained(name: str) -> bool:
        return os.path.exists(os.path.join(runs_dir, name, "summary.json"))

    def is_complete(name: str) -> bool:
        return is_trained(name) and os.path.exists(os.path.join(runs_dir, name, "fullcov_summary.json"))

    def spawn(cell: dict, log_path: str, cores=None):
        log = open(log_path, "a")
        cmd = run_command(python, cell)
        if cores:
            cmd = ["taskset", "-c", ",".join(map(str, cores))] + cmd
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=os.path.dirname(HERE))

    first = parse_first(args.first)

    def estimate(cell: dict) -> float:
        early = (cell["setting"], cell["N"], cell["seed"]) in first
        return 1e9 if early else estimated_minutes(cell)

    queue = Queue(list_cells(python, args.seeds, args.archs, args.extra), workers=args.workers, log_dir=log_dir,
                  is_complete=is_complete, spawn=spawn, guard=Guard(args.workers, calm=args.calm),
                  max_run_mb=args.max_run_mb, is_trained=is_trained, order=args.order,
                  cores_per_run=parse_cores(args.cores) if args.pin else 0,
                  core_ids=sorted(os.sched_getaffinity(0)) if args.pin else None, estimate=estimate)

    def on_signal(signum, frame):
        queue.stop_requested = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    awake = (subprocess.Popen(["caffeinate", "-s", "-w", str(os.getpid())])
             if args.keep_awake and sys.platform == "darwin" else None)
    try:
        queue.loop(args.poll)
    finally:
        if awake is not None:
            awake.terminate()


if __name__ == "__main__":
    main()
