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


def list_cells(python: str, seeds: int, archs):
    out = subprocess.run([python, os.path.join(HERE, "fullcov.py"), "list", "--seeds", str(seeds), "--archs", *archs],
                         capture_output=True, text=True, check=True).stdout
    return parse_cells(out)


def run_command(python: str, cell: dict):
    return [python, os.path.join(HERE, "fullcov.py"), "run", "--arch", cell["arch"], "--setting", cell["setting"],
            "--N", str(cell["N"]), "--seed", str(cell["seed"])]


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

    def spawn(cell: dict, log_path: str):
        log = open(log_path, "a")
        return subprocess.Popen(run_command(python, cell), stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=os.path.dirname(HERE))

    queue = Queue(list_cells(python, args.seeds, args.archs), workers=args.workers, log_dir=log_dir,
                  is_complete=is_complete, spawn=spawn, guard=Guard(args.workers, calm=args.calm),
                  max_run_mb=args.max_run_mb, is_trained=is_trained)

    def on_signal(signum, frame):
        queue.stop_requested = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    awake = subprocess.Popen(["caffeinate", "-s", "-w", str(os.getpid())]) if args.keep_awake else None
    try:
        queue.loop(args.poll)
    finally:
        if awake is not None:
            awake.terminate()


if __name__ == "__main__":
    main()
