"""
Tests for the background queue and its memory guard (src/ampmix_queue.py). The runs are stand-in processes
that only sleep, and the memory readings are supplied by the test, so nothing heavy is started.

    python -m unittest tests.test_ampmix_queue -v
"""
import os
import subprocess
import sys
import tempfile
import time
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import ampmix_queue as q  # noqa: E402

NORMAL = {"level": 1, "free_pct": 50, "swap_used_mb": 0.0}
WARNING = {"level": 2, "free_pct": 30, "swap_used_mb": 0.0}
CRITICAL = {"level": 4, "free_pct": 10, "swap_used_mb": 0.0}
LOW_FREE = {"level": 1, "free_pct": 9, "swap_used_mb": 0.0}
VERY_LOW_FREE = {"level": 1, "free_pct": 3, "swap_used_mb": 0.0}


def cells(n_seeds=1):
    out = []
    for seed in range(n_seeds):
        for arch, setting in (("FNO", "explicit_cfl0.9"), ("Conv", "explicit_cfl0.9"), ("UNet", "burgers")):
            for N in (1, 2):
                out.append(({"arch": arch, "setting": setting, "N": N, "seed": seed}, f"{arch}_N{N}_s{seed}"))
    return out


def state(pid):
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


class World:
    """Stand-ins for the machine: memory readings, per-process memory, and the runs themselves."""

    def __init__(self, test, seconds=60.0, exit_code=0):
        self.mem = dict(NORMAL)
        self.rss = {}
        self.complete = set()
        self.started = []
        self.cores = {}
        self.procs = []
        self.seconds, self.exit_code = seconds, exit_code
        self.log_dir = tempfile.mkdtemp(prefix="ampmix_queue_")
        test.addCleanup(self.cleanup)

    def spawn(self, cell, log_path, cores=None):
        name = f"{cell['arch']}_N{cell['N']}_s{cell['seed']}"
        self.cores[name] = cores
        code = self.exit_code(name) if callable(self.exit_code) else self.exit_code
        p = subprocess.Popen([sys.executable, "-c", f"import time, sys; time.sleep({self.seconds}); sys.exit({code})"])
        self.started.append(name)
        self.procs.append(p)
        if code == 0:
            self.complete.add(name)  # the stand-in "writes its results"
        return p

    def queue(self, workers=2, calm=2, n_seeds=1, max_run_mb=3000.0):
        return q.Queue(cells(n_seeds), workers=workers, log_dir=self.log_dir,
                       is_complete=lambda n: n in self.complete and all(
                           p.poll() is not None for p, s in zip(self.procs, self.started) if s == n),
                       spawn=self.spawn, guard=q.Guard(workers, calm=calm), max_run_mb=max_run_mb,
                       read_memory=lambda: dict(self.mem), rss=lambda pid: self.rss.get(pid, 100.0),
                       say=lambda m: None)

    def cleanup(self):
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.kill(p.pid, 18)  # SIGCONT, in case it was left paused
                    p.kill()
                except ProcessLookupError:
                    pass
                p.wait()


class TestGuard(unittest.TestCase):
    def test_states_and_allowed_runs(self):
        g = q.Guard(workers=2, calm=3)
        for mem, st, allowed in ((NORMAL, "normal", 2), (WARNING, "warning", 1), (CRITICAL, "critical", 0),
                                 (LOW_FREE, "warning", 1), (VERY_LOW_FREE, "critical", 0)):
            g.update(mem)
            self.assertEqual((g.state, g.allowed_active()), (st, allowed), mem)

    def test_settled_only_after_consecutive_normal_checks(self):
        g = q.Guard(workers=2, calm=3)
        for mem, settled in ((NORMAL, False), (NORMAL, False), (NORMAL, True), (WARNING, False),
                             (NORMAL, False), (NORMAL, False), (NORMAL, True), (NORMAL, True)):
            g.update(mem)
            self.assertEqual(g.settled(), settled)

    def test_linux_memory_reading(self):
        text = ("MemTotal:       32000000 kB\nMemFree:          500000 kB\nMemAvailable:    8000000 kB\n"
                "SwapTotal:       2048000 kB\nSwapFree:        1024000 kB\n")
        mem = q.parse_meminfo(text)
        self.assertEqual(mem, {"level": 1, "free_pct": 25, "swap_used_mb": 1000.0})
        g = q.Guard(workers=16)
        g.update(q.parse_meminfo("MemTotal: 1000 kB\nMemAvailable: 100 kB\n"))
        self.assertEqual(g.state, "warning")
        g.update(q.parse_meminfo("MemTotal: 1000 kB\nMemAvailable: 40 kB\n"))
        self.assertEqual(g.state, "critical")
        self.assertEqual(q.parse_meminfo("")["free_pct"], 100)

    def test_reading_this_machine(self):
        mem = q.read_memory()
        self.assertIn(mem["level"], (1, 2, 4))
        self.assertTrue(0 <= mem["free_pct"] <= 100)
        self.assertGreaterEqual(mem["swap_used_mb"], 0.0)
        self.assertGreater(q.rss_mb(os.getpid()), 1.0)
        self.assertEqual(q.rss_mb(999_999), 0.0)


class TestQueue(unittest.TestCase):
    def test_waits_until_memory_is_settled_then_starts_one_run_per_settling(self):
        w = World(self)
        queue = w.queue(workers=2, calm=2)
        queue.tick()
        self.assertEqual(w.started, [])  # one normal check is not enough
        queue.tick()
        self.assertEqual(len(w.started), 1)
        queue.tick()
        self.assertEqual(len(w.started), 1)  # settling starts again after every start
        queue.tick()
        self.assertEqual(len(w.started), 2)
        for _ in range(4):
            queue.tick()
        self.assertEqual(len(w.started), 2)  # never more than `workers`

    def test_one_unet_run_next_to_one_advection_run(self):
        w = World(self)
        queue = w.queue(workers=2, calm=1)
        queue.tick(), queue.tick()
        self.assertEqual(w.started, ["UNet_N1_s0", "FNO_N1_s0"])

    def test_already_trained_advection_runs_go_before_untrained_ones(self):
        w = World(self)
        queue = w.queue(workers=2, calm=1, n_seeds=2)
        queue.is_trained = lambda name: name in ("Conv_N2_s0", "FNO_N1_s1")
        queue.tick(), queue.tick()
        self.assertEqual(w.started, ["UNet_N1_s0", "Conv_N2_s0"])  # the U-Net lane is not displaced
        queue.running[1].proc.kill()
        queue.running[1].proc.wait()
        w.complete.add("Conv_N2_s0")
        queue.tick(), queue.tick()
        self.assertEqual(w.started[2], "FNO_N1_s1")
        queue.running[1].proc.kill()
        queue.running[1].proc.wait()
        w.complete.add("FNO_N1_s1")
        queue.tick(), queue.tick()
        self.assertEqual(w.started[3], "FNO_N1_s0")  # then the listed order

    def test_longest_first_order_for_many_runs_at_once(self):
        w = World(self)
        queue = w.queue(workers=6, calm=1, n_seeds=2)
        queue.order = "longest"
        queue.is_trained = lambda name: name == "UNet_N2_s0"  # only its one-minute sweep is left
        for _ in range(6):
            queue.tick()
        self.assertEqual(w.started[:4], ["UNet_N2_s1", "UNet_N1_s0", "UNet_N1_s1", "Conv_N2_s0"])
        self.assertEqual(len(w.started), 6)
        self.assertNotIn("UNet_N2_s0", w.started)  # already-trained runs go last
        self.assertGreater(q.estimated_minutes({"arch": "UNet", "N": 5}), q.estimated_minutes({"arch": "Conv", "N": 5}))

    def test_each_pinned_run_gets_cores_of_its_own_and_returns_them(self):
        w = World(self)
        queue = w.queue(workers=3, calm=1)
        queue.cores_per_run, queue.free_cores = 1, [0, 1, 2, 3]
        for _ in range(4):
            queue.tick()
        self.assertEqual(len(queue.running), 3)
        self.assertEqual(sorted(c for r in queue.running for c in r.cores), [0, 1, 2])
        self.assertEqual(queue.free_cores, [3])
        first = queue.running[0]
        first.proc.kill()
        first.proc.wait()
        w.complete.add(first.name)
        queue.tick()  # the finished run's core is free again and the next run takes the lowest free core
        self.assertEqual(len(queue.running), 3)
        in_use = [c for r in queue.running for c in r.cores]
        self.assertEqual(len(in_use), len(set(in_use)))
        self.assertEqual(sorted(in_use + queue.free_cores), [0, 1, 2, 3])
        self.assertEqual(w.cores[w.started[-1]], [0])
        open(os.path.join(w.log_dir, "STOP"), "w").close()
        queue.tick()
        self.assertEqual(queue.free_cores, [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            q.Queue(cells(), workers=4, log_dir=w.log_dir, is_complete=lambda n: False, spawn=w.spawn,
                    guard=q.Guard(4), cores_per_run=2, core_ids=[0, 1, 2, 3])

    def test_long_runs_can_get_several_cores_and_shorter_runs_fill_the_rest(self):
        w = World(self)
        queue = w.queue(workers=8, calm=1, n_seeds=2)
        queue.order = "longest"
        queue.cores_per_run = lambda cell: 3 if (cell["arch"], cell["N"]) == ("UNet", 2) else 1
        queue.free_cores = [0, 1, 2, 3, 4]
        for _ in range(6):
            queue.tick()
        # longest first: one 3-core U-Net N=2 run; the second does not fit into the two cores left,
        # so the next-longest runs that do fit take them
        self.assertEqual(w.started, ["UNet_N2_s0", "UNet_N1_s0", "UNet_N1_s1"])
        self.assertEqual(w.cores["UNet_N2_s0"], [0, 1, 2])
        self.assertEqual(sorted(w.cores["UNet_N1_s0"] + w.cores["UNet_N1_s1"]), [3, 4])
        self.assertEqual(queue.free_cores, [])
        first = queue.running[0]
        first.proc.kill()
        first.proc.wait()
        w.complete.add(first.name)
        queue.tick()
        self.assertEqual(w.started[3], "UNet_N2_s1")  # three cores are free again
        self.assertEqual(w.cores["UNet_N2_s1"], [0, 1, 2])

    def test_unpinned_runs_are_spawned_without_cores(self):
        w = World(self)
        queue = w.queue(workers=2, calm=1)
        queue.tick(), queue.tick()
        self.assertEqual([w.cores[n] for n in w.started], [None, None])
        self.assertEqual([r.cores for r in queue.running], [[], []])

    def test_single_worker_follows_the_listed_order_after_the_first_unet(self):
        w = World(self, seconds=0.05)
        queue = w.queue(workers=1, calm=1)
        for _ in range(40):
            if not queue.tick():
                break
            time.sleep(0.1)
        self.assertEqual(sorted(w.started), sorted(n for _, n in cells()))
        self.assertEqual(len(w.started), len(set(w.started)))
        self.assertEqual(sorted(queue.finished), sorted(n for _, n in cells()))
        self.assertEqual(queue.failed, {})

    def test_a_failing_run_does_not_stop_the_others_and_is_not_retried(self):
        w = World(self, seconds=0.05, exit_code=lambda name: 3 if name == "Conv_N1_s0" else 0)
        queue = w.queue(workers=2, calm=1)
        for _ in range(60):
            if not queue.tick():
                break
            time.sleep(0.1)
        self.assertEqual(list(queue.failed), ["Conv_N1_s0"])
        self.assertEqual(w.started.count("Conv_N1_s0"), 1)
        self.assertEqual(len(queue.finished), len(cells()) - 1)
        with open(os.path.join(w.log_dir, "status.txt")) as f:
            self.assertIn("FAILED  Conv_N1_s0", f.read())

    def test_warning_pauses_the_newest_run_and_critical_pauses_all(self):
        w = World(self)
        queue = w.queue(workers=2, calm=2)
        for _ in range(4):
            queue.tick()
        first, second = queue.running
        self.assertEqual(len(queue.running), 2)
        w.mem = dict(WARNING)
        queue.tick()
        time.sleep(0.2)
        self.assertFalse(first.paused)
        self.assertTrue(second.paused)
        self.assertTrue(state(second.proc.pid).startswith("T"))
        self.assertFalse(state(first.proc.pid).startswith("T"))
        w.mem = dict(CRITICAL)
        queue.tick()
        time.sleep(0.2)
        self.assertTrue(first.paused and second.paused)
        self.assertTrue(state(first.proc.pid).startswith("T"))
        # nothing new starts while runs are paused, and resuming needs `calm` normal checks, one run per check
        w.mem = dict(NORMAL)
        queue.tick()
        self.assertTrue(first.paused and second.paused)
        queue.tick()
        time.sleep(0.2)
        self.assertFalse(first.paused)  # the older run first
        self.assertTrue(second.paused)
        self.assertFalse(state(first.proc.pid).startswith("T"))
        queue.tick()
        self.assertTrue(second.paused)  # settling again
        queue.tick()
        self.assertFalse(second.paused)
        self.assertEqual(len(w.started), 2)

    def test_low_available_memory_counts_as_warning_even_at_normal_pressure(self):
        w = World(self)
        queue = w.queue(workers=2, calm=1)
        queue.tick(), queue.tick()
        self.assertEqual(len(queue.running), 2)
        w.mem = dict(LOW_FREE)
        queue.tick()
        self.assertEqual(sum(r.paused for r in queue.running), 1)
        self.assertEqual(len(w.started), 2)

    def test_no_new_run_starts_under_warning(self):
        w = World(self)
        queue = w.queue(workers=2, calm=1)
        queue.tick()
        self.assertEqual(len(w.started), 1)
        w.mem = dict(WARNING)
        for _ in range(5):
            queue.tick()
        self.assertEqual(len(w.started), 1)
        self.assertFalse(queue.running[0].paused)  # one run may continue under warning

    def test_a_run_above_the_memory_cap_is_killed_and_not_retried(self):
        w = World(self)
        queue = w.queue(workers=1, calm=1, max_run_mb=1000.0)
        queue.tick()
        run = queue.running[0]
        w.rss[run.proc.pid] = 1500.0
        queue.tick()
        self.assertIsNotNone(run.proc.poll())
        self.assertIn(run.name, queue.failed)
        self.assertIn("cap", queue.failed[run.name])
        for _ in range(3):
            queue.tick()
        self.assertEqual(w.started.count(run.name), 1)

    def test_stop_file_ends_every_run_including_paused_ones(self):
        w = World(self)
        queue = w.queue(workers=2, calm=1)
        queue.tick(), queue.tick()
        w.mem = dict(WARNING)
        queue.tick()
        procs = [r.proc for r in queue.running]
        self.assertEqual(sum(r.paused for r in queue.running), 1)
        open(os.path.join(w.log_dir, "STOP"), "w").close()
        self.assertFalse(queue.tick())
        self.assertTrue(all(p.poll() is not None for p in procs))
        self.assertEqual(queue.running, [])
        self.assertEqual(queue.failed, {})  # stopped runs are not failures; they resume from checkpoints


if __name__ == "__main__":
    unittest.main(verbosity=2)
