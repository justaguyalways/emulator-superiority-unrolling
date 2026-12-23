"""
Tests for the full-coverage queue wiring (src/fullcov_queue.py, fullcov_start.sh, fullcov_stop.sh).
The runs are stand-in processes that only sleep; nothing heavy is imported or started.

    python -m unittest tests.test_fullcov_queue -v
"""
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import ampmix_queue as aq  # noqa: E402
import fullcov_queue as fq  # noqa: E402

NORMAL = {"level": 1, "free_pct": 50, "swap_used_mb": 0.0}
WARNING = {"level": 2, "free_pct": 30, "swap_used_mb": 0.0}

# command lines as `ps` shows them for the two studies
AMPMIX_LINES = ["/x/.venv/bin/python src/ampmix_queue.py --seeds 5 --workers 2 --keep-awake",
                "/x/.venv/bin/python /repo/src/ampmix.py run --arch UNet --setting burgers --N 2 --seed 0"]
FULLCOV_LINES = ["/x/.venv/bin/python src/fullcov_queue.py --seeds 3 --workers 2 --archs Dil --keep-awake",
                 "/x/.venv/bin/python /repo/src/fullcov.py run --arch Dil --setting burgers --N 2 --seed 0"]


def script_patterns(path):
    """The patterns a script hands to pgrep / pkill -f."""
    with open(path) as f:
        text = f.read()
    return re.findall(r'p(?:grep|kill)\s+(?:-[A-Za-z]+\s+)*-f[l]?\s+"([^"]+)"', text)


class TestWiring(unittest.TestCase):
    def test_listing_is_parsed(self):
        listing = ('todo  {"arch": "Dil", "setting": "explicit_cfl0.9", "N": 1, "seed": 0}  adv-0.9_x_Dil_1\n'
                   'done  {"arch": "Dil", "setting": "burgers", "N": 5, "seed": 2}  burg_x_Dil_5\n'
                   '2 configurations, runs directory: /somewhere\n')
        cells = fq.parse_cells(listing)
        self.assertEqual(cells, [({"arch": "Dil", "setting": "explicit_cfl0.9", "N": 1, "seed": 0}, "adv-0.9_x_Dil_1"),
                                 ({"arch": "Dil", "setting": "burgers", "N": 5, "seed": 2}, "burg_x_Dil_5")])

    def test_run_command(self):
        cmd = fq.run_command("/py", {"arch": "Dil", "setting": "burgers", "N": 5, "seed": 3})
        self.assertEqual(cmd[0], "/py")
        self.assertTrue(cmd[1].endswith(os.path.join("src", "fullcov.py")))
        self.assertEqual(cmd[2:], ["run", "--arch", "Dil", "--setting", "burgers", "--N", "5", "--seed", "3"])

    def test_refuses_while_the_other_study_runs(self):
        self.assertTrue(fq.other_study_running(pgrep=lambda p: p == "ampmix_queue.py"))
        self.assertTrue(fq.other_study_running(pgrep=lambda p: p == "src/ampmix.py run"))
        self.assertFalse(fq.other_study_running(pgrep=lambda p: False))
        for line in AMPMIX_LINES:  # each kind of process of the other study is recognised
            self.assertTrue(any(re.search(re.escape(p), line) for p in fq.OTHER_STUDY_PATTERNS), line)
        for line in FULLCOV_LINES:  # and this study's own processes are not mistaken for it
            self.assertFalse(any(re.search(re.escape(p), line) for p in fq.OTHER_STUDY_PATTERNS), line)

    def test_stop_script_can_only_touch_this_study(self):
        patterns = script_patterns(os.path.join(ROOT, "fullcov_stop.sh"))
        self.assertGreaterEqual(len(patterns), 4)
        for p in patterns:
            for line in AMPMIX_LINES:
                self.assertIsNone(re.search(p, line), f"{p!r} would match the other study: {line}")
            self.assertTrue(any(re.search(p, line) for line in FULLCOV_LINES), p)

    def test_the_other_studys_stop_script_cannot_touch_this_study(self):
        for p in script_patterns(os.path.join(ROOT, "ampmix_stop.sh")):
            for line in FULLCOV_LINES:
                self.assertIsNone(re.search(p, line), f"{p!r} would match this study: {line}")

    def test_start_script_checks_for_the_other_study_before_starting(self):
        with open(os.path.join(ROOT, "fullcov_start.sh")) as f:
            text = f.read()
        check, launch = text.index('pgrep -f "ampmix_queue.py"'), text.index("nohup")
        self.assertLess(check, launch)
        self.assertIn('pgrep -f "src/ampmix.py run"', text[:launch])
        self.assertIn("exit 1", text[check:launch])
        self.assertIn("src/fullcov_queue.py", text[launch:])
        self.assertNotIn("ampmix_queue.py --", text)  # it never launches the other queue
        for script in ("fullcov_start.sh", "fullcov_stop.sh"):
            self.assertEqual(subprocess.run(["bash", "-n", os.path.join(ROOT, script)]).returncode, 0)


class TestQueueWithThisStudysCells(unittest.TestCase):
    """The shared Queue class with Dilated-ResNet cells: order, trained-first, memory guard."""

    def setUp(self):
        self.log_dir = tempfile.mkdtemp(prefix="fullcov_queue_")
        self.cells = [({"arch": "Dil", "setting": s, "N": N, "seed": seed}, f"Dil_{s}_N{N}_s{seed}")
                      for seed in (0, 1) for s in ("explicit_cfl0.9", "implicit_cfl3.0", "burgers") for N in (1, 2)]
        self.mem, self.complete, self.started, self.procs = dict(NORMAL), set(), [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.kill(p.pid, 18)
                    p.kill()
                except ProcessLookupError:
                    pass
                p.wait()

    def queue(self, workers=2, seconds=60.0, trained=()):
        def spawn(cell, log_path):
            name = f"Dil_{cell['setting']}_N{cell['N']}_s{cell['seed']}"
            p = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"])
            self.started.append(name)
            self.procs.append(p)
            self.complete.add(name)
            return p

        def is_complete(name):
            return name in self.complete and all(p.poll() is not None for p, s in zip(self.procs, self.started) if s == name)

        return aq.Queue(self.cells, workers=workers, log_dir=self.log_dir, is_complete=is_complete, spawn=spawn,
                        guard=aq.Guard(workers, calm=1), read_memory=lambda: dict(self.mem),
                        rss=lambda pid: 100.0, say=lambda m: None, is_trained=lambda n: n in trained)

    def test_listed_order_with_trained_runs_first(self):
        q = self.queue(trained=("Dil_burgers_N2_s1",))
        q.tick(), q.tick()
        self.assertEqual(self.started, ["Dil_burgers_N2_s1", "Dil_explicit_cfl0.9_N1_s0"])
        for _ in range(3):
            q.tick()
        self.assertEqual(len(self.started), 2)  # never more than `workers`

    def test_all_cells_run_once_and_finish(self):
        q = self.queue(workers=2, seconds=0.05)
        for _ in range(80):
            if not q.tick():
                break
            time.sleep(0.05)
        self.assertEqual(sorted(self.started), sorted(n for _, n in self.cells))
        self.assertEqual(sorted(q.finished), sorted(n for _, n in self.cells))
        self.assertEqual(q.failed, {})

    def test_memory_warning_pauses_one_of_two_runs(self):
        q = self.queue()
        q.tick(), q.tick()
        self.assertEqual(len(q.running), 2)
        self.mem = dict(WARNING)
        q.tick()
        self.assertEqual(sum(r.paused for r in q.running), 1)
        open(os.path.join(self.log_dir, "STOP"), "w").close()
        self.assertFalse(q.tick())
        self.assertTrue(all(p.poll() is not None for p in self.procs))


class TestCloudOptions(unittest.TestCase):
    def test_cores_specification(self):
        cores = fq.parse_cores("burgers:5=3, burgers:2=2")
        self.assertEqual(cores({"setting": "burgers", "N": 5, "arch": "Dil"}), 3)
        self.assertEqual(cores({"setting": "burgers", "N": 2, "arch": "Dil"}), 2)
        self.assertEqual(cores({"setting": "burgers", "N": 1, "arch": "Dil"}), 1)
        self.assertEqual(cores({"setting": "explicit_cfl0.9", "N": 5, "arch": "Dil"}), 1)
        self.assertEqual(fq.parse_cores("")({"setting": "burgers", "N": 5}), 1)

    def test_longer_trained_extra_runs(self):
        cell = {"arch": "Dil", "setting": "explicit_cfl0.9", "N": 1, "seed": 0, "updates": 10}
        cmd = fq.run_command("/py", cell)
        self.assertEqual(cmd[-2:], ["--updates", "10"])
        self.assertNotIn("--updates", fq.run_command("/py", {"arch": "Dil", "setting": "burgers", "N": 5, "seed": 3}))
        base = dict(cell)
        base.pop("updates")
        self.assertEqual(fq.estimated_minutes(cell), 10 * fq.estimated_minutes(base))
        line = 'todo  {"arch": "Dil", "setting": "explicit_cfl0.9", "N": 1, "seed": 0, "updates": 10}  some_run_name'
        self.assertEqual(fq.parse_cells(line), [(cell, "some_run_name")])

    def test_runs_to_start_first(self):
        self.assertEqual(fq.parse_first("explicit_cfl0.9:1:0, implicit_cfl3.0:1:0"),
                         {("explicit_cfl0.9", 1, 0), ("implicit_cfl3.0", 1, 0)})
        self.assertEqual(fq.parse_first(""), set())

    def test_burgers_runs_are_ordered_before_advection_runs_and_longer_before_shorter(self):
        order = sorted(({"arch": "Dil", "setting": s, "N": N} for s in ("explicit_cfl0.9", "burgers") for N in (1, 2, 5)),
                       key=fq.estimated_minutes, reverse=True)
        self.assertEqual([(c["setting"], c["N"]) for c in order],
                         [("burgers", 5), ("burgers", 2), ("burgers", 1), ("explicit_cfl0.9", 5),
                          ("explicit_cfl0.9", 2), ("explicit_cfl0.9", 1)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
