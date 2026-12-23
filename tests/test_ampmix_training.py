"""
Tests for the checkpointed training loop of src/ampmix.py: it must give what emusup's single scan gives.

    source ampmix_local.env && $AMPMIX_PYTHON -m unittest tests.test_ampmix_training -v
    AMPMIX_SLOW=1 ...   also trains one full October configuration through the checkpointed loop
"""
import dataclasses
import os
import sys
import tempfile
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import jax  # noqa: E402
import equinox as eqx  # noqa: E402
import exponax as ex  # noqa: E402
import emusup  # noqa: E402
import ampmix  # noqa: E402

OCT_RUNS = os.environ.get("AMPMIX_OCTOBER_RUNS", "")
SLOW = os.environ.get("AMPMIX_SLOW") == "1"


def training_inputs(cfg):
    """The arguments emusup.run passes to its training routine."""
    train_sim = emusup.build_train_simulator(cfg)
    network = emusup.build_network(cfg, jax.random.key(cfg.seed_init))
    ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
    trj = jax.vmap(ex.rollout(train_sim, cfg.horizon_train(), include_init=True))(ic)
    windows = emusup.make_windows(trj, cfg.num_unrolled_steps + 1)
    idx = emusup.make_batch_indices(windows.shape[0], cfg.num_training_steps, cfg.batch_size,
                                    jax.random.key(cfg.seed_shuffle))
    return network, windows, emusup.build_loss_config(cfg), train_sim, emusup.build_optimizer(cfg), idx


def weights(model):
    return [np.asarray(a) for a in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))]


def small(cfg, steps):
    return dataclasses.replace(cfg, num_training_steps=steps, warmup_steps=10, num_samples_train=64)


class Stop(Exception):
    pass


class TestCheckpointedTraining(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ampmix_ckpt_")
        self.ckpt = os.path.join(self.tmp, "run", "train.eqx")

    def assert_same(self, a, b, exact=False):
        (model_a, loss_a), (model_b, loss_b) = a, b
        check = np.testing.assert_array_equal if exact else (lambda x, y: np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-9))
        check(np.asarray(loss_a), np.asarray(loss_b))
        for x, y in zip(weights(model_a), weights(model_b), strict=True):
            check(x, y)

    def test_pieces_give_the_same_result_as_one_scan(self):
        cases = ((ampmix.make_cfg("FNO", "explicit_cfl0.9", 2, 0), 200, 60),   # pieces of 60, 60, 60, 20
                 (ampmix.make_cfg("Conv", "implicit_cfl3.0", 1, 1), 60, 20),
                 (ampmix.make_cfg("UNet", "burgers", 2, 0), 60, 25))
        for cfg, steps, chunk in cases:
            inputs = training_inputs(small(cfg, steps))
            one = emusup.train_in_one_scan(*inputs)
            path = os.path.join(self.tmp, cfg.name(), "train.eqx")
            cut = ampmix.make_checkpointed_train(path, chunk, log=lambda m: None)(*inputs)
            self.assert_same(one, cut)
            dev = float(np.max(np.abs(np.asarray(one[1]) - np.asarray(cut[1])) / np.abs(np.asarray(one[1]))))
            print(f"\n  {cfg.network.split(';')[0]}: largest relative loss difference, pieces vs one scan = {dev:.1e}")
            self.assertTrue(np.all(np.isfinite(np.asarray(cut[1]))))
            self.assertEqual(len(np.asarray(cut[1])), steps)

    def test_interrupted_run_resumes_to_exactly_the_same_result(self):
        inputs = training_inputs(small(ampmix.make_cfg("FNO", "implicit_cfl3.0", 5, 0), 120))
        whole = ampmix.make_checkpointed_train(os.path.join(self.tmp, "whole", "train.eqx"), 30, log=lambda m: None)(*inputs)
        messages = []

        def stop_after_two_pieces(m):
            messages.append(m)
            if sum("updates" in x for x in messages) == 2:
                raise Stop

        with self.assertRaises(Stop):
            ampmix.make_checkpointed_train(self.ckpt, 30, log=stop_after_two_pieces)(*inputs)
        self.assertTrue(os.path.exists(self.ckpt))
        resumed_log = []
        resumed = ampmix.make_checkpointed_train(self.ckpt, 30, log=resumed_log.append)(*inputs)
        self.assertTrue(any("resuming from checkpoint at update 60/120" in m for m in resumed_log), resumed_log)
        self.assertEqual(sum("updates  loss" in m for m in resumed_log), 2)  # only the two missing pieces ran
        self.assert_same(whole, resumed, exact=True)

    def test_checkpoint_of_another_run_is_not_used(self):
        other = training_inputs(small(ampmix.make_cfg("FNO", "implicit_cfl3.0", 1, 0), 40))
        ampmix.make_checkpointed_train(self.ckpt, 20, log=lambda m: None)(*other)
        inputs = training_inputs(small(ampmix.make_cfg("FNO", "implicit_cfl3.0", 1, 3), 60))
        log = []
        got = ampmix.make_checkpointed_train(self.ckpt, 20, log=log.append)(*inputs)
        self.assertTrue(any("different run" in m for m in log), log)
        clean = ampmix.make_checkpointed_train(os.path.join(self.tmp, "clean", "train.eqx"), 20, log=lambda m: None)(*inputs)
        self.assert_same(clean, got, exact=True)

    def test_non_finite_loss_stops_the_run_at_the_first_piece(self):
        network, windows, loss_cfg, sim, opt, idx = training_inputs(small(ampmix.make_cfg("FNO", "explicit_cfl0.9", 1, 0), 90))
        # one poisoned training example that the first 30 updates never draw and update 36 does
        k, n = 7, int(windows.shape[0])
        idx = np.array(idx)
        idx[:30] = np.where(idx[:30] == k, (k + 1) % n, idx[:30])
        idx[35, 0] = k
        bad = windows.at[k].set(float("nan"))
        log = []
        with self.assertRaises(ampmix.TrainingDiverged) as raised:
            ampmix.make_checkpointed_train(self.ckpt, 30, log=log.append)(network, bad, loss_cfg, sim, opt, jax.numpy.asarray(idx))
        self.assertIn("between updates 30 and 60", str(raised.exception))
        self.assertEqual(sum("updates  loss" in m for m in log), 1)  # stopped in the second piece, not at the end

    def test_run_cell_removes_its_checkpoint_and_restores_the_default_routine(self):
        old = emusup.RUNS_DIR
        emusup.RUNS_DIR = os.path.join(self.tmp, "runs")
        self.addCleanup(setattr, emusup, "RUNS_DIR", old)
        cfg = dataclasses.replace(ampmix.make_cfg("FNO", "explicit_cfl0.9", 1, 0), num_training_steps=40,
                                  warmup_steps=5, num_samples_train=40, num_samples_test=3, temporal_horizon_test=8)
        ckpt = ampmix.checkpoint_path(cfg)
        self.assertTrue(ckpt.startswith(self.tmp))
        ampmix.run_cell(cfg, verbose=False, chunk=10)
        self.assertTrue(ampmix.is_complete(cfg))
        self.assertFalse(os.path.exists(os.path.dirname(ckpt)))
        self.assertIs(emusup.TRAIN_FN, emusup.train_in_one_scan)

    @unittest.skipUnless(SLOW and os.path.isdir(OCT_RUNS), "set AMPMIX_SLOW=1 (needs the October archive)")
    def test_full_checkpointed_run_reproduces_an_october_run(self):
        cfg = ampmix.make_cfg("FNO", "explicit_cfl0.9", 2, 1)
        emusup.TRAIN_FN = ampmix.make_checkpointed_train(self.ckpt, ampmix.default_chunk(cfg.num_training_steps),
                                                         log=lambda m: None)
        self.addCleanup(setattr, emusup, "TRAIN_FN", emusup.train_in_one_scan)
        out = emusup.run(cfg, verbose=False)
        old = emusup.RUNS_DIR
        emusup.RUNS_DIR = OCT_RUNS
        self.addCleanup(setattr, emusup, "RUNS_DIR", old)
        stored = emusup.load_metrics(cfg)
        dev = float(np.max(np.abs(out["error_emulator"] / stored.error_emulator.to_numpy() - 1)))
        print(f"\n  checkpointed retraining of {cfg.name()}: largest relative deviation from October = {dev:.2e}")
        np.testing.assert_allclose(out["error_emulator"], stored.error_emulator.to_numpy(), rtol=1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
