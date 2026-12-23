"""Speed and memory of one configuration of the amplitude-mixing study on this machine (bench.py's method:
compile on 20 updates, then time BENCH_STEPS updates of the real training function).

    python src/ampmix_bench.py UNet burgers 1
"""
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax  # noqa: E402
import equinox as eqx  # noqa: E402
import exponax as ex  # noqa: E402
import emusup  # noqa: E402
import ampmix  # noqa: E402

STEPS = int(os.environ.get("BENCH_STEPS", "200"))


def main():
    arch, setting, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    S = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # S > 0: train S seeds in one vmapped computation
    cfg = ampmix.make_cfg(arch, setting, N, 0)
    train_sim = emusup.build_train_simulator(cfg)
    if S:
        import jax.numpy as jnp
        keys = jnp.stack([jax.random.key(s) for s in range(S)])
        network = eqx.filter_vmap(lambda k: emusup.build_network(cfg, k))(keys)
    else:
        network = emusup.build_network(cfg, jax.random.key(0))
    ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
    trj = jax.vmap(ex.rollout(train_sim, cfg.horizon_train(), include_init=True))(ic)
    windows = emusup.make_windows(trj, cfg.num_unrolled_steps + 1)
    loss_cfg = emusup.build_loss_config(cfg)
    opt = emusup.build_optimizer(cfg)
    if S:
        f = eqx.filter_jit(eqx.filter_vmap(emusup.train, in_axes=(eqx.if_array(0), None, None, None, None, None)))
    else:
        f = eqx.filter_jit(emusup.train)
    idx = emusup.make_batch_indices(windows.shape[0], 20, cfg.batch_size, jax.random.key(2))
    t = time.time()
    jax.block_until_ready(f(network, windows, loss_cfg, train_sim, opt, idx)[1])
    t_compile = time.time() - t
    idx = emusup.make_batch_indices(windows.shape[0], STEPS, cfg.batch_size, jax.random.key(2))
    t = time.time()
    jax.block_until_ready(f(network, windows, loss_cfg, train_sim, opt, idx)[1])
    ms = 1000 * (time.time() - t) / STEPS
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    print(f"{arch:5s} {setting:16s} N={N} seeds-in-one={S}  windows={windows.shape[0]:6d}  compile {t_compile:5.1f}s  {ms:7.2f} ms/update"
          f"  -> {ms * cfg.num_training_steps / 60000:6.1f} min per run  peak memory {rss_mb:5.0f} MB"
          f"  XLA_FLAGS={os.environ.get('XLA_FLAGS', '<default>')}", flush=True)


if __name__ == "__main__":
    main()
