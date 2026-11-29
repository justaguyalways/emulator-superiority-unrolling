"""Evaluate frozen Burgers UNets on identical one-step inputs. Run from the repository."""
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/emusup-mpl")
import equinox as eqx
import jax
import numpy as np
import pandas as pd

import emusup
from fast_models import accelerate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/burgers_frozen_certificate"
MODELS = ROOT / "results/extension_2026_11_22/runs"
SEEDS = {"fresh": 20261129, "historical": 20}
COUNT = 100
SWEEPS = (1, 4, 16, 64)
SCALE = 2**24


def weights(z):
    left, right = np.roll(z, 1, axis=-1), np.roll(z, -1, axis=-1)
    return .1 + 4 * np.maximum(z + left, 0), .1 + 4 * np.maximum(-z - right, 0)


def picard(z, x):
    left, right = weights(z)
    n = z.shape[-1]
    i = np.arange(n)
    a = np.zeros((*z.shape, n))
    a[:, i, i] = 1 + left + right
    a[:, i, (i-1) % n] = -left
    a[:, i, (i+1) % n] = -right
    return np.linalg.solve(a, x[..., None])[..., 0]


def reference(x):
    z = x.copy()
    for iteration in range(1, 501):
        new = picard(z, x)
        if np.max(np.abs(new - z)) < 1e-13:
            break
        z = new
    left, right = weights(new)
    residual = new - x + left*(new-np.roll(new,1,axis=-1)) + right*(new-np.roll(new,-1,axis=-1))
    assert np.max(np.abs(residual)) < 2e-12
    return new, iteration, float(np.max(np.abs(residual)))


def quantize(x):
    scaled = np.asarray(x, dtype=np.float64) * SCALE
    if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) > 1.5*SCALE:
        raise ValueError("Input outside the range used for the int64 overflow proof")
    return np.floor(scaled).astype(np.int64), np.ceil(scaled).astype(np.int64)


def residual_interval(candidate, x):
    """Rigorous max-norm Picard residual using a checked binary64 approximate solve."""
    approximate = picard(candidate[None, :], x[None, :])[0]
    v, z, rhs = ([Fraction(float(t)) for t in row] for row in (candidate, approximate, x))
    defect = []
    for i, value in enumerate(z):
        j = (i+1) % len(z)
        a = Fraction(1, 10) + 4*max(v[i]+v[i-1], 0)
        b = Fraction(1, 10) + 4*max(-v[i]-v[j], 0)
        defect.append(abs(value-rhs[i]+a*(value-z[i-1])+b*(value-z[j])))
    # The frozen matrix inverse has infinity norm one by the maximum principle.
    epsilon = max(defect)
    r = max(abs(old-new) for old,new in zip(v,z))
    return max(0,r-epsilon), r+epsilon


def contraction_gate(x, teacher, model):
    accept = np.zeros(len(x), dtype=bool)
    for i in np.flatnonzero(16*np.ptp(x,axis=-1) < 1):
        q = 16*(Fraction(float(x[i].max()))-Fraction(float(x[i].min())))
        if q >= 1:
            continue
        lower_s, _ = residual_interval(teacher[i], x[i])
        _, upper_m = residual_interval(model[i], x[i])
        # Convert max-norm bounds to the Euclidean norm used by RMSE.
        accept[i] = len(x[i])*(upper_m/(1-q))**2 < (lower_s/(1+q))**2
    return accept


def initial_box(xlo, xhi):
    return (np.broadcast_to(xlo.min(axis=-1, keepdims=True), xlo.shape),
            np.broadcast_to(xhi.max(axis=-1, keepdims=True), xhi.shape))


def tighten(xlo, xhi, lo, hi):
    """Exact integer interval propagation for one sweep of the nonlinear stencil."""
    leftlo, lefthi = np.roll(lo, 1, -1), np.roll(hi, 1, -1)
    rightlo, righthi = np.roll(lo, -1, -1), np.roll(hi, -1, -1)
    base = 10*SCALE
    left = (SCALE + 40*np.maximum(lo+leftlo, 0), SCALE + 40*np.maximum(hi+lefthi, 0))
    right = (SCALE + 40*np.maximum(-hi-righthi, 0), SCALE + 40*np.maximum(-lo-rightlo, 0))
    low, high = hi, lo
    for a in left:
        for b in right:
            den = base + a + b
            low = np.minimum(low, (base*xlo + a*leftlo + b*rightlo)//den)
            high = np.maximum(high, -((-base*xhi - a*lefthi - b*righthi)//den))
    return np.maximum(lo, low), np.minimum(hi, high)


def gap_lower_bound(teacher, model, lo, hi):
    """Lower bound sum (s-y)^2-(m-y)^2 using (s-m)(s+m-2y)."""
    sl, sh = quantize(teacher)
    ml, mh = quantize(model)
    dl, dh = sl-mh, sh-ml
    bl, bh = sl+ml-2*hi, sh+mh-2*lo
    return np.minimum.reduce([dl*bl, dl*bh, dh*bl, dh*bh]).sum(axis=-1)


def interval_gate(x, teacher, model, sweeps):
    xl, xh = quantize(x)
    lo, hi = initial_box(xl, xh)
    for _ in range(sweeps):
        lo, hi = tighten(xl, xh, lo, hi)
    return gap_lower_bound(teacher, model, lo, hi) > 0


@eqx.filter_jit
def predict(model, x):
    return jax.vmap(model)(x)


@eqx.filter_jit
def one(sim, x):
    return jax.vmap(sim.p1_step)(x)


@eqx.filter_jit
def two(sim, x):
    def update(u):
        first = sim.p1_step(u)
        return sim._picard_step(first, sim.assmble_rhs(u))
    return jax.vmap(update)(x)


def median_time(fn, repeats=31):
    fn()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        times.append((perf_counter()-start)*1e3)
    return float(np.median(times))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rmse(a, b):
    return np.sqrt(np.mean((a-b)**2, axis=-1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model_paths = sorted(MODELS.glob("burg*/summary.json"))
    assert len(model_paths) == 12
    cfg = emusup.Config(**json.loads(model_paths[0].read_text())["config"])
    assert (cfg.num_points, cfg.convection_difficulty, tuple(cfg.linear_difficulties),
            cfg.train_simulator) == (60, -8., (0., 0., .2, 0., 0.), "fd;1.0;1")
    sim = emusup.build_train_simulator(cfg).stepper
    default_ref = emusup.build_test_simulator(cfg)
    arrays, details, manifest, checks = {}, [], {}, {}
    for split, seed in SEEDS.items():
        xj = emusup.make_ic_set(cfg.ic_test, 60, COUNT, jax.random.key(seed))
        x = np.asarray(xj[:, 0], dtype=np.float64)
        teacher = np.asarray(one(sim, xj)[:, 0], dtype=np.float64)
        p2 = np.asarray(two(sim, xj)[:, 0], dtype=np.float64)
        exact1 = picard(x, x)
        exact2 = picard(exact1, x)
        assert np.max(abs(exact1-teacher)) < 3e-6 and np.max(abs(exact2-p2)) < 3e-6
        xl,xh = quantize(x)
        boxes = {}
        lo, hi = initial_box(xl, xh)
        for k in range(1, max(SWEEPS)+1):
            lo, hi = tighten(xl,xh,lo,hi)
            if k in SWEEPS:
                boxes[k] = lo,hi
        # The gate only uses x, the teacher, the emulator and integer boxes.
        truth, iterations, res = reference(x)
        original = np.asarray(predict(default_ref, xj)[:,0])
        checks[split] = dict(reference_iterations=iterations, residual_max=res,
            max_original_reference_difference=float(np.max(abs(truth-original))),
            max_teacher_stencil_difference=float(np.max(abs(teacher-exact1))),
            max_p2_stencil_difference=float(np.max(abs(p2-exact2))),
            simple_global_q_min=float((16*np.ptp(x,axis=-1)).min()),
            simple_global_q_max=float((16*np.ptp(x,axis=-1)).max()),
            simple_global_q_below_one=int(np.sum(16*np.ptp(x,axis=-1)<1)))
        for lo,hi in boxes.values():
            assert np.all(lo/SCALE <= truth+2e-12) and np.all(truth-2e-12 <= hi/SCALE)
        arrays[split] = xj,x,teacher,p2,truth,boxes,original
    for path in model_paths:
        meta = json.loads(path.read_text())
        c = emusup.Config(**meta["config"])
        assert (c.ic_test,c.train_simulator,c.test_simulator,c.linear_difficulties,c.convection_difficulty,
                c.num_points) == (cfg.ic_test,cfg.train_simulator,cfg.test_simulator,cfg.linear_difficulties,
                                  cfg.convection_difficulty,cfg.num_points)
        model = emusup.build_network(c,jax.random.key(c.seed_init))
        if meta["provenance"]["backend"] == "fast":
            model = accelerate(model,c.network)
        checkpoint = path.parent/"model.eqx"
        model = eqx.tree_deserialise_leaves(checkpoint,model)
        manifest[c.name()] = digest(checkpoint)
        for split,(xj,x,teacher,p2,truth,boxes,original) in arrays.items():
            pred = np.asarray(predict(model,xj)[:,0],dtype=np.float64)
            te,me,pe = [rmse(candidate,truth) for candidate in (teacher,pred,p2)]
            row = pd.DataFrame(dict(split=split, profile=np.arange(COUNT), model=c.name(), mode=c.train_mode,
                unroll=c.num_unrolled_steps, seed=c.seed_init, teacher=te, emulator=me, two_picard=pe,
                actual_win=me<te, original_ref_win=rmse(pred,original)<rmse(teacher,original)))
            row["contraction_accept"] = contraction_gate(x, teacher, pred)
            assert not np.any(row.contraction_accept & ~(me<te))
            for k,(lo,hi) in boxes.items():
                row[f"accept_{k}"] = gap_lower_bound(teacher,pred,lo,hi)>0
                assert not np.any(row[f"accept_{k}"] & ~(me<te))
            if split=="historical":
                old = np.load(path.parent/"per_sample_errors.npz")["emulator"][0]
                assert np.max(abs(old-rmse(pred,original)/np.sqrt(np.mean(original**2,axis=-1)))) < 1e-5
            details.append(row)
        print("Evaluated", c.name(),flush=True)
    rows = pd.concat(details,ignore_index=True)
    rows.to_csv(OUT/"one_step_pairs.csv",index=False)
    summaries = []
    for keys,g in rows.groupby(["split","mode","unroll","seed"]):
        rec = dict(zip(["split","mode","unroll","seed"],keys))
        rec.update(contraction_certified=int(g.contraction_accept.sum()), wins=int(g.actual_win.sum()), examples=len(g), model_ratio=g.emulator.sum()/g.teacher.sum(),
                   two_picard_ratio=g.two_picard.sum()/g.teacher.sum(), model_beats_two=int((g.emulator<g.two_picard).sum()),
                   default_reference_win_changes=int((g.actual_win!=g.original_ref_win).sum()))
        for k in SWEEPS:
            accept = g[f"accept_{k}"]
            rec[f"certified_{k}"] = int(accept.sum())
            rec[f"hybrid_ratio_{k}"] = np.where(accept,g.emulator,g.teacher).sum()/g.teacher.sum()
        summaries.append(rec)
    pd.DataFrame(summaries).to_csv(OUT/"per_model.csv",index=False)
    # Single-wave end-to-end latency includes dispatch and CPU transfer for the integer gate.
    probe = arrays["fresh"][0][:1]
    def hybrid(k):
        s = np.asarray(one(sim,probe)[:,0])
        m = np.asarray(predict(model,probe)[:,0])
        accept = interval_gate(np.asarray(probe[:,0]),s,m,k)
        return np.where(accept[:,None],m,s)
    timings = {"P1":median_time(lambda: one(sim,probe).block_until_ready()),
               "P2":median_time(lambda: two(sim,probe).block_until_ready()),
               "UNet":median_time(lambda: predict(model,probe).block_until_ready())}
    for k in SWEEPS:
        timings[f"hybrid_{k}"] = median_time(lambda:hybrid(k))
    split_metrics = {}
    for split, group in rows.groupby("split"):
        g = group.assign(hybrid=np.where(group.accept_64, group.emulator, group.teacher),
                         oracle=np.minimum(group.emulator,group.teacher))
        # The sampling unit is the wave. Keep the same 12 frozen models in each draw.
        avg = g.groupby("profile")[["teacher","emulator","two_picard","hybrid","oracle"]].mean()
        idx = np.random.default_rng(7229).integers(0,len(avg),(10000,len(avg)))
        ratios = {}
        for col in avg.columns[1:]:
            nums = avg[col].to_numpy()
            dens = avg.teacher.to_numpy()
            draws = nums[idx].sum(axis=1)/dens[idx].sum(axis=1)
            ratios[col] = dict(ratio=nums.sum()/dens.sum(),
                               paired_wave_bootstrap_95=np.quantile(draws,[.025,.975]).tolist())
        split_metrics[split] = dict(ratios=ratios, wins=int(g.actual_win.sum()),
            certified=int(g.accept_64.sum()), false_accepts=int((g.accept_64 & ~g.actual_win).sum()),
            contraction_certified=int(g.contraction_accept.sum()),
            two_picard_winning_profiles=int((avg.two_picard<avg.teacher).sum()),
            emulator_beats_two=int((g.emulator<g.two_picard).sum()))
    audit = dict(summaries=split_metrics, seeds=SEEDS, profiles_per_split=COUNT, sources=manifest, checks=checks,
                 timing_ms=timings, device=str(jax.devices()), runner_sha256=digest(Path(__file__)))
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps({"checks":checks,"ms":timings},indent=2),flush=True)


if __name__ == "__main__":
    main()
