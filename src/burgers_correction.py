"""Residual-trained correction of the existing Burgers teacher. No fine training targets."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/emusup-mpl")
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

import emusup
from burgers_frozen_certificate import (picard, reference, rmse, interval_gate,
                                       median_time, predict)
from fast_models import accelerate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/burgers_correction"
OLD = ROOT/"results/extension_2026_11_22/runs"
BUDGET = 8000
BATCH = 64
HORIZON = 20


def residual(y, x):
    left = jnp.roll(y, 1, axis=-1)
    right = jnp.roll(y, -1, axis=-1)
    a = .1 + 4*jnp.maximum(y+left, 0)
    b = .1 + 4*jnp.maximum(-y-right, 0)
    return y-x+a*(y-left)+b*(y-right)


class Corrector(eqx.Module):
    weights: tuple
    biases: tuple

    def __init__(self, seed):
        sizes = (4, 24, 24, 24, 1)
        keys = jax.random.split(jax.random.key(seed), 4)
        self.weights = tuple(jax.random.normal(k,(5*ni,no))*jnp.sqrt(2/(5*ni))
                             for k,ni,no in zip(keys,sizes[:-1],sizes[1:]))
        self.weights = (*self.weights[:-1],jnp.zeros_like(self.weights[-1]))
        self.biases = tuple(jnp.zeros(n) for n in sizes[1:])

    def __call__(self, x, teacher):
        z = jnp.stack([x,teacher,teacher-x,residual(teacher,x)],axis=-1)
        for i,(weight,bias) in enumerate(zip(self.weights,self.biases)):
            patches = jnp.concatenate([jnp.roll(z,k,axis=-2) for k in range(-2,3)],axis=-1)
            z = patches@weight+bias
            if i<3:
                z = jax.nn.tanh(z)
        return teacher + .1*z[...,0]


@eqx.filter_jit
def infer(model,x,s):
    return model(x,s)


@eqx.filter_jit
def advance(sim,x,n):
    def step(z):
        rhs = sim.assmble_rhs(z[None])
        def body(_,v):
            return sim._picard_step(v,rhs)
        return jax.lax.fori_loop(0,n,body,z[None])[0]
    return jax.vmap(step)(x)


@eqx.filter_jit
def chunk(model,state,opt,x,s,indices):
    def body(carry,idx):
        model,state = carry
        def loss(m):
            return jnp.mean(residual(m(x[idx],s[idx]),x[idx])**2)
        loss,grad = eqx.filter_value_and_grad(loss)(model)
        updates,state = opt.update(grad,state,model)
        return (eqx.apply_updates(model,updates),state),loss
    return jax.lax.scan(body,(model,state),indices)


@eqx.filter_jit
def objective(model,x,s):
    return jnp.mean(residual(model(x,s),x)**2)


def get_config():
    path = sorted(OLD.glob("burg*sup_N1*/summary.json"))[0]
    return emusup.Config(**json.loads(path.read_text())["config"])


def make_states(sim,c,seed,count):
    initial = emusup.make_ic_set(c.ic_test,60,count,jax.random.key(seed))[:,0]
    states = [np.asarray(initial)]
    for _ in range(HORIZON):
        states.append(np.asarray(advance(sim,jnp.asarray(states[-1]),1)))
    return np.stack(states,axis=1)


def train(sim,c):
    cache = OUT/"teacher_data.npz"
    if not cache.exists():
        tr = make_states(sim,c,310,500)
        va = make_states(sim,c,311,100)
        np.savez_compressed(cache,train=tr,validation=va)
    data = np.load(cache)
    x,s = (jnp.asarray(data["train"][:,i:i+HORIZON].reshape(-1,60)) for i in (0,1))
    vx,vs = (jnp.asarray(data["validation"][:,i:i+HORIZON].reshape(-1,60)) for i in (0,1))
    opt = optax.chain(optax.clip_by_global_norm(1),optax.adam(
        optax.warmup_cosine_decay_schedule(0.,.001,300,BUDGET,end_value=.00001)))
    for seed in (0,1,2):
        dest = OUT/f"seed{seed}"
        dest.mkdir(exist_ok=True)
        if (dest/"training.json").exists():
            continue
        model = Corrector(seed)
        state = opt.init(model)
        indices = jax.random.randint(jax.random.key(312),(BUDGET,BATCH),0,len(x))
        history = []
        best = float("inf")
        best_step = 0
        start = perf_counter()
        for step in range(0,BUDGET,500):
            (model,state),losses = chunk(model,state,opt,x,s,indices[step:step+500])
            val = float(objective(model,vx,vs))
            if val<best:
                best,best_step = val,step+500
                eqx.tree_serialise_leaves(dest/"model.eqx",model)
            history.append(dict(step=step+500,train_loss=float(losses[-100:].mean()),validation_loss=val))
            pd.DataFrame(history).to_csv(dest/"history.csv",index=False)
            print(f"seed={seed} step={step+500} train={history[-1]['train_loss']:.6g} val={val:.6g}",flush=True)
        eqx.tree_serialise_leaves(dest/"final.eqx",model)
        (dest/"training.json").write_text(json.dumps(dict(seed=seed,updates=BUDGET,best_step=best_step,
            validation_equation_MSE=best,training_seconds=perf_counter()-start,
            parameters=sum(a.size for a in jax.tree_util.tree_leaves(model)),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))


def rollout(sim,x,method,model=None):
    outputs = []
    for _ in range(HORIZON):
        if method=="correction":
            teacher = advance(sim,jnp.asarray(x),1)
            x = np.asarray(infer(model,jnp.asarray(x),teacher))
        elif method=="frozen":
            x = np.asarray(predict(model,jnp.asarray(x[:,None]))[:,0])
        else:
            x = picard(x,x) if method==1 else np.asarray(advance(sim,jnp.asarray(x),method),dtype=np.float64)
        outputs.append(x.copy())
    return np.stack(outputs,axis=1)


def bootstrap(a,b):
    idx = np.random.default_rng(313).integers(0,len(a),(5000,len(a)))
    return np.quantile(a[idx].sum(axis=1)/b[idx].sum(axis=1),[.025,.975]).tolist()


def evaluate(sim,c):
    # The split was specified before evaluating the trained models.
    x = np.asarray(emusup.make_ic_set(c.ic_test,60,200,jax.random.key(20261130))[:,0])
    s = np.asarray(advance(sim,jnp.asarray(x),1),dtype=np.float64)
    p2 = np.asarray(advance(sim,jnp.asarray(x),2),dtype=np.float64)
    p4 = np.asarray(advance(sim,jnp.asarray(x),4),dtype=np.float64)
    truth,it,res = reference(x.astype(np.float64))
    assert np.max(abs(s-picard(x.astype(np.float64),x.astype(np.float64))))<3e-6
    err = rmse(s,truth)
    ref_path = OUT/"evaluation_data.npz"
    if ref_path.exists():
        truth_rollout = np.load(ref_path)["truth_rollout"]
    else:
        state = x[:100].astype(np.float64)
        ys = []
        for _ in range(HORIZON):
            state,_,_ = reference(state)
            ys.append(state)
        truth_rollout = np.stack(ys,axis=1)
        np.savez_compressed(ref_path,initial=x,truth=truth,truth_rollout=truth_rollout)
    base_rollout = rollout(sim,x[:100].astype(np.float64),1)
    base_err = rmse(base_rollout,truth_rollout).mean(axis=1)
    records,per_sample,timings = [],[],{}
    probe = jnp.asarray(x[:1])
    for method in (1,2,4):
        timings[f"P{method}_ms"] = median_time(lambda:advance(sim,probe,method).block_until_ready())
    for name,pred in [("P1",s),("P2",p2),("P4",p4)]:
        n = int(name[1:])
        trj = base_rollout if n==1 else rollout(sim,x[:100],n)
        re = rmse(trj,truth_rollout).mean(axis=1)
        e = rmse(pred,truth)
        records.append(dict(method=name,seed=-1,one_step_ratio=e.mean()/err.mean(),
            rollout20_ratio=re.mean()/base_err.mean(),one_step_wins=int((e<err).sum()),
            rollout20_wins=int((re<base_err).sum())))
    for seed in (0,1,2):
        dest = OUT/f"seed{seed}"
        model = eqx.tree_deserialise_leaves(dest/"model.eqx",Corrector(seed))
        pred = np.asarray(infer(model,jnp.asarray(x),jnp.asarray(s)))
        assert np.isfinite(pred).all()
        e = rmse(pred,truth)
        accept = interval_gate(x.astype(np.float64),s,pred.astype(np.float64),64)
        assert not np.any(accept & (e>=err))
        trj = rollout(sim,x[:100],"correction",model)
        assert np.isfinite(trj).all()
        re = rmse(trj,truth_rollout).mean(axis=1)
        hybrid = np.where(accept,e,err)
        rec = dict(method="correction",seed=seed,one_step_ratio=e.mean()/err.mean(),
            one_step_CI=bootstrap(e,err),rollout20_ratio=re.mean()/base_err.mean(),
            rollout20_CI=bootstrap(re,base_err),one_step_wins=int((e<err).sum()),
            beats_P2=int((e<rmse(p2,truth)).sum()),certified=int(accept.sum()),
            hybrid_ratio=hybrid.sum()/err.sum(),rollout20_wins=int((re<base_err).sum()),
            rollout_max_abs=float(np.max(abs(trj))))
        records.append(rec)
        def corrected_step():
            teacher=advance(sim,probe,1)
            return infer(model,probe,teacher).block_until_ready()
        timings[f"correction_seed{seed}_ms"] = median_time(corrected_step)
        per_sample.append(pd.DataFrame(dict(seed=seed,profile=np.arange(len(x)),teacher=err,
            P2=rmse(p2,truth),corrected=e,certified=accept,hybrid=hybrid)))
        np.savez_compressed(dest/"predictions.npz",one_step=pred,rollout=trj)
        print(json.dumps(rec),flush=True)
        # Original supervised one-step UNet with the same initialization.
        old_path = sorted(OLD.glob(f"burg*sup_N1_H1_s{seed}-*/summary.json"))[0]
        meta = json.loads(old_path.read_text())
        cfg = emusup.Config(**meta["config"])
        frozen = accelerate(emusup.build_network(cfg,jax.random.key(seed)),cfg.network)
        frozen = eqx.tree_deserialise_leaves(old_path.parent/"model.eqx",frozen)
        fp = np.asarray(predict(frozen,jnp.asarray(x[:,None]))[:,0])
        fr = rollout(sim,x[:100],"frozen",frozen)
        fe,fre = rmse(fp,truth),rmse(fr,truth_rollout).mean(axis=1)
        records.append(dict(method="frozen_UNet_N1",seed=seed,one_step_ratio=fe.mean()/err.mean(),
            rollout20_ratio=fre.mean()/base_err.mean(),one_step_wins=int((fe<err).sum()),
            rollout20_wins=int((fre<base_err).sum())))
    pd.DataFrame(records).to_csv(OUT/"results.csv",index=False)
    pd.concat(per_sample,ignore_index=True).to_csv(OUT/"per_wave.csv",index=False)
    audit=dict(timing_ms=timings,reference_iterations=it,reference_residual_max=res,
        test_seed=20261130,test_waves=200,rollout_waves=100,rollout_steps=20,
        train_seed=310,validation_seed=311,training_waves=500,validation_waves=100,
        training_teacher_horizon=20,training_target="Nonlinear discrete equation residual only",
        devices=str(jax.devices()),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    c=get_config()
    sim=emusup.build_train_simulator(c).stepper
    train(sim,c)
    evaluate(sim,c)


if __name__=="__main__":
    main()
