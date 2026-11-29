"""Matched cumulative-update study of joint, correction-only and emulator-only training."""
import json
import os
from pathlib import Path
from time import perf_counter
os.environ.setdefault("MPLCONFIGDIR","/tmp/emusup-mpl")
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

import emusup
from burgers_correction import (ROOT,Corrector,residual,advance,get_config,bootstrap)
from burgers_emulator_correction import (load_frozen,corrected,forecast,TRAIN_DATA,sha)
from burgers_frozen_certificate import reference,rmse,median_time

OUT=ROOT/"results/burgers_joint"
PREVIOUS=ROOT/"results/burgers_emulator_correction"
ARMS=("joint","correction_only","emulator_only")
TEST_SEED=20261202
BATCH=64


def start_pair(seed,arm):
    base,_=load_frozen(seed)
    correction=None if arm=="emulator_only" else eqx.tree_deserialise_leaves(
        PREVIOUS/f"seed{seed}/model.eqx",Corrector(seed))
    return base,correction


def output(pair,x,arm):
    base,correction=pair
    if arm=="correction_only":
        base=jax.tree_util.tree_map(lambda a: jax.lax.stop_gradient(a) if eqx.is_array(a) else a,base)
    s=jax.vmap(base)(x[:,None])[:,0]
    return s if correction is None else correction(x,s)


@eqx.filter_jit
def loss_value(pair,x,arm):
    return jnp.mean(residual(output(pair,x,arm),x)**2)


@eqx.filter_jit
def train_chunk(params,state,static,opt,x,indices,arm):
    def step(carry,idx):
        params,state=carry
        def loss(p):
            return loss_value(eqx.combine(p,static),x[idx],arm)
        value,grad=jax.value_and_grad(loss)(params)
        updates,state=opt.update(grad,state,params)
        # Base learning rate is one third of the correction learning rate.
        updates=(jax.tree_util.tree_map(lambda a:a/3,updates[0]),updates[1])
        return (eqx.apply_updates(params,updates),state),value
    return jax.lax.scan(step,(params,state),indices)


def train():
    raw=np.load(TRAIN_DATA)
    x=jnp.asarray(raw["train"][:,:20].reshape(-1,60))
    vx=jnp.asarray(raw["validation"][:,:20].reshape(-1,60))
    for arm in ARMS:
        budget=16000 if arm=="emulator_only" else 8000
        for seed in (0,1,2):
            dest=OUT/f"{arm}_seed{seed}"
            dest.mkdir(exist_ok=True)
            if (dest/"training.json").exists():
                assert json.loads((dest/"training.json").read_text())["runner_sha256"] in (sha(Path(__file__)),sha(OUT/"source_before_freeze_fix.py"))
                continue
            initial=start_pair(seed,arm)
            params,static=eqx.partition(initial,eqx.is_inexact_array)
            opt=optax.chain(optax.clip_by_global_norm(1),optax.adam(
                optax.warmup_cosine_decay_schedule(0.,.0003,300,budget,end_value=.000003)))
            state=opt.init(params)
            indices=jax.random.randint(jax.random.key(315),(budget,BATCH),0,len(x))
            step0=0
            best=float("inf")
            best_step=0
            elapsed=0
            history=[]
            meta=dest/"checkpoint.json"
            if meta.exists():
                saved=json.loads(meta.read_text())
                assert saved["source"] in (sha(Path(__file__)),sha(OUT/"source_before_freeze_fix.py"))
                params,state=eqx.tree_deserialise_leaves(dest/"checkpoint.eqx",(params,state))
                step0,best,best_step,elapsed=saved["step"],saved["best"],saved["best_step"],saved["seconds"]
                history=pd.read_csv(dest/"history.csv").to_dict("records")
            before=perf_counter()
            for step in range(step0,budget,500):
                (params,state),losses=train_chunk(params,state,static,opt,x,indices[step:step+500],arm)
                pair=eqx.combine(params,static)
                val=float(loss_value(pair,vx,arm))
                assert np.isfinite(val),(arm,seed,step)
                if val<best:
                    best,best_step=val,step+500
                    eqx.tree_serialise_leaves(dest/"model.eqx",pair)
                history.append(dict(step=step+500,training_loss=float(losses[-100:].mean()),validation_loss=val))
                pd.DataFrame(history).to_csv(dest/"history.csv",index=False)
                eqx.tree_serialise_leaves(dest/"checkpoint.eqx",(params,state))
                meta.write_text(json.dumps(dict(source=sha(Path(__file__)),step=step+500,best=best,
                    best_step=best_step,seconds=elapsed+perf_counter()-before)))
                print(f"{arm} seed={seed} step={step+500}/{budget} val={val:.7g}",flush=True)
            trained=eqx.combine(params,static)
            eqx.tree_serialise_leaves(dest/"final.eqx",trained)
            diffs=[float(jnp.max(abs(a-b))) for a,b in zip(
                jax.tree_util.tree_leaves(trained[0]),jax.tree_util.tree_leaves(initial[0])) if eqx.is_array(a)]
            change=max(diffs)
            assert (change==0) if arm=="correction_only" else (change>0)
            (dest/"training.json").write_text(json.dumps(dict(arm=arm,seed=seed,
                updates=budget,cumulative_equation_updates=16000,best_step=best_step,
                validation_equation_MSE=best,training_seconds=elapsed+perf_counter()-before,
                base_parameter_max_change=change,runner_sha256=sha(Path(__file__))),indent=2))


def evaluate():
    sim=emusup.build_train_simulator(get_config()).stepper
    c=get_config()
    x=np.asarray(emusup.make_ic_set(c.ic_test,60,200,jax.random.key(TEST_SEED))[:,0])
    cache=OUT/"evaluation.npz"
    if cache.exists():
        data=np.load(cache)
        assert np.array_equal(x,data["initial"])
        truth,tr=data["truth"],data["truth_rollout"]
    else:
        truth,_,res=reference(x.astype(float))
        state=x[:100].astype(float)
        trajectory=[]
        for _ in range(20):
            state,_,_=reference(state)
            trajectory.append(state)
        tr=np.stack(trajectory,axis=1)
        np.savez_compressed(cache,initial=x,truth=truth,truth_rollout=tr,residual_max=res)
    xj=jnp.asarray(x)
    solver=np.asarray(advance(sim,xj,1))
    solver_tr=np.asarray(forecast(None,None,sim,xj[:100],"solver",1))
    baseline=rmse(solver,truth)
    baseline_tr=rmse(solver_tr,tr)
    norm=np.maximum(np.sqrt(np.mean(truth**2,axis=-1)),1e-12)
    norm_tr=np.maximum(np.sqrt(np.mean(tr**2,axis=-1)),1e-12)
    results,timings,waves,curves=[],[],[],[]
    def record(name,seed,pred,trajectory):
        e,re=rmse(pred,truth),rmse(trajectory,tr)
        finite=bool(np.isfinite(pred).all() and np.isfinite(trajectory).all())
        row=dict(method=name,seed=seed,finite=finite,
            one_step_ratio=e.mean()/baseline.mean(),rollout20_ratio=re.mean()/baseline_tr.mean(),
            one_step_nRMSE_ratio=(e/norm).sum()/(baseline/norm).sum(),
            rollout20_nRMSE_ratio=(re/norm_tr).sum()/(baseline_tr/norm_tr).sum(),
            one_step_wins=int((e<baseline).sum()),
            rollout20_wins=int((re.mean(axis=1)<baseline_tr.mean(axis=1)).sum()),
            one_step_CI=bootstrap(e,baseline),rollout20_CI=bootstrap(re.mean(axis=1),baseline_tr.mean(axis=1)))
        results.append(row)
        waves.append(pd.DataFrame(dict(method=name,seed=seed,profile=np.arange(200),error=e,
                                      teacher_error=baseline)))
        curves.append(pd.DataFrame(dict(method=name,seed=seed,step=np.arange(1,21),
            error=re.mean(axis=0),teacher_error=baseline_tr.mean(axis=0))))
        print(json.dumps(row),flush=True)
    for n in (1,2,4):
        record(f"P{n}",-1,np.asarray(advance(sim,xj,n)),
               np.asarray(forecast(None,None,sim,xj[:100],"solver",n)))
        for size in (1,64):
            probe=xj[:size]
            timings.append(dict(method=f"P{n}",seed=-1,batch=size,one_step_ms=median_time(
                lambda:advance(sim,probe,n).block_until_ready()),rollout20_ms=median_time(
                lambda:forecast(None,None,sim,probe,"solver",n).block_until_ready())))
    for method in (*ARMS,"previous_pair"):
        for seed in (0,1,2):
            pair=start_pair(seed,"joint" if method=="previous_pair" else method)
            if method!="previous_pair":
                pair=eqx.tree_deserialise_leaves(OUT/f"{method}_seed{seed}/model.eqx",pair)
            base,correction=pair
            kind="frozen" if correction is None else "emulator_correction"
            pred=np.asarray(predict_pair(pair,xj))
            trajectory=np.asarray(forecast(base,correction,None,xj[:100],kind))
            record(method,seed,pred,trajectory)
            # Benchmark identical inference graphs regardless of how the pair was trained.
            for size in (1,64):
                probe=xj[:size]
                timings.append(dict(method=method,seed=seed,batch=size,one_step_ms=median_time(
                    lambda:predict_pair(pair,probe).block_until_ready()),rollout20_ms=median_time(
                    lambda:forecast(base,correction,None,probe,kind).block_until_ready())))
            dest=OUT/f"{method}_seed{seed}"
            dest.mkdir(exist_ok=True)
            np.savez_compressed(dest/"predictions.npz",one_step=pred,rollout=trajectory)
    pd.DataFrame(results).to_csv(OUT/"results.csv",index=False)
    pd.DataFrame(timings).to_csv(OUT/"timing.csv",index=False)
    pd.concat(waves,ignore_index=True).to_csv(OUT/"per_wave.csv",index=False)
    pd.concat(curves,ignore_index=True).to_csv(OUT/"rollout_curves.csv",index=False)
    audit=dict(test_seed=TEST_SEED,one_step_waves=200,forecast_waves=100,forecast_steps=20,
        data_sha256=sha(TRAIN_DATA),training_seed=310,validation_seed=311,updates="16000 cumulative per arm",
        base_peak_lr=.0001,correction_peak_lr=.0003,fine_training_labels=0,
        runner_sha256=sha(Path(__file__)),device=str(jax.devices()),
        initial_source_sha256=sha(OUT/"source_before_freeze_fix.py"),
        dependencies={f:sha(ROOT/"src"/f) for f in ("burgers_correction.py","burgers_emulator_correction.py","fast_models.py")})
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))


@eqx.filter_jit
def predict_pair(pair,x):
    base,correction=pair
    s=jax.vmap(base)(x[:,None])[:,0]
    return s if correction is None else correction(x,s)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train()
    evaluate()


if __name__=="__main__":
    main()
