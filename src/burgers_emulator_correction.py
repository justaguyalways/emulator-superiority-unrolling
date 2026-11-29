"""Train equation-residual corrections to frozen UNets, then benchmark solver-free inference."""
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
from fast_models import accelerate
from burgers_correction import (ROOT, OLD, Corrector, residual, chunk, objective,
                                advance, get_config, bootstrap, BUDGET, BATCH)
from burgers_frozen_certificate import reference, rmse, interval_gate, median_time, predict

OUT = ROOT/"results/burgers_emulator_correction"
TRAIN_DATA = ROOT/"results/burgers_correction/teacher_data.npz"
TEST_SEED = 20261201


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen(seed):
    path = sorted(OLD.glob(f"burg*sup_N1_H1_s{seed}-*/summary.json"))[0]
    meta = json.loads(path.read_text())
    c = emusup.Config(**meta["config"])
    model = emusup.build_network(c,jax.random.key(seed))
    if meta["provenance"]["backend"]=="fast":
        model = accelerate(model,c.network)
    return eqx.tree_deserialise_leaves(path.parent/"model.eqx",model),path.parent/"model.eqx"


def frozen_predictions(model,x):
    return np.concatenate([np.asarray(predict(model,jnp.asarray(x[i:i+128,None]))[:,0])
                           for i in range(0,len(x),128)])


@eqx.filter_jit
def corrected(frozen,corrector,x):
    estimate = jax.vmap(frozen)(x[:,None])[:,0]
    return corrector(x,estimate)


@eqx.filter_jit
def forecast(frozen,corrector,sim,x,method,n=1,horizon=20):
    def step(state,_):
        if method=="emulator_correction":
            value = corrected(frozen,corrector,state)
        elif method=="frozen":
            value = jax.vmap(frozen)(state[:,None])[:,0]
        else:
            value = advance(sim,state,n)
        return value,value
    return jax.lax.scan(step,x,None,length=horizon)[1].swapaxes(0,1)


def train():
    raw = np.load(TRAIN_DATA)
    x = raw["train"][:,:20].reshape(-1,60)
    vx = raw["validation"][:,:20].reshape(-1,60)
    opt = optax.chain(optax.clip_by_global_norm(1),optax.adam(
        optax.warmup_cosine_decay_schedule(0.,.001,300,BUDGET,end_value=.00001)))
    for seed in (0,1,2):
        dest = OUT/f"seed{seed}"
        dest.mkdir(exist_ok=True)
        frozen,path = load_frozen(seed)
        if (dest/"training.json").exists():
            assert json.loads((dest/"training.json").read_text())["frozen_sha256"]==sha(path)
            continue
        start = perf_counter()
        estimates = frozen_predictions(frozen,x)
        vestimates = frozen_predictions(frozen,vx)
        xj,sj,vxj,vsj = map(jnp.asarray,(x,estimates,vx,vestimates))
        model=Corrector(seed)
        assert float(jnp.max(abs(model(xj[:4],sj[:4])-sj[:4])))==0.
        state=opt.init(model)
        indices=jax.random.randint(jax.random.key(312),(BUDGET,BATCH),0,len(x))
        history,best,best_step=[],float("inf"),0
        for step in range(0,BUDGET,500):
            (model,state),losses=chunk(model,state,opt,xj,sj,indices[step:step+500])
            val=float(objective(model,vxj,vsj))
            assert np.isfinite(val)
            if val<best:
                best,best_step=val,step+500
                eqx.tree_serialise_leaves(dest/"model.eqx",model)
            history.append(dict(step=step+500,training_loss=float(losses[-100:].mean()),validation_loss=val))
            pd.DataFrame(history).to_csv(dest/"history.csv",index=False)
            print(f"seed={seed} step={step+500} validation={val:.7g}",flush=True)
        eqx.tree_serialise_leaves(dest/"final.eqx",model)
        info=dict(updates=BUDGET,best_step=best_step,validation_equation_MSE=best,
                  total_training_seconds=perf_counter()-start,parameters=6433,
                  frozen_path=str(path.relative_to(ROOT)),frozen_sha256=sha(path),
                  training_data_sha256=sha(TRAIN_DATA),runner_sha256=sha(Path(__file__)))
        (dest/"training.json").write_text(json.dumps(info,indent=2))


def evaluate():
    c=get_config()
    sim=emusup.build_train_simulator(c).stepper
    datafile=OUT/"evaluation.npz"
    x=np.asarray(emusup.make_ic_set(c.ic_test,60,200,jax.random.key(TEST_SEED))[:,0])
    if datafile.exists():
        data=np.load(datafile)
        assert np.array_equal(x,data["initial"])
        truth,truth_rollout=data["truth"],data["truth_rollout"]
    else:
        truth,_,res=reference(x.astype(np.float64))
        ys=[]
        state=x[:100].astype(np.float64)
        for _ in range(20):
            state,_,_=reference(state)
            ys.append(state)
        truth_rollout=np.stack(ys,axis=1)
        np.savez_compressed(datafile,initial=x,truth=truth,truth_rollout=truth_rollout,
                            reference_residual_max=res)
    records,waves,rolls,timing,validation=[],[],[],[],[]
    xj=jnp.asarray(x)
    # All methods use float32 for inference, and the same double precision scoring reference.
    one=np.asarray(advance(sim,xj,1))
    te=rmse(one,truth)
    tr=np.asarray(forecast(None,None,sim,xj[:100],"solver",1))
    trerr=rmse(tr,truth_rollout)
    trmean=trerr.mean(axis=1)
    norms=np.maximum(np.sqrt(np.mean(truth**2,axis=-1)),1e-12)
    rnorms=np.maximum(np.sqrt(np.mean(truth_rollout**2,axis=-1)),1e-12)
    def record(name,seed,pred,trajectory):
        e=rmse(pred,truth)
        re=rmse(trajectory,truth_rollout)
        finite=bool(np.isfinite(pred).all() and np.isfinite(trajectory).all())
        row=dict(method=name,seed=seed,finite=finite,one_step_ratio=e.mean()/te.mean(),
            rollout20_ratio=re.mean()/trerr.mean(),one_step_nRMSE_ratio=(e/norms).sum()/(te/norms).sum(),
            rollout20_nRMSE_ratio=(re/rnorms).sum()/(trerr/rnorms).sum(),
            one_step_wins=int((e<te).sum()),rollout20_wins=int((re.mean(axis=1)<trmean).sum()),
            one_step_CI=bootstrap(e,te),rollout20_CI=bootstrap(re.mean(axis=1),trmean))
        records.append(row)
        waves.append(pd.DataFrame(dict(method=name,seed=seed,profile=np.arange(200),error=e,teacher_error=te)))
        rolls.append(pd.DataFrame(dict(method=name,seed=seed,step=np.arange(1,21),
                                      error=re.mean(axis=0),teacher_error=trerr.mean(axis=0))))
        print(json.dumps(row),flush=True)
        return e
    for n in (1,2,4):
        pred=one if n==1 else np.asarray(advance(sim,xj,n))
        trajectory=tr if n==1 else np.asarray(forecast(None,None,sim,xj[:100],"solver",n))
        record(f"P{n}",-1,pred,trajectory)
        for size in (1,64):
            probe=xj[:size]
            timing.append(dict(method=f"P{n}",seed=-1,batch=size,one_step_ms=median_time(
                lambda:advance(sim,probe,n).block_until_ready()),rollout20_ms=median_time(
                lambda:forecast(None,None,sim,probe,"solver",n).block_until_ready())))
    for seed in (0,1,2):
        dest=OUT/f"seed{seed}"
        frozen,path=load_frozen(seed)
        before=sha(path)
        model=eqx.tree_deserialise_leaves(dest/"model.eqx",Corrector(seed))
        pred=np.asarray(corrected(frozen,model,xj))
        unfused=np.asarray(model(xj,jnp.asarray(frozen_predictions(frozen,x))))
        assert np.max(abs(pred-unfused))<1e-5
        trajectory=np.asarray(forecast(frozen,model,None,xj[:100],"emulator_correction"))
        e=record("emulator_correction",seed,pred,trajectory)
        accept=interval_gate(x.astype(np.float64),one.astype(np.float64),pred.astype(np.float64),64)
        assert not np.any(accept & (e>=te))
        records[-1].update(certified=int(accept.sum()),certified_choice_ratio=np.where(accept,e,te).sum()/te.sum())
        bare=np.asarray(predict(frozen,xj[:,None])[:,0])
        bare_tr=np.asarray(forecast(frozen,None,None,xj[:100],"frozen"))
        record("frozen_UNet",seed,bare,bare_tr)
        # Re-evaluate the previous teacher-correction model on the new test waves.
        previous=eqx.tree_deserialise_leaves(ROOT/f"results/burgers_correction/seed{seed}/model.eqx",Corrector(seed))
        previous_pred=np.asarray(previous(xj,jnp.asarray(one)))
        st=xj[:100]
        previous_trajectory=[]
        for _ in range(20):
            st=previous(st,advance(sim,st,1))
            previous_trajectory.append(np.asarray(st))
        record("solver_correction",seed,previous_pred,np.stack(previous_trajectory,axis=1))
        for size in (1,64):
            probe=xj[:size]
            timing.append(dict(method="emulator_correction",seed=seed,batch=size,
                one_step_ms=median_time(lambda:corrected(frozen,model,probe).block_until_ready()),
                rollout20_ms=median_time(lambda:forecast(frozen,model,None,probe,"emulator_correction").block_until_ready())))
            timing.append(dict(method="frozen_UNet",seed=seed,batch=size,
                one_step_ms=median_time(lambda:predict(frozen,probe[:,None]).block_until_ready()),
                rollout20_ms=median_time(lambda:forecast(frozen,None,None,probe,"frozen").block_until_ready())))
        assert sha(path)==before==json.loads((dest/"training.json").read_text())["frozen_sha256"]
        validation.append(dict(seed=seed,frozen_hash_unchanged=True,
                               fused_max_difference=float(np.max(abs(pred-unfused)))))
        np.savez_compressed(dest/"predictions.npz",one_step=pred,rollout=trajectory,
                            frozen=bare,frozen_rollout=bare_tr,certificate_accept=accept)
    pd.DataFrame(records).to_csv(OUT/"results.csv",index=False)
    pd.concat(waves,ignore_index=True).to_csv(OUT/"per_wave.csv",index=False)
    pd.concat(rolls,ignore_index=True).to_csv(OUT/"rollout_curves.csv",index=False)
    pd.DataFrame(timing).to_csv(OUT/"timing.csv",index=False)
    audit=dict(test_seed=TEST_SEED,test_waves=200,rollout_waves=100,rollout_steps=20,
        training_seed=310,validation_seed=311,training_pairs=10000,validation_pairs=2000,
        fine_training_targets=0,updates_per_model=BUDGET,models=3,
        inference="Frozen UNet followed by learned correction; no solver call",
        frozen_models=validation,runner_sha256=sha(Path(__file__)),
        dependencies_sha256={f:sha(ROOT/"src"/f) for f in ("burgers_correction.py","fast_models.py","emusup.py")},
        device=str(jax.devices()),reference_residual_max=float(np.load(datafile)["reference_residual_max"]))
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train()
    evaluate()


if __name__=="__main__":
    main()
