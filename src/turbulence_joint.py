"""Equation-residual adaptation of existing 2D FNOs, with matched-update controls."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
os.environ.setdefault("MPLCONFIGDIR","/tmp/emusup-mpl")
import equinox as eqx
import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from turbulence_core import (ROOT,OUT as OLD,FlowConfig,ResidualFNO,build_solver,
    project,velocity,rollout,initial_fields,warmup,resize,resolved_reference,atomic_json)
from turbulence_data import radial_spectra

OUT=ROOT/"results/turbulence_joint"
PHASE_UPDATES=2000
BATCH=4
TEST_SEED=20261203


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def forcing(n):
    return jnp.broadcast_to(-4*jnp.cos(4*2*jnp.pi*jnp.arange(n)/n)[None,None,:],(1,n,n))


@eqx.filter_jit
def rhs(x):
    n=x.shape[-1]
    k=jnp.fft.fftfreq(n)*n
    ky=jnp.fft.rfftfreq(n)*n
    h=jnp.fft.rfft2(x)
    vel=velocity(x)
    dx=jnp.fft.irfft2(1j*k[:,None]*h,s=(n,n))
    dy=jnp.fft.irfft2(1j*ky[None,:]*h,s=(n,n))
    lin=jnp.fft.irfft2((-.01*(k[:,None]**2+ky[None,:]**2)-.1)*h,s=(n,n))
    return project(lin-vel[...,0:1,:,:]*dx-vel[...,1:2,:,:]*dy+forcing(n))


def equation_residual(x,y,fx=None):
    # Hermite-Simpson collocation eliminates the midpoint using endpoint derivatives.
    fx=rhs(x) if fx is None else fx
    fy=rhs(y)
    midpoint=project((x+y)/2+.2/8*(fx-fy))
    return y-x-.2/6*(fx+4*rhs(midpoint)+fy)


class FlowCorrection(eqx.Module):
    weights: tuple
    biases: tuple
    scale: float=eqx.field(static=True)

    def __init__(self,scale,seed):
        self.scale=float(scale)
        sizes=(4,8,8,1)
        keys=jax.random.split(jax.random.key(seed),3)
        self.weights=tuple(jax.random.normal(k,(9*a,b))*jnp.sqrt(2/(9*a))
                           for k,a,b in zip(keys,sizes[:-1],sizes[1:]))
        self.weights=(*self.weights[:-1],jnp.zeros_like(self.weights[-1]))
        self.biases=tuple(jnp.zeros(b) for b in sizes[1:])

    def __call__(self,x,s):
        f=jnp.broadcast_to(forcing(x.shape[-1]),x.shape)
        z=jnp.moveaxis(jnp.concatenate((x,s,s-x,f),axis=-3)/self.scale,-3,-1)
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            patches=jnp.concatenate([jnp.roll(z,(a,c),axis=(-3,-2))
                                     for a in (-1,0,1) for c in (-1,0,1)],axis=-1)
            z=patches@w+b
            if i<2:
                z=jnp.tanh(z)
        return project(s+.2*self.scale*jnp.moveaxis(z,-1,-3))


def load_base(seed):
    folder=OLD/"runs"/f"data1101_N1_seed{seed}"
    meta=json.loads((folder/"training_summary.json").read_text())
    c=meta["config"]
    model=ResidualFNO(FlowConfig(**c["flow"]),c["scale"],seed)
    assert sha(folder/"model.eqx")==meta["model_sha256"]
    return eqx.tree_deserialise_leaves(folder/"model.eqx",model),c["scale"],folder/"model.eqx"


@eqx.filter_jit
def prediction(pair,x):
    base,correction=pair
    s=jax.vmap(base)(x)
    return s if correction is None else correction(x,s)


def loss(pair,x,fx,estimates,scale,arm):
    if arm in ("pre","correction_only"):
        y=pair[1](x,estimates)
    else:
        y=prediction(pair,x)
    return jnp.mean((equation_residual(x,y,fx)/scale)**2)


@eqx.filter_jit
def validation(pair,x,fx,estimates,scale,arm):
    return loss(pair,x,fx,estimates,scale,arm)


@eqx.filter_jit
def train_chunk(params,state,static,opt,x,fx,estimates,indices,scale,arm):
    def body(carry,idx):
        params,state=carry
        def objective(p):
            return loss(eqx.combine(p,static),x[idx],fx[idx],estimates[idx],scale,arm)
        val,grad=jax.value_and_grad(objective)(params)
        updates,state=opt.update(grad,state,params)
        updates=(jax.tree_util.tree_map(lambda a:a/3,updates[0]),updates[1])
        return (eqx.apply_updates(params,updates),state),val
    return jax.lax.scan(body,(params,state),indices)


def data_arrays():
    raw=np.load(OLD/"data/train_1101.npz")["trajectory"][:,:-1].reshape(-1,1,32,32)
    val=np.load(OLD/"data/validation.npz")["trajectory"][:,:-1].reshape(-1,1,32,32)
    return raw,val


def batch_apply(fn,x,batch=8):
    return np.concatenate([np.asarray(fn(jnp.asarray(x[i:i+batch]))) for i in range(0,len(x),batch)])


def preflight():
    OUT.mkdir(exist_ok=True,parents=True)
    cfg=FlowConfig()
    x=np.load(OLD/"data/pilot_validation.npz")["trajectory"][:4,0]
    xj=jnp.asarray(x)
    base=build_solver(cfg).stepper
    derivative=ex.spectral.build_derivative_operator(2,cfg.domain,32)
    linear=base._build_linear_operator(derivative)
    def native(z):
        h=jnp.fft.rfft2(z)
        value=linear*h+base._integrator._nonlinear_fun(h)
        return project(jnp.fft.irfft2(value,s=(32,32)))
    discrepancy=float(jnp.max(abs(rhs(xj)-jax.vmap(native)(xj))))
    assert discrepancy<3e-5,discrepancy
    native_step=np.asarray(rollout(build_solver(cfg),xj,1))[:,0]
    refined_step=np.asarray(rollout(build_solver(cfg,substeps=40,order=4),xj,1))[:,0]
    r0=np.asarray(equation_residual(xj,jnp.asarray(native_step)))
    r1=np.asarray(equation_residual(xj,jnp.asarray(refined_step)))
    # Analytic shear flow has zero convection and an exact forced linear solution.
    shear=jnp.cos(4*2*jnp.pi*jnp.arange(32)/32)[None,None,:]
    shear=jnp.broadcast_to(shear,(1,32,32))
    lam=-.26
    exact=jnp.exp(lam*.2)*shear+forcing(32)*jnp.expm1(lam*.2)/lam
    analytic_residual=float(jnp.sqrt(jnp.mean(equation_residual(shear,exact)**2)))
    assert analytic_residual<3e-6,analytic_residual
    fno,scale,_=load_base(0)
    correction=FlowCorrection(scale,9001)
    assert float(jnp.max(abs(correction(xj,xj)-project(xj))))<1e-6
    pair=(fno,correction)
    params,static=eqx.partition(pair,eqx.is_inexact_array)
    fx=rhs(xj)
    s=jax.vmap(fno)(xj)
    def objective(p):
        return loss(eqx.combine(p,static),xj,fx,s,scale,"joint")
    grad=jax.grad(objective)(params)
    norm=float(jnp.sqrt(sum(jnp.sum(a*a) for a in jax.tree_util.tree_leaves(grad))))
    assert np.isfinite(norm) and norm>0
    # Check the derivative in a normalized gradient direction.
    direction=jax.tree_util.tree_map(lambda a:a/norm,grad)
    eps=1e-4
    plus=jax.tree_util.tree_map(lambda a,b:a+eps*b,params,direction)
    minus=jax.tree_util.tree_map(lambda a,b:a-eps*b,params,direction)
    fd=float((objective(plus)-objective(minus))/(2*eps))
    assert abs(fd-norm)/norm<.03,(fd,norm)
    atomic_json(OUT/"preflight.json",dict(rhs_native_max_difference=discrepancy,
        teacher_collocation_residual_RMS=float(np.sqrt(np.mean(r0*r0))),
        refined_time_collocation_residual_RMS=float(np.sqrt(np.mean(r1*r1))),
        teacher_refined_step_RMSE=float(np.sqrt(np.mean((native_step-refined_step)**2))),
        analytic_shear_residual_RMS=analytic_residual,gradient_norm=norm,directional_finite_difference=fd,
        note="Pilot coarse flows only. No fine references used. Collocation has its own time discretization error."))
    print((OUT/"preflight.json").read_text(),flush=True)


def train(seed,arm):
    OUT.mkdir(exist_ok=True,parents=True)
    folder=OUT/f"{arm}_seed{seed}"
    folder.mkdir(exist_ok=True)
    if (folder/"training.json").exists():
        assert json.loads((folder/"training.json").read_text())["source_sha256"]==sha(__file__)
        return
    base,scale,basepath=load_base(seed)
    correction=None if arm=="emulator_only" else FlowCorrection(scale,seed)
    if arm in ("joint","correction_only"):
        before=OUT/f"pre_seed{seed}"
        assert (before/"training.json").exists()
        correction=eqx.tree_deserialise_leaves(before/"model.eqx",(base,correction))[1]
    pair=(base,correction)
    original=pair
    params,static=eqx.partition(pair,eqx.is_inexact_array)
    x,vx=data_arrays()
    cache=OUT/f"features_seed{seed}.npz"
    if not cache.exists():
        fx=batch_apply(rhs,x)
        vfx=batch_apply(rhs,vx)
        apply=eqx.filter_jit(lambda z:jax.vmap(base)(z))
        sx=batch_apply(apply,x)
        vsx=batch_apply(apply,vx)
        np.savez_compressed(cache,fx=fx,vfx=vfx,sx=sx,vsx=vsx)
    features=np.load(cache)
    xj,vxj=jnp.asarray(x),jnp.asarray(vx)
    fx,vfx,sx,vsx=(jnp.asarray(features[k]) for k in ("fx","vfx","sx","vsx"))
    budget=2*PHASE_UPDATES if arm=="emulator_only" else PHASE_UPDATES
    opt=optax.chain(optax.clip_by_global_norm(1),optax.adam(
        optax.warmup_cosine_decay_schedule(0.,.0003,100,budget,end_value=.000003)))
    state=opt.init(params)
    idx=jax.random.randint(jax.random.key(20261203),(budget,BATCH),0,len(x))
    best=float("inf")
    best_step=0
    step0=0
    elapsed=0
    history=[]
    progress=folder/"checkpoint.json"
    if progress.exists():
        saved=json.loads(progress.read_text())
        assert saved["source_sha256"]==sha(__file__)
        params,state=eqx.tree_deserialise_leaves(folder/"checkpoint.eqx",(params,state))
        step0,best,best_step,elapsed=saved["step"],saved["best"],saved["best_step"],saved["seconds"]
        history=pd.read_csv(folder/"history.csv").to_dict("records")
    start=perf_counter()
    for step in range(step0,budget,200):
        (params,state),values=train_chunk(params,state,static,opt,xj,fx,sx,idx[step:step+200],scale,arm)
        current=eqx.combine(params,static)
        vlosses=[]
        for i in range(0,len(vx),8):
            vlosses.append(float(validation(current,vxj[i:i+8],vfx[i:i+8],vsx[i:i+8],scale,arm)))
        val=float(np.mean(vlosses))
        assert np.isfinite(val)
        if val<best:
            best,best_step=val,step+200
            eqx.tree_serialise_leaves(folder/"model.eqx",current)
        history.append(dict(step=step+200,train_loss=float(values.mean()),validation_loss=val))
        pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
        eqx.tree_serialise_leaves(folder/"checkpoint.eqx",(params,state))
        atomic_json(progress,dict(source_sha256=sha(__file__),step=step+200,best=best,
            best_step=best_step,seconds=elapsed+perf_counter()-start))
        print(f"{arm} seed={seed} {step+200}/{budget} val={val:.7g}",flush=True)
    trained=eqx.combine(params,static)
    change=max(float(jnp.max(abs(a-b))) for a,b in zip(jax.tree_util.tree_leaves(trained[0]),
        jax.tree_util.tree_leaves(original[0])) if eqx.is_array(a))
    assert (change==0) if arm in ("pre","correction_only") else (change>0)
    eqx.tree_serialise_leaves(folder/"final.eqx",trained)
    atomic_json(folder/"training.json",dict(seed=seed,arm=arm,updates=budget,
        cumulative_updates=PHASE_UPDATES if arm=="pre" else 2*PHASE_UPDATES,
        best_step=best_step,validation_equation_MSE=best,seconds=elapsed+perf_counter()-start,
        base_parameter_max_change=change,base_sha256=sha(basepath),scale=scale,
        data_sha256=sha(OLD/"data/train_1101.npz"),source_sha256=sha(__file__),
        objective="Hermite-Simpson residual of projected 32-grid Navier-Stokes",
        training_information="Rough-solver states and governing equation. No fine labels."))


def test_data():
    folder=OUT/"test"
    folder.mkdir(exist_ok=True)
    cfg=FlowConfig()
    if not (folder/"coarse.npz").exists():
        solver=build_solver(cfg)
        start=initial_fields(cfg,TEST_SEED,32)
        xs,ys=[],[]
        for i in range(0,32,8):
            x=warmup(solver,start[i:i+8],cfg.warmup_steps)
            y=rollout(solver,x,100)
            xs.append(np.asarray(x))
            ys.append(np.asarray(y))
        np.savez_compressed(folder/"coarse.npz",initial=np.concatenate(xs),teacher=np.concatenate(ys))
    initial=np.load(folder/"coarse.npz")["initial"]
    for i in range(0,32,8):
        dest=folder/f"reference_{i//8}.npz"
        if dest.exists():
            continue
        start=perf_counter()
        x=jnp.asarray(initial[i:i+8])
        horizon=100 if i==0 else 20
        fine=rollout(build_solver(cfg,n=96),resize(x,96),horizon)
        target=resolved_reference(fine,32)
        tight=rollout(build_solver(cfg,n=128,substeps=40,order=4),resize(x,128),20)
        tight=resolved_reference(tight,32)
        vf=velocity(fine)
        vl=velocity(target)
        rr=np.asarray(fine[:,:20])
        ll=np.asarray(target[:,:20])
        vv=np.asarray(vf[:,:20])
        vlow=np.asarray(vl[:,:20])
        data=dict(resolved=ll,tighter=np.asarray(tight),
            full_variance=np.mean(rr**2,axis=(2,3,4)),
            unresolved=np.maximum(0,np.mean(rr**2,axis=(2,3,4))-np.mean(ll**2,axis=(2,3,4))),
            energy=.5*np.mean(np.sum(vv**2,axis=2),axis=(2,3)),
            enstrophy=.5*np.mean(rr**2,axis=(2,3,4)),
            spectrum=radial_spectra(vv).mean(axis=(0,1)))
        if i==0:
            data["long_first8"]=np.asarray(target)
        np.savez_compressed(dest,**data)
        print("REFERENCE",i//8,"seconds",round(perf_counter()-start,1),flush=True)
    batches=[np.load(folder/f"reference_{i}.npz") for i in range(4)]
    merged={k:np.concatenate([a[k] for a in batches]) for k in
            ("resolved","tighter","full_variance","unresolved","energy","enstrophy")}
    merged["spectrum"]=np.mean([a["spectrum"] for a in batches],axis=0)
    merged["long_first8"]=batches[0]["long_first8"]
    np.savez_compressed(folder/"reference.npz",**merged)
    teacher=np.load(folder/"coarse.npz")["teacher"][:,:20]
    rms=lambda a:np.sqrt(np.mean(a*a,axis=(-3,-2,-1)))
    fraction=float(rms(merged["tighter"]-merged["resolved"]).mean()/rms(teacher-merged["resolved"]).mean())
    assert fraction<.01,fraction
    atomic_json(folder/"audit.json",dict(test_seed=TEST_SEED,flows=32,primary_steps=20,
        extended_first_flows=8,extended_steps=100,reference_grid=96,refinement_grid=128,
        refinement_fraction_of_teacher_gap=fraction,coarse_sha256=sha(folder/"coarse.npz"),
        reference_sha256=sha(folder/"reference.npz")))


@eqx.filter_jit
def forecast_pair(pair,x,steps):
    def step(state,_):
        value=prediction(pair,state)
        return value,value
    return jax.lax.scan(step,x,None,length=steps)[1].swapaxes(0,1)


def predict_rollouts(pair,initial):
    primary=[]
    for i in range(0,len(initial),4):
        primary.append(np.asarray(forecast_pair(pair,jnp.asarray(initial[i:i+4]),20)))
    extended=np.asarray(forecast_pair(pair,jnp.asarray(initial[:4]),100))
    extended2=np.asarray(forecast_pair(pair,jnp.asarray(initial[4:8]),100))
    return np.concatenate(primary),np.concatenate([extended,extended2])


def latency(fn):
    fn().block_until_ready()
    values=[]
    for _ in range(11):
        start=perf_counter()
        fn().block_until_ready()
        values.append(1000*(perf_counter()-start))
    return float(np.median(values))


def evaluate():
    test=OUT/"test"
    raw=np.load(test/"coarse.npz")
    ref=np.load(test/"reference.npz")
    initial=raw["initial"]
    teacher=raw["teacher"]
    target=ref["resolved"]
    rms=lambda a:np.sqrt(np.mean(a*a,axis=(-3,-2,-1)))
    denom=np.maximum(rms(target),1e-12)
    te=rms(teacher[:,:20]-target)/denom
    tv=np.asarray(velocity(jnp.asarray(teacher[:,:20])))
    rv=np.asarray(velocity(jnp.asarray(target)))
    velnorm=np.maximum(rms(rv),1e-12)
    tve=rms(tv-rv)/velnorm
    fullte=np.sqrt(rms(teacher[:,:20]-target)**2+ref["unresolved"])/np.sqrt(ref["full_variance"])
    idx=np.random.default_rng(20261203).integers(0,32,(4000,32))
    records,waves,curves,times=[],[],[],[]
    def record(name,seed,pred,long):
        e=rms(pred-target)/denom
        finite=bool(np.isfinite(pred).all() and np.isfinite(long).all())
        a,b=e.sum(axis=1),te.sum(axis=1)
        draws=a[idx].sum(axis=1)/b[idx].sum(axis=1)
        pv=np.asarray(velocity(jnp.asarray(pred)))
        ve=rms(pv-rv)/velnorm
        full=np.sqrt(rms(pred-target)**2+ref["unresolved"])/np.sqrt(ref["full_variance"])
        energy=.5*np.mean(np.sum(pv*pv,axis=2),axis=(2,3))
        enstrophy=.5*np.mean(pred*pred,axis=(2,3,4))
        longref=ref["long_first8"]
        longden=np.maximum(rms(longref),1e-12)
        longerr=rms(long-longref)/longden
        longte=rms(teacher[:8]-longref)/longden
        tighter=ref["tighter"]
        tightden=np.maximum(rms(tighter),1e-12)
        tight_e=rms(pred-tighter)/tightden
        tight_te=rms(teacher[:,:20]-tighter)/tightden
        ratio=float(e.sum()/te.sum()) if finite else float("inf")
        row=dict(method=name,seed=seed,finite=finite,R20=ratio,
            bootstrap95=np.quantile(draws,[.025,.975]).tolist(),
            velocity_R20=float(ve.sum()/tve.sum()),full_field_R20=float(full.sum()/fullte.sum()),
            refinement_R20=float(tight_e.sum()/tight_te.sum()),wins=int((a<b).sum()),
            long_first8_R100=float(longerr.sum()/longte.sum()),
            later_first8_R21_100=float(longerr[:,20:].sum()/longte[:,20:].sum()),
            energy_relative_bias=float(energy.mean()/ref["energy"].mean()-1),
            enstrophy_relative_bias=float(enstrophy.mean()/ref["enstrophy"].mean()-1),
            correlation=float(np.mean(np.mean(pred*target,axis=(2,3,4))/np.maximum(rms(pred)*rms(target),1e-12))))
        records.append(row)
        waves.append(pd.DataFrame(dict(method=name,seed=seed,profile=np.arange(32),
                                      model_error=a,teacher_error=b)))
        curves.append(pd.DataFrame(dict(method=name,seed=seed,step=np.arange(1,21),
                                        error=e.mean(axis=0),teacher_error=te.mean(axis=0))))
        folder=OUT/f"eval_{name}_seed{seed}"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/"predictions.npz",primary=pred,long_first8=long,
            energy=energy,enstrophy=enstrophy,spectrum=radial_spectra(pv).mean(axis=(0,1)))
        print(json.dumps(row),flush=True)

    record("teacher",-1,teacher[:,:20],teacher[:8])
    record("zero",-1,np.zeros_like(target),np.zeros_like(teacher[:8]))
    record("damped_teacher95",-1,.95*teacher[:,:20],.95*teacher[:8])
    cfg=FlowConfig()
    spatial=build_solver(cfg,n=48,substeps=20,order=4)
    ps=[]
    for i in range(0,32,4):
        ps.append(np.asarray(resolved_reference(rollout(spatial,resize(jnp.asarray(initial[i:i+4]),48),20),32)))
    ls=np.concatenate([np.asarray(resolved_reference(rollout(spatial,resize(jnp.asarray(initial[i:i+4]),48),100),32))
                       for i in (0,4)])
    record("space48",-1,np.concatenate(ps),ls)
    for method in ("original","pre","joint","correction_only","emulator_only"):
        for seed in (0,1,2):
            base,scale,_=load_base(seed)
            correction=None if method in ("original","emulator_only") else FlowCorrection(scale,seed)
            pair=(base,correction)
            if method!="original":
                pair=eqx.tree_deserialise_leaves(OUT/f"{method}_seed{seed}/model.eqx",pair)
            pred,long=predict_rollouts(pair,initial)
            record(method,seed,pred,long)
            for batch in (1,8):
                probe=jnp.asarray(initial[:batch])
                times.append(dict(method=method,seed=seed,batch=batch,
                    step_ms=latency(lambda:prediction(pair,probe)),
                    forecast20_ms=latency(lambda:forecast_pair(pair,probe,20))))
    teacher_solver=build_solver(cfg)
    for name,solver,grid in (("teacher",teacher_solver,32),("space48",spatial,48)):
        apply=eqx.filter_jit(lambda z:jax.vmap(solver)(z))
        for batch in (1,8):
            probe=resize(jnp.asarray(initial[:batch]),grid)
            times.append(dict(method=name,seed=-1,batch=batch,
                step_ms=latency(lambda:apply(probe)),
                forecast20_ms=latency(lambda:rollout(solver,probe,20))))
    pd.DataFrame(records).to_csv(OUT/"results.csv",index=False)
    pd.DataFrame(times).to_csv(OUT/"timing.csv",index=False)
    pd.concat(waves,ignore_index=True).to_csv(OUT/"per_flow.csv",index=False)
    pd.concat(curves,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    atomic_json(OUT/"audit.json",dict(test_seed=TEST_SEED,primary_flows=32,primary_steps=20,
        long_first_flows=8,long_steps=100,training_dataset=1101,initializations=[0,1,2],
        phase_updates=PHASE_UPDATES,cumulative_updates=2*PHASE_UPDATES,
        correction_parameters=sum(x.size for x in jax.tree_util.tree_leaves(FlowCorrection(1,0))),
        source_sha256=sha(__file__),old_core_sha256=sha(ROOT/"src/turbulence_core.py"),
        device=str(jax.devices()),source_reference="Existing Exponax implementation verified in preflight"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("preflight","train","test-data","evaluate"))
    parser.add_argument("--arm",choices=("pre","joint","correction_only","emulator_only"),default="pre")
    parser.add_argument("--seed",type=int,choices=(0,1,2),default=0)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.action=="preflight":
        preflight()
    elif args.action=="train":
        train(args.seed,args.arm)
    elif args.action=="test-data":
        test_data()
    else:
        evaluate()


if __name__=="__main__":
    main()
