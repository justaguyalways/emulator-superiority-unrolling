"""Interleave rough-solver and joint-network timings to check benchmark variability."""
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/emusup-mpl")
from time import perf_counter
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from turbulence_joint import OUT,load_base,FlowCorrection,prediction,forecast_pair
from turbulence_core import FlowConfig,build_solver,rollout


def measured(fn):
    start=perf_counter()
    fn().block_until_ready()
    return 1000*(perf_counter()-start)


def main():
    initial=np.load(OUT/"test/coarse.npz")["initial"]
    solver=build_solver(FlowConfig())
    advance=eqx.filter_jit(lambda x:jax.vmap(solver)(x))
    rows=[]
    for seed in (0,1,2):
        base,scale,_=load_base(seed)
        pair=eqx.tree_deserialise_leaves(OUT/f"joint_seed{seed}/model.eqx",
                                       (base,FlowCorrection(scale,seed)))
        for batch in (1,8):
            probe=jnp.asarray(initial[:batch])
            funcs={
                "joint":(lambda:prediction(pair,probe),lambda:forecast_pair(pair,probe,20)),
                "teacher":(lambda:advance(probe),lambda:rollout(solver,probe,20))}
            for step,forecast in funcs.values():
                step().block_until_ready()
                forecast().block_until_ready()
            for repeat in range(21):
                order=("joint","teacher") if repeat%2==0 else ("teacher","joint")
                for name in order:
                    step,forecast=funcs[name]
                    rows.append(dict(method=name,seed=seed,batch=batch,repeat=repeat,
                                     step_ms=measured(step),forecast20_ms=measured(forecast)))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"interleaved_timing_samples.csv",index=False)
    summary=d.groupby(["method","seed","batch"])[["step_ms","forecast20_ms"]].median().reset_index()
    summary.to_csv(OUT/"interleaved_timing.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
