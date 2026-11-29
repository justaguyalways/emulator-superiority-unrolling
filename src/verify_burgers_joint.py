"""Verify matched budgets, frozen and changed weights, predictions, and inference graphs."""
import json
import re
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from burgers_joint import OUT,ROOT,ARMS,start_pair,predict_pair,sha
from burgers_frozen_certificate import rmse
from verify_emulator_correction import primitive_names


def main():
    result=pd.read_csv(OUT/"results.csv")
    assert len(result)==15 and result.finite.all()
    data=np.load(OUT/"evaluation.npz")
    one=data["truth"]
    graph_primitives=set()
    changes=[]
    for arm in ARMS:
        for seed in (0,1,2):
            folder=OUT/f"{arm}_seed{seed}"
            meta=json.loads((folder/"training.json").read_text())
            assert meta["cumulative_equation_updates"]==16000
            assert meta["updates"]==(16000 if arm=="emulator_only" else 8000)
            initial=start_pair(seed,arm)
            pair=eqx.tree_deserialise_leaves(folder/"model.eqx",initial)
            base_change=max(float(jnp.max(abs(a-b))) for a,b in zip(
                jax.tree_util.tree_leaves(pair[0]),jax.tree_util.tree_leaves(initial[0])) if eqx.is_array(a))
            assert (base_change==0) if arm=="correction_only" else (base_change>0)
            pred=np.load(folder/"predictions.npz")
            probe=np.asarray(predict_pair(pair,jnp.asarray(data["initial"][:4])))
            assert np.allclose(probe,pred["one_step"][:4],rtol=1e-5,atol=2e-6)
            e=rmse(pred["one_step"],one)
            waves=pd.read_csv(OUT/"per_wave.csv")
            g=waves[(waves.method==arm)&(waves.seed==seed)]
            assert len(g)==200 and np.allclose(e,g.error)
            score=result[(result.method==arm)&(result.seed==seed)].iloc[0]
            assert np.isclose(e.sum()/g.teacher_error.sum(),score.one_step_ratio)
            graph,_,_=eqx.filter_make_jaxpr(predict_pair)(pair,jnp.zeros((1,60)))
            graph_primitives.update(primitive_names(graph))
            changes.append(dict(arm=arm,seed=seed,selected_base_parameter_max_change=base_change))
    assert not graph_primitives & {"lu","triangular_solve","custom_linear_solve","pure_callback"}
    # Independently audit each saved reference trajectory against the equation at every step.
    x=data["initial"][:100].astype(float)
    maxima=[]
    for step in range(20):
        y=data["truth_rollout"][:,step]
        left,right=np.roll(y,1,axis=-1),np.roll(y,-1,axis=-1)
        residual=y-x+(.1+4*np.maximum(y+left,0))*(y-left)+(.1+4*np.maximum(-y-right,0))*(y-right)
        maxima.append(float(np.max(abs(residual))))
        x=y
    assert max(maxima)<2e-10,max(maxima)
    for link in re.findall(r'\]\(([^)]+)\)',(OUT/"RESULTS.md").read_text()):
        assert (OUT/link).is_file(),link
    audit=dict(runs_completed=9,cumulative_equation_updates_each=16000,
        inference_contains_solver=False,primitive_names=sorted(graph_primitives),
        parameter_changes=changes,reference_trajectory_max_residual=max(maxima),
        all_forecasts_finite=True,gradient_preflight=json.loads((OUT/"preflight.json").read_text()))
    (OUT/"verification.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
