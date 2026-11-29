"""Verify saved 2D outcomes, frozen controls, spectral constraints and solver-free inference."""
import json
import re
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from turbulence_joint import OUT,OLD,ROOT,load_base,FlowCorrection,prediction,sha,PHASE_UPDATES
from verify_emulator_correction import primitive_names


def main():
    records=pd.read_csv(OUT/"results.csv")
    assert len(records)==19
    training=list(OUT.glob("*/training.json"))
    assert len(training)==12
    for path in training:
        info=json.loads(path.read_text())
        arm,seed=info["arm"],info["seed"]
        assert info["updates"]==(4000 if arm=="emulator_only" else 2000)
        assert info["source_sha256"]==sha(ROOT/"src/turbulence_joint.py")
        base,scale,basepath=load_base(seed)
        assert info["base_sha256"]==sha(basepath)
        pair=(base,None if arm=="emulator_only" else FlowCorrection(scale,seed))
        selected=eqx.tree_deserialise_leaves(path.parent/"model.eqx",pair)
        delta=max(float(jnp.max(abs(a-b))) for a,b in zip(jax.tree_util.tree_leaves(base),
            jax.tree_util.tree_leaves(selected[0])) if eqx.is_array(a))
        assert (delta==0) if arm in ("pre","correction_only") else (delta>0)
    test=np.load(OUT/"test/coarse.npz")
    ref=np.load(OUT/"test/reference.npz")
    target=ref["resolved"]
    teacher=test["teacher"][:,:20]
    rms=lambda a:np.sqrt(np.mean(a*a,axis=(-3,-2,-1)))
    den=np.maximum(rms(target),1e-12)
    teacher_error=rms(teacher-target)/den
    meanmax,bandmax=0.,0.
    for _,row in records.iterrows():
        folder=OUT/f"eval_{row.method}_seed{row.seed}"
        a=np.load(folder/"predictions.npz")
        fields=a["primary"]
        assert fields.shape==(32,20,1,32,32)
        if row.finite:
            score=float((rms(fields-target)/den).sum()/teacher_error.sum())
            assert np.isclose(score,row.R20,rtol=2e-6,atol=2e-7)
        meanmax=max(meanmax,float(np.max(abs(fields.mean(axis=(-2,-1))))))
        k=np.fft.fftfreq(32)*32
        mask=(abs(k[:,None])<=9)&(abs(k[None,:])<=9)
        fft=np.fft.fft2(fields,norm="forward")
        bandmax=max(bandmax,float(np.max(abs(fft[...,~mask]))))
    assert meanmax<2e-6 and bandmax<2e-6,(meanmax,bandmax)
    base,scale,_=load_base(0)
    pair=eqx.tree_deserialise_leaves(OUT/"joint_seed0/model.eqx",(base,FlowCorrection(scale,0)))
    x=jnp.asarray(test["initial"][:4])
    stored=np.load(OUT/"eval_joint_seed0/predictions.npz")["primary"][:4,0]
    assert np.allclose(np.asarray(prediction(pair,x)),stored,atol=2e-5,rtol=1e-5)
    graph,_,_=eqx.filter_make_jaxpr(prediction)(pair,x)
    names=primitive_names(graph)
    assert not names & {"scan","while","lu","triangular_solve","custom_linear_solve"}
    numerical=json.loads((OUT/"test/audit.json").read_text())
    assert numerical["refinement_fraction_of_teacher_gap"]<.01
    for link in re.findall(r'\]\(([^)]+)\)',(OUT/"RESULTS.md").read_text()):
        assert (OUT/link).is_file(),link
    result=dict(completed_training_runs=12,evaluated_outcomes=19,
        nonfinite_outcomes=int((~records.finite).sum()),
        maximum_mean_magnitude=meanmax,maximum_out_of_band_coefficient=bandmax,
        inference_has_numerical_time_stepper=False,primitives=sorted(names),
        reference_refinement_fraction=numerical["refinement_fraction_of_teacher_gap"])
    (OUT/"verification.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
