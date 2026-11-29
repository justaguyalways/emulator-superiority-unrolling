"""Independent checks of inference structure, frozen weights and recorded scores."""
import json
import re

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import root

from burgers_emulator_correction import OUT,ROOT,load_frozen,Corrector,corrected,sha
from burgers_frozen_certificate import rmse


def primitive_names(graph):
    graph=getattr(graph,"jaxpr",graph)
    found=set()
    for equation in graph.eqns:
        found.add(equation.primitive.name)
        for value in equation.params.values():
            values=value if isinstance(value,(tuple,list)) else (value,)
            for nested in values:
                if hasattr(nested,"jaxpr") or hasattr(nested,"eqns"):
                    found.update(primitive_names(nested))
    return found


def main():
    names=set()
    for seed in (0,1,2):
        frozen,path=load_frozen(seed)
        meta=json.loads((OUT/f"seed{seed}/training.json").read_text())
        assert sha(path)==meta["frozen_sha256"]
        assert meta["updates"]==8000
        assert meta["runner_sha256"]==sha(ROOT/"src/burgers_emulator_correction.py")
        model=eqx.tree_deserialise_leaves(OUT/f"seed{seed}/model.eqx",Corrector(seed))
        graph,_,_=eqx.filter_make_jaxpr(corrected)(frozen,model,jnp.zeros((1,60)))
        names.update(primitive_names(graph))
    forbidden={"lu","triangular_solve","custom_linear_solve","pure_callback"}
    assert not names & forbidden,names & forbidden
    data=np.load(OUT/"evaluation.npz")
    independent=[]
    for x,y in zip(data["initial"][:10].astype(float),data["truth"][:10]):
        def equation(z):
            left=np.roll(z,1)
            right=np.roll(z,-1)
            return z-x+(.1+4*np.maximum(z+left,0))*(z-left)+(.1+4*np.maximum(-z-right,0))*(z-right)
        solution=root(equation,x,tol=1e-11)
        assert np.max(abs(equation(solution.x)))<1e-9
        independent.append(float(np.max(abs(solution.x-y))))
    assert max(independent)<1e-9
    d=pd.read_csv(OUT/"results.csv")
    assert d.finite.all()
    waves=pd.read_csv(OUT/"per_wave.csv")
    for seed in (0,1,2):
        pred=np.load(OUT/f"seed{seed}/predictions.npz")
        e=rmse(pred["one_step"],data["truth"])
        g=waves[(waves.method=="emulator_correction")&(waves.seed==seed)]
        assert len(g)==200 and np.allclose(e,g.error)
        assert not (pred["certificate_accept"] & (e>=g.teacher_error.to_numpy())).any()
        score=d[(d.method=="emulator_correction")&(d.seed==seed)].iloc[0]
        assert np.isclose(e.sum()/g.teacher_error.sum(),score.one_step_ratio)
    for link in re.findall(r'\]\(([^)]+)\)',(OUT/"RESULTS.md").read_text()):
        assert (OUT/link).is_file(),link
    audit=dict(inference_primitives=sorted(names),solver_primitives_present=False,
        frozen_checkpoints_unchanged=True,independent_root_cases=10,
        maximum_reference_difference=max(independent),all_forecasts_finite=True,
        all_three_budgets_completed=True,wrong_certificate_acceptances=0)
    (OUT/"verification.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
