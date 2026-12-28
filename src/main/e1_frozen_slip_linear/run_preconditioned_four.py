"""E1 numerical-convergence repair. Same data/splits/C objective, never choose by test score."""
import json,shutil,sys
from pathlib import Path
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e2_frozen_slip_tcn'))
import run_four as base
import linear_preconditioned_four as linear

original_setup=base.setup
def setup(args):
    assert args.experiment=='E1'
    linear.DEVICE=base.DEVICE
    out,cfg=original_setup(args)
    cfg.update(linear_solver=f'{base.DEVICE.type} float64 LBFGS with invertible covariance preconditioning',linear_max_iter=500,
        convergence_policy='original-coordinate gradient infinity norm <1e-5; retry same objective at 2000 if needed',
        model_architecture='frozen sensor encoder + channel-mean 768D tokens + balanced multinomial linear; no dimensionality reduction',
        solver_change_reason='original 500-step solver hit iteration limits; not based on test F1')
    for path in [Path(__file__),Path(__file__).parent/'linear_preconditioned_four.py']:
        shutil.copy2(path,out/'artifacts/code_snapshot'/path.name)
    base.dump(out/'artifacts/code_hashes.json',{str(p):base.sha(p) for p in (out/'artifacts/code_snapshot').iterdir()})
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    return out,cfg

def checked_fit(x,y,c,max_iter=500):
    model,mean,std,state=linear.fit_linear(x,y,c,max_iter)
    if not state['converged']:
        print(json.dumps(dict(solver_retry=True,C=c,original_gradient=state['gradient_inf'],new_budget=2000)),flush=True)
        model,mean,std,state=linear.fit_linear(x,y,c,2000);state['retry_from_500']=True
    assert state['converged'], f"C={c} did not converge: {state['gradient_inf']}"
    return model,mean,std,state

base.setup=setup;base.fit_linear=checked_fit
if __name__=='__main__':base.main()
