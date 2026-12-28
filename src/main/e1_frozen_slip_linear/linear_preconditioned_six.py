"""Invertible curvature preconditioning; preserves the original standardized-feature L2 objective."""
import copy
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
DEVICE=torch.device(os.environ.get('KAYAK_EXEC_DEVICE','cuda'))

def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu(v) for v in x]
    return copy.deepcopy(x)

def fit_linear(x,y,c,max_iter=500):
    x=torch.as_tensor(x,dtype=torch.float64,device=DEVICE);y=torch.as_tensor(y,dtype=torch.long,device=DEVICE)
    mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-12);z=(x-mean)/std
    counts=torch.bincount(y,minlength=4);assert (counts>0).all();weights=y.numel()/(4*counts.double());sw=weights[y];den=sw.sum()
    covariance=(z.T*sw)@z/den
    eigen,v=torch.linalg.eigh(covariance);scale=(eigen.clamp_min(0)+4/(c*den)).sqrt()
    q=(z@v)/scale
    model=nn.Linear(x.shape[1],4,dtype=torch.float64,device=DEVICE);nn.init.zeros_(model.weight);nn.init.zeros_(model.bias)
    opt=torch.optim.LBFGS(model.parameters(),lr=1,max_iter=max_iter,tolerance_grad=1e-9,tolerance_change=1e-13,history_size=50,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=(F.cross_entropy(model(q),y,reduction='none')*sw).sum()/den+(model.weight/scale).square().sum()/(2*c*den)
        loss.backward();return loss
    opt.step(closure);objective=closure()
    original=nn.Linear(x.shape[1],4,dtype=torch.float64,device=DEVICE)
    with torch.no_grad():
        original.weight.copy_((model.weight/scale)@v.T);original.bias.copy_(model.bias)
    original.zero_grad();loss=(F.cross_entropy(original(z),y,reduction='none')*sw).sum()/den+original.weight.square().sum()/(2*c*den)
    loss.backward();gradient=max(float(p.grad.abs().max()) for p in original.parameters())
    assert abs(float(loss-objective))<1e-8, 'Preconditioned objective changed'
    assert torch.isfinite(loss) and np.isfinite(gradient)
    state=dict(model_state_dict=cpu(original.state_dict()),optimizer_state_dict=cpu(opt.state_dict()),
        optimizer_model_state_dict=cpu(model.state_dict()),optimizer_parameterization='q=((x-mean)/std)@rotation/scale; L2=sum((weight_q/scale)^2)',
        preconditioner_rotation=cpu(v),preconditioner_scale=cpu(scale),scaler_mean=cpu(mean),scaler_scale=cpu(std),
        C=c,iterations=max(s.get('n_iter',0) for s in opt.state.values()),objective=float(loss),gradient_inf=gradient,converged=gradient<1e-5,
        classes=[0,1,2,3],rng_state=dict(numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if DEVICE.type=='cuda' else []),
        solver=f'torch_{DEVICE.type}_float64_LBFGS_invertible_preconditioning')
    return original,mean,std,state
