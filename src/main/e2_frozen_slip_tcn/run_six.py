"""CPU/GPU complete-six deterministic nested LOSO; one immutable outer run."""
import argparse, copy, csv, json, math, os, random, shutil, subprocess, sys, time, traceback
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common_six_deterministic'))
from common_six import ROOT,MANIFEST,CACHE,CKPT_HASH,NAMES,INCLUDED,EXCLUDED,sha,dump,module,manifest,seed,data_for,metrics,gap_test
DEVICE=torch.device('cpu')

def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu(v) for v in x)
    return copy.deepcopy(x)

def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if DEVICE.type=='cuda' else [])

def concatenate(data,people,key):return np.concatenate([data[p][key] for p in people])

def pred_neural(model,x):
    model.eval();probs=[]
    amp=torch.autocast('cuda',dtype=torch.bfloat16) if DEVICE.type=='cuda' else nullcontext()
    with torch.inference_mode(),amp:
        for i in range(0,len(x),32):probs.append(model(x[i:i+32]).float().softmax(1).transpose(1,2).cpu().numpy())
    return np.concatenate(probs)

def fit_neural(exp,train,val,sets,rows,cfg,out,history,stage,epochs,select=True):
    seed(cfg['seed'])
    if exp=='E0':
        base=module(ROOT/'src/main/e0_tcn_cnn/train_e0.py','e0_arch');model=base.RawImuTCN().to(DEVICE)
        unique=[]
        for p in train:
            with np.load(rows[p]['aligned_npz']) as z:unique.append(z['imu'])
        a=np.concatenate(unique).astype('float64');mean=a.mean(0).astype('float32')[None,:,None];std=np.maximum(a.std(0),1e-6).astype('float32')[None,:,None]
    else:
        m=module(ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py','e2_arch');model=m.FrozenTokenTCN().to(DEVICE);mean=np.float32(0);std=np.float32(1)
    x=torch.as_tensor((concatenate(sets['train'],train,'x')-mean)/std,device=DEVICE);y=torch.as_tensor(concatenate(sets['train'],train,'y'),device=DEVICE)
    vx=torch.as_tensor((sets['eval'][val]['x']-mean)/std,device=DEVICE) if val else None
    yy=y[y>=0];counts=torch.bincount(yy,minlength=4);assert (counts>0).all();w=yy.numel()/(4*counts.float())
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    # Keep the same cosine horizon for inner fits and final refit.
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])
    best=None;score=-1.;stale=0;global_step=0
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(x),device=DEVICE);losses=[]
        for idx in order.split(cfg['batch_size']):
            opt.zero_grad(set_to_none=True)
            amp=torch.autocast('cuda',dtype=torch.bfloat16) if DEVICE.type=='cuda' else nullcontext()
            with amp:
                logits=model(x[idx])
                loss=F.cross_entropy(logits.transpose(1,2).reshape(-1,4),y[idx].reshape(-1),weight=w,ignore_index=-100)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();losses.append(loss.detach());global_step+=1
        sch.step()
        vm=metrics(sets['eval'][val]['y'],pred_neural(model,vx).argmax(-1)) if val else {}
        row=dict(stage=stage,inner_val=val or '',epoch=epoch,global_step=global_step,train_loss=float(torch.stack(losses).mean()),
            val_loss='',learning_rate=opt.param_groups[0]['lr'],**{k:vm.get(k,'') for k in ['accuracy','precision','recall','f1','macro_f1','weighted_f1']})
        history.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
        if not select or vm['macro_f1']>score+1e-6:
            score=vm.get('macro_f1',0.);stale=0
            best=dict(model_state_dict=cpu(model.state_dict()),optimizer_state_dict=cpu(opt.state_dict()),scheduler_state_dict=cpu(sch.state_dict()),
                epoch=epoch,global_step=global_step,metric=vm,config=cfg,seed=cfg['seed'],rng_state=cpu(rng()),
                normalization=dict(mean=mean,std=std),class_counts=cpu(counts),class_weights=cpu(w),
                train_athletes=train,val_athlete=val,model=exp,checkpoint_role='inner_best' if val else 'outer_train_refit')
        else:stale+=1
        if stage=='same_subset_overfit' and score>=.985:break
        if select and stale>=cfg['patience']:break
    assert best is not None
    model.load_state_dict(best['model_state_dict']);return model,best

def fit_linear(x,y,c,max_iter=500):
    # Exact balanced multinomial LogisticRegression objective (weighted sum + L2/(2C)), scaled by n.
    x=torch.as_tensor(x,dtype=torch.float64,device=DEVICE);y=torch.as_tensor(y,dtype=torch.long,device=DEVICE)
    mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-12);xx=(x-mean)/std
    model=nn.Linear(x.shape[1],4,dtype=torch.float64,device=DEVICE);nn.init.zeros_(model.weight);nn.init.zeros_(model.bias)
    counts=torch.bincount(y,minlength=4);assert (counts>0).all();weights=y.numel()/(4*counts.double());sample_weight=weights[y];den=sample_weight.sum()
    opt=torch.optim.LBFGS(model.parameters(),lr=1,max_iter=max_iter,tolerance_grad=1e-7,tolerance_change=1e-12,history_size=50,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=(F.cross_entropy(model(xx),y,reduction='none')*sample_weight).sum()/den+model.weight.square().sum()/(2*c*den)
        loss.backward();return loss
    opt.step(closure);loss=closure();gradient=max(float(p.grad.abs().max()) for p in model.parameters());iters=max(v.get('n_iter',0) for v in opt.state.values())
    assert torch.isfinite(loss) and np.isfinite(gradient)
    state=dict(model_state_dict=cpu(model.state_dict()),optimizer_state_dict=cpu(opt.state_dict()),scaler_mean=cpu(mean),scaler_scale=cpu(std),
        C=c,iterations=iters,objective=float(loss),gradient_inf=gradient,converged=gradient<1e-5,classes=[0,1,2,3],rng_state=cpu(rng()),solver=f'torch_{DEVICE.type}_float64_LBFGS')
    return model,mean,std,state

def pred_linear(model,mean,std,x):
    with torch.inference_mode():return model((torch.as_tensor(x,dtype=torch.float64,device=DEVICE)-mean)/std).softmax(-1).cpu().numpy()

def flat_patch(d):
    x=d['x'].transpose(0,2,1).reshape(-1,768);y=d['patch_y'].reshape(-1);return x[y>=0],y[y>=0]

def linear_outer(train,test,sets,cfg,out,history):
    inner=[]
    for c in cfg['c_grid']:
        vals=[];epochs=[]
        for val in train:
            tr=[p for p in train if p!=val];pairs=[flat_patch(sets['train'][p]) for p in tr]
            model,mean,std,state=fit_linear(np.concatenate([v[0] for v in pairs]),np.concatenate([v[1] for v in pairs]),c,cfg['linear_max_iter'])
            d=sets['eval'][val];pp=pred_linear(model,mean,std,d['x'].transpose(0,2,1)).repeat(8,axis=1);vm=metrics(d['y'],pp.argmax(-1));vals.append(vm['macro_f1'])
            state.update(config=cfg,train_athletes=tr,val_athlete=val,metric=vm,checkpoint_role='inner_candidate',epoch=state['iterations'],seed=cfg['seed'])
            torch.save(state,out/'checkpoints'/f'inner_{val}_C{c}.pt')
            row=dict(stage='inner_validation',inner_val=val,C=c,epoch=state['iterations'],global_step=state['iterations'],train_loss=state['objective'],val_loss='',learning_rate='',
                **{k:vm[k] for k in ['accuracy','precision','recall','f1','macro_f1','weighted_f1']},gradient_inf=state['gradient_inf'],converged=state['converged'])
            history.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
        inner.append(dict(C=c,mean_val_macro_f1=float(np.mean(vals)),per_val=vals))
    chosen=max(inner,key=lambda r:(r['mean_val_macro_f1'],-r['C']));c=chosen['C']
    candidate=max([r for r in history if r['C']==c],key=lambda r:r['macro_f1'])
    shutil.copy2(out/'checkpoints'/f"inner_{candidate['inner_val']}_C{c}.pt",out/'checkpoints/best_val.pt')
    pairs=[flat_patch(sets['train'][p]) for p in train]
    model,mean,std,state=fit_linear(np.concatenate([v[0] for v in pairs]),np.concatenate([v[1] for v in pairs]),c,cfg['linear_max_iter'])
    state.update(config=cfg,train_athletes=train,val_athlete=None,checkpoint_role='outer_train_refit',epoch=state['iterations'],seed=cfg['seed'],metric=chosen)
    torch.save(state,out/'checkpoints/last.pt')
    d=sets['eval'][test];patch_prob=pred_linear(model,mean,std,d['x'].transpose(0,2,1));prob=patch_prob.repeat(8,axis=1)
    reload=torch.load(out/'checkpoints/last.pt',weights_only=False);model.load_state_dict(reload['model_state_dict'])
    assert np.allclose(patch_prob,pred_linear(model,mean,std,d['x'].transpose(0,2,1)),atol=1e-9)
    history.append(dict(stage='outer_refit',inner_val='',C=c,epoch=state['iterations'],global_step=state['iterations'],train_loss=state['objective'],val_loss='',learning_rate='',gradient_inf=state['gradient_inf'],converged=state['converged']))
    return prob,state,inner,metrics(d['patch_y'],patch_prob.argmax(-1))

def save_rows(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def setup(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    for d in ['checkpoints','figures/data','predictions','artifacts/code_snapshot','artifacts/inner_predictions']:(out/d).mkdir(parents=True)
    cache_manifest=json.loads((CACHE/'manifest.json').read_text())
    cfg=dict(experiment=args.experiment,seed=args.seed,dataset='kayak_phase_v2_six_deterministic_20260913',manifest=str(MANIFEST),manifest_sha256=sha(MANIFEST),
        protocol='6 outer LOSO x 5 inner LOSO; final refit five; complete available cohort',test_athlete=args.test,
        included_athletes=INCLUDED,excluded_athletes=EXCLUDED,window_samples=400,train_stride=200,eval_stride=400,min_valid_fraction=.95,
        sample_rate_hz=100,augmentation=False,loss='train-class-balanced CE',batch_size=16,learning_rate=.001,weight_decay=.0001,
        epochs=80 if args.experiment=='E0' else 60,patience=12 if args.experiment=='E0' else 10,clip=5,
        execution_device=str(DEVICE),amp='bfloat16 neural training/eval on CUDA; float32 neural on CPU; linear float64',c_grid=[.001,.01,.1,1.,10.],linear_max_iter=500,
        patch_size=8,checkpoint_sha256=CKPT_HASH,feature_cache=str(CACHE),feature_cache_manifest_sha256=sha(CACHE/'manifest.json'),
        inference_attention_dropout=cache_manifest['inference_attention_dropout'],feature_repeatability=cache_manifest['repeatability'],run_id=out.name,
        sync_accuracy='provisional prior-constrained; not physical truth',final_checkpoint='checkpoints/last.pt',
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),threads=1,selection_metric='inner subject mean 100Hz macro_f1')
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False));(out/'command.txt').write_text(sys.executable+' '+' '.join(sys.argv)+'\n')
    git=subprocess.run(['git','-C',str(ROOT.parent),'status','--short','--branch'],capture_output=True,text=True).stdout
    (out/'git_commit.txt').write_text('NO_COMMIT\n'+git)
    env=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True).stdout
    gpu_name=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'not used'
    (out/'environment.txt').write_text(f'Python {sys.version}\nTorch {torch.__version__}\nCUDA {torch.version.cuda}\nExecution device {DEVICE}\nGPU {gpu_name}\nCUDA_VISIBLE_DEVICES {cfg["gpu"]}\n'+env)
    for p in [Path(__file__),ROOT/'src/main/common_six_deterministic/common_six.py',ROOT/'src/main/e1_frozen_slip_linear/train_e1.py',ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py']:
        shutil.copy2(p,out/'artifacts/code_snapshot'/p.name)
    dump(out/'artifacts/code_hashes.json',{str(p):sha(p) for p in (out/'artifacts/code_snapshot').iterdir()})
    return out,cfg

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',choices=['E1','E2'],required=True);ap.add_argument('--test',choices=INCLUDED,required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');ap.add_argument('--output',required=True);args=ap.parse_args()
    global DEVICE;DEVICE=torch.device(args.device)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True);seed(args.seed)
    if DEVICE.type=='cuda':torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    started=time.time();out,cfg=setup(args);history=[]
    try:
        m=manifest();rows={r['athlete_id']:r for r in m['sessions']};test=args.test;assert test in rows;train=[p for p in rows if p!=test]
        sets={role:{p:data_for(r,role,args.experiment!='E0') for p,r in rows.items()} for role in ['train','eval']}
        dump(out/'artifacts/data_checks.json',dict(**gap_test(),train=train,test=test,windows={p:{r:len(sets[r][p]['y']) for r in sets} for p in rows}))
        if args.experiment=='E1':prob,state,inner,native=linear_outer(train,test,sets,cfg,out,history)
        else:
            inner=[]
            for val in train:
                tr=[p for p in train if p!=val]
                model,s=fit_neural(args.experiment,tr,val,sets,rows,cfg,out,history,'inner_validation',cfg['epochs'])
                path=out/'checkpoints'/f'inner_{val}_best.pt';torch.save(s,path)
                vd=sets['eval'][val];vnorm=s['normalization'];vxx=torch.as_tensor((vd['x']-vnorm['mean'])/vnorm['std'],device=DEVICE)
                vprob=pred_neural(model,vxx)
                np.savez_compressed(out/'artifacts/inner_predictions'/f'{val}.npz',labels=vd['y'],predictions=vprob.argmax(-1),
                    probabilities=vprob.astype('float32'),timestamp_ms=vd['t'],start=vd['start'],checkpoint=np.asarray(str(path)))
                inner.append(dict(val=val,train=tr,best_epoch=s['epoch'],macro_f1=s['metric']['macro_f1'],checkpoint=str(path)))
                del model
                if DEVICE.type=='cuda':torch.cuda.empty_cache()
            best=max(inner,key=lambda r:r['macro_f1']);shutil.copy2(best['checkpoint'],out/'checkpoints/best_val.pt')
            epochs=max(1,int(math.floor(np.median([r['best_epoch'] for r in inner])+.5)))
            model,state=fit_neural(args.experiment,train,None,sets,rows,cfg,out,history,'outer_refit',epochs,select=False)
            torch.save(state,out/'checkpoints/last.pt')
            norm=state['normalization'];xx=torch.as_tensor((sets['eval'][test]['x']-norm['mean'])/norm['std'],device=DEVICE)
            prob=pred_neural(model,xx);model.load_state_dict(torch.load(out/'checkpoints/last.pt',weights_only=False)['model_state_dict'])
            assert np.array_equal(prob,pred_neural(model,xx)), 'checkpoint roundtrip differs'
            native=None
        d=sets['eval'][test];yy=d['y'];valid=yy>=0;pp=prob.argmax(-1);result=metrics(yy,pp)
        assert prob.shape==(*yy.shape,4) and np.isfinite(prob).all() and np.allclose(prob.sum(-1),1,atol=1e-5)
        assert len(np.unique(d['t']))==d['t'].size, 'eval timestamps duplicated'
        frozen=0 if args.experiment=='E0' else 116044800
        trainable=sum(v.numel() for v in state['model_state_dict'].values())
        result.update(status='completed',experiment=args.experiment,dataset=m['dataset_version'],protocol=cfg['protocol'],seed=args.seed,run_id=out.name,test_athlete=test,outer_train=train,
            inner_results=inner,native_patch=native,checkpoint=str(out/'checkpoints/last.pt'),manifest_sha256=sha(MANIFEST),
            best_val_macro_f1=max(r['mean_val_macro_f1'] for r in inner) if args.experiment=='E1' else float(np.mean([r['macro_f1'] for r in inner])),
            selected_epoch=state['epoch'],selected_C=state.get('C'),final_solver_converged=state.get('converged'),
            elapsed_seconds=time.time()-started,peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2 if DEVICE.type=='cuda' else 0.0,
            trainable_parameters=trainable,frozen_parameters=frozen,total_parameters=trainable+frozen,
            valid_evaluated_samples=int(valid.sum()),available_valid_samples=rows[test]['valid_samples'],coverage=float(valid.sum()/rows[test]['valid_samples']))
        if args.experiment=='E0':
            cc=np.bincount(concatenate(sets['train'],train,'y').ravel()[concatenate(sets['train'],train,'y').ravel()>=0],minlength=4)
            result['majority']=metrics(yy,np.full_like(yy,cc.argmax()))
        np.savez_compressed(out/'predictions/test_predictions.npz',labels=yy,predictions=pp,probabilities=prob.astype('float32'),timestamp_ms=d['t'],start=d['start'])
        pr=[]
        for wi,si in zip(*np.where(valid)):
            pr.append(dict(sample_id=f"{rows[test]['session_id']}:{int(d['start'][wi]+si)}",subject_id=test,session_id=rows[test]['session_id'],timestamp_ms=float(d['t'][wi,si]),ground_truth=int(yy[wi,si]),prediction=int(pp[wi,si]),
                **{f'p{k}':float(prob[wi,si,k]) for k in range(4)},split='test',checkpoint=result['checkpoint'],run_id=out.name))
        save_rows(out/'predictions/test_predictions.csv',pr)
        if args.experiment!='E0':
            f=d['x'].transpose(0,2,1);ids=np.array([[f"{rows[test]['session_id']}:{int(s+j*8)}" for j in range(50)] for s in d['start']])
            np.savez_compressed(out/'artifacts/test_embeddings.npz',embeddings=f.reshape(-1,768),labels=d['patch_y'].ravel(),sample_ids=ids.ravel())
        save_rows(out/'metrics.csv',history);save_rows(out/'figures/data/training_curve.csv',history)
        save_rows(out/'figures/data/confusion_matrix.csv',[dict(true_phase=i,**{f'pred_{j}':int(v) for j,v in enumerate(row)}) for i,row in enumerate(result['confusion_matrix'])])
        save_rows(out/'artifacts/per_class_metrics.csv',[dict(phase=k,**v) for k,v in result['per_class'].items()])
        dump(out/'metrics.json',result)
        (out/'summary.md').write_text(f"# {out.name}\n\n- Status: completed; complete-six deterministic primary analysis.\n- Model: {args.experiment}; deterministic SLIP cache; seed {args.seed}.\n- Test: {test}; outer train: {train}; five inner subjects, then five-person refit.\n- Cohort: all six available v2 sessions; suspected wrist-side heterogeneity is retained and reported, not silently filtered.\n- Controls: original v2 synchronization, labels, windows, no augmentation and the historical E1/E2 head budgets.\n- Inference attention dropout: 0; cache repeatability exact: {cfg['feature_repeatability']['exact_equal']}.\n- Macro-F1: {result['macro_f1']:.6f}; Balanced accuracy: {result['balanced_accuracy']:.6f}.\n- Inner mean selected score: {result['best_val_macro_f1']:.6f}; refit epoch: {state['epoch']}; C: {state.get('C')}.\n- Checkpoint: {result['checkpoint']}; best_val.pt is an inner checkpoint, not final test model.\n- Final linear convergence: {state.get('converged')}; inspect candidate warnings in metrics.csv.\n- Engineering alignment is not physical truth; complete-six and user-designated four-person analyses remain separate.\n")
        print(json.dumps({k:result[k] for k in ['status','experiment','test_athlete','macro_f1','elapsed_seconds']},ensure_ascii=False),flush=True)
    except BaseException as e:
        dump(out/'failure.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc(),completed_history_rows=len(history)))
        save_rows(out/'metrics.csv',history or [dict(stage='failed')]);(out/'summary.md').write_text('# Failed\n\n'+traceback.format_exc());raise

if __name__=='__main__':main()
