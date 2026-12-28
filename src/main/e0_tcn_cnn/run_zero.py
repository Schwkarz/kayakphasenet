"""Full zero-offset nested LOSO retraining, same v2 model/objective/seed budget, with complete val-NLL logs."""
import argparse, copy, csv, json, math, os, random, shutil, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common_zero'))
from common_zero import ROOT,MANIFEST,CACHE,CKPT_HASH,NAMES,sha,dump,module,manifest,seed,data_for,metrics,gap_test

def validation_nll(y,p):
    valid=y>=0
    return float(-np.log(np.maximum(p[valid][np.arange(valid.sum()),y[valid]].astype('float64'),1e-300)).mean())

def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu(v) for v in x)
    return copy.deepcopy(x)

def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def concatenate(data,people,key):return np.concatenate([data[p][key] for p in people])

def pred_neural(model,x):
    model.eval();probs=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(x),32):probs.append(model(x[i:i+32]).float().softmax(1).transpose(1,2).cpu().numpy())
    return np.concatenate(probs)

def fit_neural(exp,train,val,sets,rows,cfg,out,history,stage,epochs,select=True):
    seed(cfg['seed'])
    if exp=='E0':
        base=module(ROOT/'src/main/e0_tcn_cnn/train_e0.py','e0_arch');model=base.RawImuTCN().cuda()
        unique=[]
        for p in train:
            with np.load(rows[p]['aligned_npz']) as z:unique.append(z['imu'])
        a=np.concatenate(unique).astype('float64');mean=a.mean(0).astype('float32')[None,:,None];std=np.maximum(a.std(0),1e-6).astype('float32')[None,:,None]
    else:
        m=module(ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py','e2_arch');model=m.FrozenTokenTCN().cuda();mean=np.float32(0);std=np.float32(1)
    x=torch.as_tensor((concatenate(sets['train'],train,'x')-mean)/std,device='cuda');y=torch.as_tensor(concatenate(sets['train'],train,'y'),device='cuda')
    vx=torch.as_tensor((sets['eval'][val]['x']-mean)/std,device='cuda') if val else None
    yy=y[y>=0];counts=torch.bincount(yy,minlength=4);assert (counts>0).all();w=yy.numel()/(4*counts.float())
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    # Keep the same cosine horizon for inner fits and final refit.
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])
    best=None;score=-1.;stale=0;global_step=0
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(x),device='cuda');losses=[]
        for idx in order.split(cfg['batch_size']):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(x[idx])
                loss=F.cross_entropy(logits.transpose(1,2).reshape(-1,4),y[idx].reshape(-1),weight=w,ignore_index=-100)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();losses.append(loss.detach());global_step+=1
        sch.step()
        if val:
            vp=pred_neural(model,vx);vm=metrics(sets['eval'][val]['y'],vp.argmax(-1));vl=validation_nll(sets['eval'][val]['y'],vp)
        else:vm={};vl=''
        row=dict(stage=stage,inner_val=val or '',epoch=epoch,global_step=global_step,train_loss=float(torch.stack(losses).mean()),
            val_loss=vl,learning_rate=opt.param_groups[0]['lr'],**{k:vm.get(k,'') for k in ['accuracy','precision','recall','f1','macro_f1','weighted_f1']})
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
    solver=module(ROOT/'src/main/e1_frozen_slip_linear/linear_preconditioned_v2.py','zero_preconditioner')
    model,mean,std,state=solver.fit_linear(x,y,c,max_iter)
    if not state['converged']:
        print(json.dumps(dict(solver_retry=True,C=c,original_gradient=state['gradient_inf'],new_budget=2000)),flush=True)
        model,mean,std,state=solver.fit_linear(x,y,c,2000);state['retry_from_500']=True
    assert state['converged'], f"C={c} did not converge: {state['gradient_inf']}"
    state['rng_state']=cpu(rng())
    return model,mean,std,state

def pred_linear(model,mean,std,x):
    with torch.inference_mode():return model((torch.as_tensor(x,dtype=torch.float64,device='cuda')-mean)/std).softmax(-1).cpu().numpy()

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
            row=dict(stage='inner_validation',inner_val=val,C=c,epoch=state['iterations'],global_step=state['iterations'],train_loss=state['objective'],val_loss=validation_nll(d['y'],pp),learning_rate='',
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
    for d in ['checkpoints','figures/data','predictions','artifacts/code_snapshot']:(out/d).mkdir(parents=True)
    cfg=dict(experiment=args.experiment,seed=42,dataset='kayak_phase_v2_zero_20260910',manifest=str(MANIFEST),manifest_sha256=sha(MANIFEST),
        protocol='6 outer LOSO x 5 inner LOSO; final refit five',test_athlete=args.test,window_samples=400,train_stride=200,eval_stride=400,min_valid_fraction=.95,
        sample_rate_hz=100,augmentation=False,loss='train-class-balanced CE',batch_size=16,learning_rate=.001,weight_decay=.0001,
        epochs=80 if args.experiment=='E0' else 60,patience=12 if args.experiment=='E0' else 10,clip=5,
        amp='bfloat16 neural training/eval; linear float64',c_grid=[.001,.01,.1,1.,10.],linear_max_iter=500,
        patch_size=8,checkpoint_sha256=CKPT_HASH,feature_cache=str(CACHE),run_id=out.name,
        sync_accuracy='fixed zero-offset ablation; not physical truth',final_checkpoint='checkpoints/last.pt',
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),threads=1,selection_metric='inner subject mean 100Hz macro_f1')
    cfg.update(ablation='A-SYNC all-zero; full nested retraining',clock_offsets_ms={'W1':0,'W2':0,'W3':0},
        input_support='exact frozen main-v2 raw IMU grid',validation_loss='unweighted NLL at 100Hz; not weighted training loss',
        source_manifest='/mnt/kayak-lab/SLIP/kayak/data/manifests/kayak_phase_v2/frozen_manifest.json',
        linear_solver='GPU float64 LBFGS with invertible covariance preconditioning',
        convergence_policy='original-coordinate gradient infinity norm <1e-5; retry same objective at 2000 if needed',
        deterministic_algorithms=True,cudnn_deterministic=True,cudnn_benchmark=False,
        architecture={
            'E0':dict(type='RawImuTCN',input_channels=6,input_kernel=7,hidden_channels=64,groupnorm_groups=8,kernel=5,convs_per_block=2,dilations=[1,2,4,8],dropout=.1,output_classes=4),
            'E1':dict(type='FrozenSLIP+Linear',frozen_parameters=116044800,patch_size=8,channel_fusion='mean',embedding_dimension=768,classes=4),
            'E2':dict(type='FrozenSLIP+TCN',frozen_parameters=116044800,input_layernorm=768,projection_channels=256,groupnorm_groups=8,kernel=3,convs_per_block=2,dilations=[1,2,4,8],dropout=.2,output_classes=4,upsample='fixed half-pixel linear matrix 50->400')}[args.experiment])
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False));(out/'command.txt').write_text(sys.executable+' '+' '.join(sys.argv)+'\n')
    git=subprocess.run(['git','-C',str(ROOT.parent),'status','--short','--branch'],capture_output=True,text=True).stdout
    (out/'git_commit.txt').write_text('NO_COMMIT\n'+git)
    env=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True).stdout
    (out/'environment.txt').write_text(f'Python {sys.version}\nTorch {torch.__version__}\nCUDA {torch.version.cuda}\nGPU {torch.cuda.get_device_name(0)}\nCUDA_VISIBLE_DEVICES {cfg["gpu"]}\n'+env)
    for p in [Path(__file__),ROOT/'src/main/common_zero/common_zero.py',ROOT/'src/main/e0_tcn_cnn/train_e0.py',ROOT/'src/main/e1_frozen_slip_linear/train_e1.py',ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py',ROOT/'src/main/e1_frozen_slip_linear/linear_preconditioned_v2.py']:
        shutil.copy2(p,out/'artifacts/code_snapshot'/p.name)
    dump(out/'artifacts/code_hashes.json',{str(p):sha(p) for p in (out/'artifacts/code_snapshot').iterdir()})
    return out,cfg

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',choices=['E0','E1','E2'],required=True);ap.add_argument('--test',required=True);ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True);seed(42);torch.cuda.init();torch.cuda.reset_peak_memory_stats()
    started=time.time();out,cfg=setup(args);history=[]
    try:
        m=manifest();rows={r['athlete_id']:r for r in m['sessions']};test=args.test;assert test in rows;train=[p for p in rows if p!=test]
        sets={role:{p:data_for(r,role,args.experiment!='E0') for p,r in rows.items()} for role in ['train','eval']}
        dump(out/'artifacts/data_checks.json',dict(**gap_test(),train=train,test=test,windows={p:{r:len(sets[r][p]['y']) for r in sets} for p in rows}))
        if args.smoke:
            # Test athlete is excluded; select the first eight contiguous training windows, all classes required.
            p=train[0];d={k:v[:8] for k,v in sets['train'][p].items()};assert set(d['y'][d['y']>=0])=={0,1,2,3}
            small={'train':{p:d},'eval':{p:d}};cfg.update(epochs=300,patience=300)
            model,state=fit_neural('E0',[p],p,small,rows,cfg,out,history,'same_subset_overfit',300,select=True)
            torch.save(state,out/'checkpoints/best_val.pt');torch.save(state,out/'checkpoints/last.pt')
            score=state['metric']['macro_f1'];dump(out/'metrics.json',dict(status='smoke_completed' if score>=.95 else 'failed',macro_f1=score,not_generalization=True))
            assert score>=.95, f'Overfit failed: {score}'
            (out/'summary.md').write_text(f'# GPU smoke\n\nSame training subset Macro-F1={score:.6f}; not generalization.\n')
            (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True));save_rows(out/'metrics.csv',history);return
        if args.experiment=='E1':prob,state,inner,native=linear_outer(train,test,sets,cfg,out,history)
        else:
            inner=[]
            for val in train:
                tr=[p for p in train if p!=val]
                model,s=fit_neural(args.experiment,tr,val,sets,rows,cfg,out,history,'inner_validation',cfg['epochs'])
                path=out/'checkpoints'/f'inner_{val}_best.pt';torch.save(s,path)
                inner.append(dict(val=val,train=tr,best_epoch=s['epoch'],macro_f1=s['metric']['macro_f1'],checkpoint=str(path)))
                del model;torch.cuda.empty_cache()
            best=max(inner,key=lambda r:r['macro_f1']);shutil.copy2(best['checkpoint'],out/'checkpoints/best_val.pt')
            epochs=max(1,int(math.floor(np.median([r['best_epoch'] for r in inner])+.5)))
            model,state=fit_neural(args.experiment,train,None,sets,rows,cfg,out,history,'outer_refit',epochs,select=False)
            torch.save(state,out/'checkpoints/last.pt')
            norm=state['normalization'];xx=torch.as_tensor((sets['eval'][test]['x']-norm['mean'])/norm['std'],device='cuda')
            prob=pred_neural(model,xx);model.load_state_dict(torch.load(out/'checkpoints/last.pt',weights_only=False)['model_state_dict'])
            assert np.array_equal(prob,pred_neural(model,xx)), 'checkpoint roundtrip differs'
            native=None
        d=sets['eval'][test];yy=d['y'];valid=yy>=0;pp=prob.argmax(-1);result=metrics(yy,pp)
        assert prob.shape==(*yy.shape,4) and np.isfinite(prob).all() and np.allclose(prob.sum(-1),1,atol=1e-5)
        assert len(np.unique(d['t']))==d['t'].size, 'eval timestamps duplicated'
        frozen=0 if args.experiment=='E0' else 116044800
        trainable=sum(v.numel() for v in state['model_state_dict'].values())
        result.update(status='completed',experiment=args.experiment,dataset=m['dataset_version'],protocol=cfg['protocol'],seed=42,run_id=out.name,test_athlete=test,outer_train=train,
            inner_results=inner,native_patch=native,checkpoint=str(out/'checkpoints/last.pt'),manifest_sha256=sha(MANIFEST),
            best_val_macro_f1=max(r['mean_val_macro_f1'] for r in inner) if args.experiment=='E1' else float(np.mean([r['macro_f1'] for r in inner])),
            selected_epoch=state['epoch'],selected_C=state.get('C'),final_solver_converged=state.get('converged'),
            elapsed_seconds=time.time()-started,peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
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
        (out/'summary.md').write_text(f"# {out.name}\n\n- Status: completed; A-SYNC all-zero ablation.\n- Model: {args.experiment}; six-person v2-zero; seed 42.\n- Test: {test}; outer train: {train}; five inner subjects, then five-person refit.\n- Changes vs main v2: all device clock offsets zero; exact same raw IMU grid/model/optimizer budget; labels and label-dependent fitting change. Validation NLL logging added without changing optimization.\n- Macro-F1: {result['macro_f1']:.6f}; Balanced accuracy: {result['balanced_accuracy']:.6f}.\n- Inner mean selected score: {result['best_val_macro_f1']:.6f}; refit epoch: {state['epoch']}; C: {state.get('C')}.\n- Checkpoint: {result['checkpoint']}; best_val.pt is an inner checkpoint, not final test model.\n- Final linear convergence: {state.get('converged')}; inspect all candidates in metrics.csv.\n- This experiment tests label-alignment sensitivity; test performance cannot certify absolute clock accuracy.\n- Next: paired common-support and cross-label evaluation against preserved main v2; no selective replacement of the main offset.\n")
        print(json.dumps({k:result[k] for k in ['status','experiment','test_athlete','macro_f1','elapsed_seconds']},ensure_ascii=False),flush=True)
    except BaseException as e:
        dump(out/'failure.json',dict(status='failed',error=repr(e),traceback=traceback.format_exc(),completed_history_rows=len(history)))
        save_rows(out/'metrics.csv',history or [dict(stage='failed')]);(out/'summary.md').write_text('# Failed\n\n'+traceback.format_exc());raise

if __name__=='__main__':main()
