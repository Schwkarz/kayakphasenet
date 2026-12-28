"""GPU FP32 nested-LOSO label-budget run; one immutable outer run."""
import argparse
import contextlib
import copy
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
sys.path.insert(0,str(ROOT/'src/main/e2_frozen_slip_tcn'))
import run_four as base
sys.path.insert(0,str(ROOT/'src/main/common_four_deterministic'))
import common_four as deterministic

LOGICAL_EXP=None
FRACTION=None
OUTER_TEST=None
SOURCE=None
VISIBLE={}
FULL_WINDOWS={}
CALL_AUDIT=[]
PROTOCOL=ROOT/'configs/label_budget_20260914/protocol.yaml'


def patch_labels(y,patch=8):
    blocks=y.reshape(len(y),-1,patch)
    result=np.full(blocks.shape[:2],-100,dtype='int64')
    for i in range(len(blocks)):
        for j in range(blocks.shape[1]):
            valid=blocks[i,j][blocks[i,j]>=0]
            if len(valid)>=math.ceil(patch/2):result[i,j]=np.bincount(valid,minlength=4).argmax()
    return result


def build_visible(rows,fraction):
    result={}
    for person,row in rows.items():
        with np.load(row['aligned_npz']) as z:
            valid=z['valid_supervision']&(z['phase_id']>0)
        ids=np.flatnonzero(valid);n=len(ids);target=n if fraction==1 else int(math.floor(n*fraction))
        lo=(n-target)//2;chosen=ids[lo:lo+target]
        mask=np.zeros(len(valid),dtype=bool);mask[chosen]=True
        result[person]=dict(mask=mask,available_valid=n,target_visible=len(chosen),
            first_index=int(chosen[0]),last_index=int(chosen[-1]),
            first_timestamp_ms=None,last_timestamp_ms=None)
        with np.load(row['aligned_npz']) as z:
            result[person]['first_timestamp_ms']=float(z['timestamp_ms'][chosen[0]])
            result[person]['last_timestamp_ms']=float(z['timestamp_ms'][chosen[-1]])
    return result


def budget_data_for(row,role,features=False):
    d=SOURCE.data_for(row,role,features)
    person=row['athlete_id']
    full_test=role=='eval' and person==OUTER_TEST
    if FRACTION==1 or full_test:
        CALL_AUDIT.append(dict(person=person,role=role,features=features,full_outer_test=full_test,
            original_windows=len(d['y']),kept_windows=len(d['y']),visible_points=int((d['y']>=0).sum())))
        return d
    indices=d['start'][:,None]+np.arange(400)[None,:]
    allowed=VISIBLE[person]['mask'][indices]
    y=np.where(allowed,d['y'],-100)
    keep=(y>=0).mean(1)>=.95
    if not keep.any():raise ValueError(f'No budget windows: {person} {role} {FRACTION}')
    out={k:(v[keep].copy() if isinstance(v,np.ndarray) and len(v)==len(keep) else v) for k,v in d.items()}
    out['y']=y[keep].astype('int64')
    if features:out['patch_y']=patch_labels(out['y'])
    CALL_AUDIT.append(dict(person=person,role=role,features=features,full_outer_test=False,
        original_windows=len(d['y']),kept_windows=len(out['y']),visible_points=int((out['y']>=0).sum())))
    return out


def pred_fp32(model,x):
    model.eval();parts=[]
    with torch.inference_mode():
        for i in range(0,len(x),32):
            parts.append(model(x[i:i+32]).float().softmax(1).transpose(1,2).cpu().numpy())
    return np.concatenate(parts)


def fit_fp32(exp,train,val,sets,rows,cfg,out,history,stage,epochs,select=True):
    base.seed(cfg['seed'])
    if exp=='E0':
        raw=base.module(ROOT/'src/main/e0_tcn_cnn/train_e0.py','budget_e0_arch')
        model=raw.RawImuTCN().to(base.DEVICE)
        unique=[]
        for p in train:
            with np.load(rows[p]['aligned_npz']) as z:unique.append(z['imu'])
        a=np.concatenate(unique).astype('float64')
        mean=a.mean(0).astype('float32')[None,:,None]
        std=np.maximum(a.std(0),1e-6).astype('float32')[None,:,None]
    else:
        arch=base.module(ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py','budget_e2_arch')
        model=arch.FrozenTokenTCN().to(base.DEVICE);mean=np.float32(0);std=np.float32(1)
    x=torch.as_tensor((base.concatenate(sets['train'],train,'x')-mean)/std,device=base.DEVICE)
    y=torch.as_tensor(base.concatenate(sets['train'],train,'y'),device=base.DEVICE)
    vx=torch.as_tensor((sets['eval'][val]['x']-mean)/std,device=base.DEVICE) if val else None
    yy=y[y>=0];counts=torch.bincount(yy,minlength=4);assert (counts>0).all(),counts
    weights=yy.numel()/(4*counts.float())
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg['epochs'])
    target_exposures=sum(FULL_WINDOWS[p]['train'] for p in train)
    assert len(x)<=target_exposures
    repeat_factor=target_exposures/len(x)
    best=None;score=-1.;stale=0;global_step=0
    for epoch in range(1,epochs+1):
        model.train();orders=[];remaining=target_exposures
        while remaining:
            order=torch.randperm(len(x),device=base.DEVICE)[:remaining]
            orders.append(order);remaining-=len(order)
        order=torch.cat(orders);assert len(order)==target_exposures
        losses=[]
        for idx in order.split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x[idx])
            loss=F.cross_entropy(logits.transpose(1,2).reshape(-1,4),y[idx].reshape(-1),weight=weights,ignore_index=-100)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            optimizer.step();losses.append(loss.detach());global_step+=1
        scheduler.step()
        vm=base.metrics(sets['eval'][val]['y'],pred_fp32(model,vx).argmax(-1)) if val else {}
        history.append(dict(stage=stage,inner_val=val or '',epoch=epoch,global_step=global_step,
            train_loss=float(torch.stack(losses).mean()),val_loss='',learning_rate=optimizer.param_groups[0]['lr'],
            unique_train_windows=len(x),train_window_exposures=target_exposures,repeat_factor=repeat_factor,
            visible_train_points=int((y>=0).sum()),**{k:vm.get(k,'') for k in ['accuracy','precision','recall','f1','macro_f1','weighted_f1']}))
        print(json.dumps(history[-1],ensure_ascii=False),flush=True)
        if not select or vm['macro_f1']>score+1e-6:
            score=vm.get('macro_f1',0.);stale=0
            best=dict(model_state_dict=base.cpu(model.state_dict()),optimizer_state_dict=base.cpu(optimizer.state_dict()),
                scheduler_state_dict=base.cpu(scheduler.state_dict()),epoch=epoch,global_step=global_step,metric=vm,
                config=cfg,seed=cfg['seed'],rng_state=base.cpu(base.rng()),normalization=dict(mean=mean,std=std),
                class_counts=base.cpu(counts),class_weights=base.cpu(weights),train_athletes=train,val_athlete=val,
                model=LOGICAL_EXP,checkpoint_role='inner_best' if val else 'outer_train_refit',
                label_fraction=FRACTION,unique_train_windows=len(x),train_window_exposures_per_reference_epoch=target_exposures,
                repeat_factor=repeat_factor,visible_train_points=int((y>=0).sum()))
        else:stale+=1
        if select and stale>=cfg['patience']:break
    assert best is not None
    model.load_state_dict(best['model_state_dict']);return model,best


def configure_source(args):
    global SOURCE
    if args.experiment=='APRETRAIN':
        os.environ['KAYAK_RANDOM_ENCODER_SEED']=str(args.seed)
        sys.path.insert(0,str(ROOT/'src/main/common_four_random_frozen'))
        import common_random
        assert common_random.ENCODER_SEED==args.seed
        SOURCE=common_random
    else:SOURCE=deterministic
    for name in ['ROOT','MANIFEST','CACHE','CKPT_HASH','NAMES','INCLUDED','EXCLUDED','sha','dump','module','manifest','seed','data_for','metrics','gap_test']:
        setattr(base,name,getattr(SOURCE,name))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',choices=['E0','E2','APRETRAIN'],required=True)
    parser.add_argument('--fraction',type=float,choices=[.25,.5,1.],required=True)
    parser.add_argument('--test',choices=deterministic.INCLUDED,required=True)
    parser.add_argument('--seed',type=int,choices=[42,43,44],required=True)
    parser.add_argument('--device',choices=['cuda'],default='cuda')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    global LOGICAL_EXP,FRACTION,OUTER_TEST,VISIBLE,FULL_WINDOWS
    LOGICAL_EXP=args.experiment;FRACTION=args.fraction;OUTER_TEST=args.test
    configure_source(args)
    manifest=SOURCE.manifest();rows={r['athlete_id']:r for r in manifest['sessions']}
    VISIBLE=build_visible(rows,FRACTION)
    FULL_WINDOWS={p:{role:len(SOURCE.data_for(row,role,args.experiment!='E0')['y']) for role in ['train','eval']} for p,row in rows.items()}
    protocol=yaml.safe_load(PROTOCOL.read_text());assert protocol['status']=='frozen_before_results'
    original_setup=base.setup
    def setup(parsed):
        out,cfg=original_setup(parsed)
        cfg.update(experiment=LOGICAL_EXP,dataset='kayak_phase_v2_four_label_budget_20260914',
            protocol=protocol['protocol_version'],label_fraction=FRACTION,
            visible_label_rule=protocol['visible_label_selection'],optimization_budget=protocol['optimization_budget'],
            inner_validation_budget_fraction=FRACTION,outer_test_budget_fraction=1.0,july_used=False,
            execution_device='cuda:0',amp='disabled; GPU FP32; TF32 disabled',
            precision='float32',protocol_sha256=base.sha(PROTOCOL),feature_cache=str(SOURCE.CACHE),
            random_encoder_seed=args.seed if LOGICAL_EXP=='APRETRAIN' else None,
            pretraining=LOGICAL_EXP=='E2')
        shutil.copy2(Path(__file__),out/'artifacts/code_snapshot'/Path(__file__).name)
        shutil.copy2(PROTOCOL,out/'artifacts/code_snapshot'/PROTOCOL.name)
        if LOGICAL_EXP=='APRETRAIN':
            shutil.copy2(ROOT/'src/main/common_four_random_frozen/common_random.py',out/'artifacts/code_snapshot/common_random.py')
        (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
        base.dump(out/'artifacts/label_budget_contract.json',dict(fraction=FRACTION,outer_test=OUTER_TEST,
            visible={p:{k:v for k,v in q.items() if k!='mask'} for p,q in VISIBLE.items()},full_windows=FULL_WINDOWS,
            outer_test_full=True,inner_validation_fraction=FRACTION,selection_used_phase_values=False))
        base.dump(out/'artifacts/code_hashes.json',{str(p):base.sha(p) for p in (out/'artifacts/code_snapshot').iterdir()})
        return out,cfg
    base.setup=setup;base.data_for=budget_data_for;base.fit_neural=fit_fp32;base.pred_neural=pred_fp32
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    original_argv=sys.argv[:]
    sys.argv=[sys.argv[0],'--experiment','E0' if LOGICAL_EXP=='E0' else 'E2','--test',args.test,
        '--seed',str(args.seed),'--device','cuda','--output',args.output]
    base.main();sys.argv=original_argv
    out=Path(args.output)
    metrics=json.loads((out/'metrics.json').read_text())
    metrics.update(experiment=LOGICAL_EXP,label_fraction=FRACTION,july_used=False,
        precision='GPU_FP32_TF32_disabled',protocol_version=protocol['protocol_version'],
        data_call_audit=CALL_AUDIT,random_encoder_seed=args.seed if LOGICAL_EXP=='APRETRAIN' else None)
    base.dump(out/'metrics.json',metrics)
    cfg=yaml.safe_load((out/'config.yaml').read_text())
    (out/'command.txt').write_text(sys.executable+' '+' '.join(original_argv)+'\n')
    (out/'summary.md').write_text(f"# {out.name}\n\n- Status: completed.\n- Experiment: {LOGICAL_EXP}; label fraction: {FRACTION:.2f}; seed: {args.seed}.\n- Outer test: {args.test}, always evaluated on full labeled support.\n- Inner training and validation labels: centered nested {FRACTION:.0%} block per allowed person; labels hidden before the 95% window gate.\n- Optimization: full-budget window exposure matched per reference epoch; unique information intentionally differs.\n- July data: not used.\n- Device: GPU FP32, TF32 disabled.\n- Macro-F1: {metrics['macro_f1']:.6f}; Micro-F1/Accuracy: {metrics['micro_f1']:.6f}.\n- Selected refit epoch: {metrics['selected_epoch']}; peak GPU memory: {metrics['peak_gpu_memory_mb']:.2f} MiB.\n- Checkpoint: {metrics['checkpoint']}. best_val.pt is an inner checkpoint; last.pt is the outer refit model.\n- This curve measures simulated annotation visibility, not new independent subjects or measured annotation labor.\n")
    print(json.dumps(dict(status='completed',experiment=LOGICAL_EXP,fraction=FRACTION,test=args.test,
        seed=args.seed,macro_f1=metrics['macro_f1'],elapsed_seconds=metrics['elapsed_seconds']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
