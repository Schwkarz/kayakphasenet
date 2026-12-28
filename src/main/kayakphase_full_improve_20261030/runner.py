"""Bounded source-only selection, frozen refits, then one outer evaluation batch."""
from __future__ import annotations
import argparse, copy, csv, datetime as dt, fcntl, gc, hashlib, json, math, os
import random, shutil, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

ROOT=Path('/mnt/kayak-lab/SLIP/kayak'); HERE=Path(__file__).resolve().parent
PROTOCOL=ROOT/'configs/kayakphase_full_improve_20261030/protocol.yaml'
P=json.loads(PROTOCOL.read_text()); PREFIX=P['run_prefix']
EXP=ROOT/'experiments/kayakphase_full_improve/20261030_full_label'
UCACHE=ROOT/'data/derived/kayakphase_full_improve_20261030'
sys.path.insert(0,str(ROOT/'src/main/external_baselines_20260916'))
import run_cnn_lstm_four as H
import components as C
common=H.common; dump=H.dump_json
arch=common.module(ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py','full_improve_arch')
SLUG={'乙':'p02','丙':'p03','丁':'p04','甲':'p01'}

def now(): return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()
def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu(v) for v in x)
    return copy.deepcopy(x)
def thash(values):
    h=hashlib.sha256()
    for v in values:h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def normalize(x):return (x/(np.abs(x).mean(-1,keepdims=True)+1e-6)).astype('float32')
def rng_state():return cpu(dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))
def log(out,row):
    line=json.dumps(row,ensure_ascii=False,default=H.json_default)
    print(line,flush=True)
    if out:
        with (out/'train.log').open('a') as f:f.write(line+'\n')
def registry(out,status,record=None):
    r=record or {};path=ROOT/'experiments/experiment_registry.csv'
    with path.open('a+',newline='') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);fields=next(csv.reader(f))
        row=dict(run_id=out.name,date=now(),experiment='KAYAKPHASE_FULL_LABEL_IMPROVEMENT',dataset='kayak_phase_v2_four_20260912',
          model=r.get('candidate',''),seed=r.get('seed',42),git_commit='NO_COMMIT',status=status,
          best_val_metric=r.get('source_score',''),test_metric=r.get('macro_f1',''),
          checkpoint=str(out/'checkpoints/last.pt'),notes='100% source labels; Liu held out; August Wang/Xu only U; source-only selection; '+status)
        f.seek(0,os.SEEK_END);csv.DictWriter(f,fields).writerow({k:row.get(k,'') for k in fields});f.flush();os.fsync(f.fileno())

def source_files():
    files=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[PROTOCOL,ROOT/'AGENTS.md',Path('/mnt/kayak-lab/agent.md'),
      ROOT/'src/main/README.md',ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py',ROOT/'src/main/e2_frozen_slip_tcn/README.md',
      ROOT/'src/main/e4_source_domain_semi_supervised/README.md',ROOT/'configs/four_deterministic_20260912/protocol.md',
      ROOT/'src/main/common_four_deterministic/common_four.py',ROOT/'src/main/e1_frozen_slip_linear/train_e1.py',
      ROOT/'src/main/external_baselines_20260916/run_cnn_lstm_four.py',ROOT/'src/main/external_baselines_20260916/cnn_lstm_model.py',
      ROOT/'src/main/label_budget_20260914/run_label_budget.py',ROOT/'configs/label_budget_20260914/protocol.yaml',
      ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py',ROOT/P['extra_manifest'],
      ROOT/'configs/unlabeled_value_20261026/exclusions.json',common.CACHE/'manifest.json']
    files+=list((ROOT/'src/main/kayakphase_acs_expanded_20261030').glob('*.py'))
    files+=[ROOT/'configs/kayakphase_acs_expanded_20261030/protocol.yaml',ROOT.parent/'SLIP/model_factory/ts_transformer.py',
      ROOT.parent/'SLIP/util/dataset.py',ROOT.parent/'SLIP/util/pos_embed.py',ROOT.parent/'SLIP/config/sensor_encoder/rope_vit_base.yaml']
    return list(dict.fromkeys(files))

def setup(out,candidate,seed,role):
    out.mkdir(parents=True,exist_ok=False)
    for s in ['checkpoints','figures/data','predictions','artifacts/code_snapshot']:(out/s).mkdir(parents=True)
    H.set_determinism(seed);env=H.capture_environment(out)
    (out/'environment.txt').write_text(json.dumps(env,ensure_ascii=False,indent=2)+'\n')
    (out/'command.txt').write_text(sys.executable+' '+' '.join(sys.argv)+'\n')
    git=subprocess.run(['git','status','--short','--branch'],cwd=ROOT,capture_output=True,text=True)
    (out/'git_commit.txt').write_text('NO_COMMIT (unborn master)\n'+git.stdout+git.stderr)
    (out/'config.yaml').write_text(yaml.safe_dump(dict(P,candidate=candidate,seed=seed,run_role=role),allow_unicode=True,sort_keys=False))
    sources={}
    for i,p in enumerate(source_files()):
        dest=out/'artifacts/code_snapshot'/f'{i:02}_{p.name}';shutil.copy2(p,dest)
        sources[str(p)]=dict(sha256=common.sha(p),snapshot=str(dest))
    dump(out/'artifacts/source_hashes.json',sources)
    registry(out,'running',dict(candidate=candidate.get('name',role),seed=seed))

def load_person(row,role):
    d=common.data_for(row,role,True);raw=common.data_for(row,role,False)
    for k in ['y','t','start']:assert np.array_equal(d[k],raw[k]),k
    assert d['x'].shape[1:]==(768,50)
    d['raw']=normalize(raw['x']);return d

def source_data():
    assert common.sha(common.MANIFEST)==P['manifest_sha256']
    rows={r['athlete_id']:r for r in common.manifest()['sessions']}
    # No Liu arrays parsed here. manifest() verifies raw hashes only.
    data={role:{p:load_person(rows[p],role) for p in P['source_people']} for role in ['train','eval']}
    return rows,data

def prepare_u():
    assert not UCACHE.exists();UCACHE.mkdir(parents=True)
    previous=common.module(ROOT/'src/main/kayakphase_acs_expanded_20261030/runner.py','full_improve_encoder_reuse')
    extra,manifest=previous.extra_data.load(P['extra_manifest_sha256'])
    assert set(extra)==set(P['unlabeled_people']) and not set(extra)&{'甲','戊','己'}
    owner=np.concatenate([np.full(len(extra[p]['unlabeled']['x']),i,dtype=np.int64) for i,p in enumerate(P['unlabeled_people'])])
    raw=normalize(np.concatenate([extra[p]['unlabeled']['x'] for p in P['unlabeled_people']]))
    assert raw.shape==(186,6,400)
    started=time.time();encoder=previous.FrozenEncoder();torch.cuda.reset_peak_memory_stats()
    repeated=encoder.encode(raw[:2]);assert torch.equal(repeated,encoder.encode(raw[:2]))
    weak=encoder.encode(raw).cpu().numpy();raw_bank=[];feature_bank=[]
    gen=np.random.default_rng(P['view_bank_seed'])
    for v in range(P['strong_view_bank']):
        strong=C.strong_view(raw,gen);raw_bank.append(strong);feature_bank.append(encoder.encode(strong).cpu().numpy())
        log(None,dict(event='unlabeled_view_cached',view=v+1))
    assert encoder.initial_parameter_hash==thash(encoder.model.parameters())
    np.savez(UCACHE/'views.npz',weak=weak,raw=raw,strong=np.stack(feature_bank),strong_raw=np.stack(raw_bank),owner=owner)
    meta=dict(created_at=now(),people=P['unlabeled_people'],windows=len(raw),no_phase_labels=True,july_used=False,
      extra_manifest=P['extra_manifest'],extra_manifest_sha256=P['extra_manifest_sha256'],
      file_sha256=common.sha(UCACHE/'views.npz'),encoder_info=encoder.info,encoder_parameter_sha256=encoder.initial_parameter_hash,
      exact_repeatability=True,frozen_encoder_unchanged=True,view_seed=P['view_bank_seed'],strong_views=P['strong_view_bank'],
      elapsed_seconds=time.time()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(UCACHE/'manifest.json',meta);del encoder;gc.collect();torch.cuda.empty_cache();return meta

def load_u():
    m=json.loads((UCACHE/'manifest.json').read_text());assert common.sha(UCACHE/'views.npz')==m['file_sha256']
    pre=json.loads((ROOT/'runs'/(PREFIX+'_preflight_seed42')/'metrics.json').read_text())
    assert pre['u_cache']==m
    with np.load(UCACHE/'views.npz') as z:
        assert set(z.files)=={'weak','raw','strong','strong_raw','owner'}
        return {k:torch.as_tensor(z[k],device='cuda:0') for k in z.files}

@torch.no_grad()
def predict(model,d,embedding=False):
    model.eval();parts=[];emb=[];loss=0.;count=0
    for i in range(0,len(d['x']),32):
        f=torch.as_tensor(d['x'][i:i+32],device='cuda:0');r=torch.as_tensor(d['raw'][i:i+32],device='cuda:0')
        logits=C.predict_logits(model,f,r);target=torch.as_tensor(d['y'][i:i+32],device='cuda:0')
        loss+=float(F.cross_entropy(logits.transpose(1,2).reshape(-1,4),target.reshape(-1),ignore_index=-100,reduction='sum'))
        count+=int((target>=0).sum());parts.append(logits.softmax(1).transpose(1,2).cpu().numpy())
        if embedding:emb.append(C.extract_embeddings(model,f,r).cpu().numpy())
    return np.concatenate(parts),loss/count,np.concatenate(emb) if embedding else None

def fit(out,candidate,seed,data,train,val,epochs,u,history,selection=True):
    assert '甲' not in train and val!='甲' and val not in train
    H.set_determinism(seed);torch.cuda.reset_peak_memory_stats()
    model=C.make_model(candidate['mode'],arch.FrozenTokenTCN).cuda()
    teacher=C.make_teacher(model) if candidate['ema'] else None
    init=thash(model.state_dict().values());base_init=thash(model.base.state_dict().values())
    x=torch.as_tensor(np.concatenate([data['train'][p]['x'] for p in train]),device='cuda:0')
    raw=torch.as_tensor(np.concatenate([data['train'][p]['raw'] for p in train]),device='cuda:0')
    y=torch.as_tensor(np.concatenate([data['train'][p]['y'] for p in train]),device='cuda:0')
    yy=y[y>=0];counts=torch.bincount(yy,minlength=4);assert (counts>0).all()
    weights=yy.numel()/(4*counts.float());steps_per_epoch=math.ceil(len(x)/P['batch_size'])
    opt=torch.optim.AdamW(model.parameters(),lr=candidate['lr'],weight_decay=P['weight_decay'])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=P['cosine_horizon_epochs'])
    u_rng=np.random.default_rng(seed+300);order_hash=hashlib.sha256()
    score=-1.;best_epoch=0;stale=0;step=0;curves=[];started=time.time()
    stem='inner_'+SLUG[val] if val else 'outer';best_path=out/'checkpoints'/f'{stem}_best.pt'
    last_path=out/'checkpoints'/f'{stem}_last.pt' if val else out/'checkpoints/last.pt'
    best_probs=None;initial_supervised_logits=None
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(x),device='cuda:0');order_hash.update(order.cpu().numpy().tobytes())
        losses=[];accepted=0;points=0;draws=np.zeros(2,np.int64);classes=np.zeros(4,np.int64);ramp_values=[]
        for idx in order.split(P['batch_size']):
            opt.zero_grad(set_to_none=True)
            logits=C.predict_logits(model,x[idx],raw[idx])
            if step==0:initial_supervised_logits=thash([logits])
            ls=F.cross_entropy(logits.transpose(1,2).reshape(-1,4),y[idx].reshape(-1),weight=weights,ignore_index=-100)
            lu=ls.detach()*0.;ramp=min(1.,max(0.,(step-P['warmup_epochs']*steps_per_epoch+1)/(P['ramp_epochs']*steps_per_epoch)))
            if candidate['ssl'] and ramp>0:
                ii=u_rng.integers(len(u['raw']),size=P['unlabeled_batch_size']);vi=u_rng.integers(P['strong_view_bank'],size=len(ii))
                ui=torch.as_tensor(ii,device='cuda:0');view=torch.as_tensor(vi,device='cuda:0')
                teacher.eval()
                with torch.no_grad():q=C.predict_logits(teacher,u['weak'][ui],u['raw'][ui]).softmax(1).transpose(1,2)
                # Auxiliary stochastic forward must not change the supervised RNG stream.
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(seed+300000+step);torch.cuda.manual_seed(seed+300000+step)
                    strong=C.predict_logits(model,u['strong'][view,ui],u['strong_raw'][view,ui])
                lu,mask=C.masked_soft_kl(strong,q,P['confidence_threshold'])
                accepted+=int(mask.sum());points+=mask.numel()
                draws+=np.bincount(u['owner'][ui].cpu().numpy(),minlength=2)
                classes+=torch.bincount(q.argmax(-1)[mask],minlength=4).cpu().numpy()
            weight=P['unsupervised_weight']*ramp if candidate['ssl'] else 0.
            loss=ls+weight*lu
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite objective')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),P['gradient_clip'],error_if_nonfinite=True);opt.step()
            if teacher is not None:C.update_teacher(teacher,model,step,decay=P['ema_decay'])
            losses.append([float(loss.detach()),float(ls.detach()),float(lu.detach())]);ramp_values.append(weight);step+=1
        sch.step();eval_model=teacher if teacher is not None else model
        vm={};vloss=None;prob=None
        if val:
            prob,vloss,_=predict(eval_model,data['eval'][val]);vm=common.metrics(data['eval'][val]['y'],prob.argmax(-1))
        value=np.mean(losses,axis=0)
        row=dict(candidate=candidate['name'],seed=seed,stage='inner' if val else 'outer_refit',inner_val=val or '',epoch=epoch,
          global_step=step,train_loss=value[0],supervised_loss=value[1],unsupervised_loss=value[2],val_loss=vloss,
          val_macro_f1=vm.get('macro_f1'),learning_rate=opt.param_groups[0]['lr'],labeled_windows=len(x),
          u_points=points,u_accepted=accepted,u_acceptance=accepted/points if points else 0.,u_weight=float(np.mean(ramp_values)),
          draws_wang=int(draws[0]),draws_xu=int(draws[1]),**{'pseudo_'+str(c):int(classes[c]) for c in range(4)})
        if epoch<=P['warmup_epochs']:
            row['warmup_student_sha256']=thash(model.state_dict().values())
            row['warmup_teacher_sha256']=thash(teacher.state_dict().values()) if teacher is not None else ''
        curves.append(row);history.append(row);H.write_csv(out/'metrics.csv',history);H.write_csv(out/'figures/data/training_curve.csv',history)
        payload=cpu(dict(model_state_dict=eval_model.state_dict(),student_state_dict=model.state_dict(),
          teacher_state_dict=teacher.state_dict() if teacher is not None else None,
          optimizer_state_dict=opt.state_dict(),scheduler_state_dict=sch.state_dict(),epoch=epoch,global_step=step,metric=vm,
          config=P,candidate=candidate,seed=seed,train_people=train,validation_person=val,
          checkpoint_role='inner_validation' if val else 'outer_refit',evaluation_weights='EMA' if teacher is not None else 'student',
          rng_state=rng_state(),u_rng_state=u_rng.bit_generator.state,class_counts=counts,class_weights=weights,
          initialization_sha256=init,base_initialization_sha256=base_init,labeled_order_sha256=order_hash.hexdigest(),
          initial_supervised_logits_sha256=initial_supervised_logits,encoder_checkpoint=P['encoder_checkpoint'],
          encoder_checkpoint_sha256=P['encoder_checkpoint_sha256'],unlabeled_people=P['unlabeled_people'] if candidate['ssl'] else [],july_used=False))
        torch.save(payload,last_path)
        improved=not val or vm['macro_f1']>score+1e-6
        if improved:
            score=vm.get('macro_f1',0.);best_epoch=epoch;stale=0;torch.save(payload,best_path)
            if val:best_probs=prob
        else:stale+=1
        log(out,row)
        if selection and stale>=P['source_patience']:break
    if val:
        shutil.copy2(last_path,out/'checkpoints/last.pt')
        d=data['eval'][val];np.savez_compressed(out/'predictions'/f'{stem}_best.npz',labels=d['y'],predictions=best_probs.argmax(-1),probabilities=best_probs,timestamp_ms=d['t'],start=d['start'])
    record=dict(candidate=candidate['name'],seed=seed,train_people=train,validation_person=val,epochs_ran=epoch,steps=step,
      best_epoch=best_epoch,best_macro_f1=score,best_checkpoint=str(best_path),last_checkpoint=str(last_path),
      initial_state_sha256=init,base_initial_state_sha256=base_init,initial_supervised_logits_sha256=initial_supervised_logits,
      labeled_order_sha256=order_hash.hexdigest(),labeled_windows=len(x),steps_per_epoch=steps_per_epoch,
      trainable_parameters=sum(p.numel() for p in model.parameters()),elapsed_seconds=time.time()-started,
      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,curves=curves)
    del x,raw,y,yy,opt,sch,teacher,model,payload;gc.collect();torch.cuda.empty_cache();return record

def preflight():
    out=ROOT/'runs'/(PREFIX+'_preflight_seed42');setup(out,{},42,'preflight')
    log(out,dict(event='preflight_start',time=now()))
    try:
        checks=C.gpu_preflight(arch.FrozenTokenTCN,'cuda:0');rows,data=source_data();checks['gap_contract']=common.gap_test()
        assert all(p not in data['train'] for p in ['甲','戊','己'])
        meta=prepare_u();checks['u_cache']=meta
        H.set_determinism(42);model=C.make_model('base',arch.FrozenTokenTCN).cuda().eval()
        payload=cpu(dict(model_state_dict=model.state_dict(),optimizer_state_dict={},scheduler_state_dict={},epoch=0,global_step=0,
          config=P,seed=42,checkpoint_role='untrained_preflight'))
        torch.save(payload,out/'checkpoints/last.pt');shutil.copy2(out/'checkpoints/last.pt',out/'checkpoints/best_val.pt')
        checks.update(status='passed',source_windows={p:len(data['train'][p]['x']) for p in P['source_people']},outer_labels_parsed=False)
        dump(out/'metrics.json',checks);H.write_csv(out/'metrics.csv',[dict(status='passed')]);(out/'summary.md').write_text('# Preflight passed\n\nGPU deterministic model/loss/EMA/checkpoint checks and August-only unlabeled view cache completed.\n')
        log(out,dict(event='preflight_passed',checks=checks,time=now()))
        registry(out,'completed');return checks
    except BaseException:
        fail=dict(status='failed',traceback=traceback.format_exc());dump(out/'failure.json',fail);(out/'summary.md').write_text('# Failed\n\n'+fail['traceback']);registry(out,'failed');raise

def evaluate(out,candidate,seed,record,source_record,test,role):
    model=C.make_model(candidate['mode'],arch.FrozenTokenTCN).cuda().eval()
    ckpt=out/'checkpoints/last.pt';payload=torch.load(ckpt,map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict'])
    prob,loss,emb=predict(model,test,True);prediction=prob.argmax(-1);valid=test['y']>=0
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=False)['model_state_dict']);again,_,_=predict(model,test)
    assert np.array_equal(prob,again)
    point=common.metrics(test['y'],prediction)
    temporal=common.module(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py','full_temporal').evaluate(test['y'],prediction,test['t'])
    ids=test['start'][:,None]+np.arange(400);assert np.unique(test['t']).size==test['t'].size
    np.savez_compressed(out/'predictions/test_predictions.npz',labels=test['y'],predictions=prediction,probabilities=prob,timestamp_ms=test['t'],start=test['start'],sample_ids=ids)
    H.write_csv(out/'predictions/test_predictions.csv',[dict(sample_id=int(ids[w,t]),subject_id='甲',timestamp_ms=float(test['t'][w,t]),
      ground_truth=int(test['y'][w,t]),prediction=int(prediction[w,t]),**{'p'+str(c):float(prob[w,t,c]) for c in range(4)},
      split='outer_test',run_id=out.name,checkpoint=str(ckpt)) for w,t in zip(*np.where(valid))])
    np.savez_compressed(out/'artifacts/test_embeddings.npz',embeddings=emb[valid],labels=test['y'][valid],sample_ids=ids[valid])
    H.write_csv(out/'figures/data/confusion_matrix.csv',[dict(true_class=i,**{'pred_'+str(c):int(v) for c,v in enumerate(row)}) for i,row in enumerate(point['confusion_matrix'])])
    dump(out/'artifacts/temporal_metrics.json',temporal);dump(out/'artifacts/per_class_metrics.json',point['per_class'])
    result=dict(status='completed',run_id=out.name,role=role,candidate=candidate['name'],candidate_config=candidate,seed=seed,**point,
      temporal=temporal,test_loss=loss,checkpoint=str(ckpt),checkpoint_roundtrip_exact=True,evaluation_weights=payload['evaluation_weights'],
      source_score=source_record['score'],source_selection=source_record,refit=record,trainable_parameters=record['trainable_parameters'],
      frozen_parameters=P['frozen_encoder_parameters'],label_fraction=1.0,july_used=False,outer_test='甲',train_people=P['source_people'])
    dump(out/'metrics.json',result)
    (out/'summary.md').write_text(f'# {out.name}\n\nStatus: completed.\n\n- 100% source labels; Liu held out; seed {seed}.\n- Candidate: {candidate["name"]}; evaluation weights {payload["evaluation_weights"]}.\n- Source-only selection frozen before final refit. Epochs {record["epochs_ran"]}; updates {record["steps"]}.\n- Macro-F1 {point["macro_f1"]:.8f}; segment F1@25 {temporal["segmental"]["f1_at_25"]["f1"]:.6f}.\n- Last checkpoint: {ckpt}; best_val.pt is source-inner model.\n- Full student, optimizer, scheduler, EMA and RNG states retained; reload exact.\n- Exploratory single held-out person; all three confirmation seeds retained.\n')
    registry(out,'completed',result);log(out,dict(event='outer_result',run_id=out.name,macro_f1=point['macro_f1']))
    del model,payload;gc.collect();torch.cuda.empty_cache();return result

def train():
    assert json.loads((ROOT/'runs'/(PREFIX+'_preflight_seed42')/'metrics.json').read_text())['status']=='passed'
    EXP.mkdir(parents=True,exist_ok=False);active=[]
    try:
        rows,data=source_data();u=load_u();candidates={c['name']:c for c in P['candidates']}
        source=[];source_dirs={};all_inner={}
        for candidate in P['candidates']:
            name=candidate['name'];out=ROOT/'runs'/(PREFIX+'_source_'+name+'_seed42');setup(out,candidate,42,'source_selection');active.append(out)
            history=[];inner=[]
            for val in P['source_people']:
                fit_record=fit(out,candidate,42,data,[p for p in P['source_people'] if p!=val],val,P['max_source_epochs'],u,history)
                inner.append(fit_record);dump(out/'artifacts/inner_results.json',inner)
            score=float(np.mean([r['best_macro_f1'] for r in inner]));epochs=max(1,int(math.floor(np.median([r['best_epoch'] for r in inner])+.5)))
            best=max(inner,key=lambda r:r['best_macro_f1']);shutil.copy2(best['best_checkpoint'],out/'checkpoints/best_val.pt')
            r=dict(candidate=name,score=score,refit_epochs=epochs,per_person={x['validation_person']:x['best_macro_f1'] for x in inner},inner_best_epochs=[r['best_epoch'] for r in inner],run_id=out.name)
            source.append(r);source_dirs[name]=out;all_inner[name]=inner
            dump(out/'metrics.json',dict(status='completed_source_only',**r,inner=inner,outer_test_evaluated=False));registry(out,'completed_source_only',dict(r,source_score=score))
            (out/'summary.md').write_text(f'# Source-only candidate {name}\n\nCompleted all three source folds. Mean best Macro-F1 {score:.8f}; median epoch {epochs}. No Liu evaluation.\n')
            dump(EXP/'source_candidates.json',source);H.write_csv(EXP/'source_candidates.csv',[{k:v for k,v in z.items() if not isinstance(v,(dict,list))} for z in source])
            log(None,dict(event='source_candidate_complete',**r))
        winner=max(source[1:],key=lambda r:r['score']);original=source[0];E=winner['refit_epochs'];chosen=candidates[winner['candidate']]
        final_plan=[]
        for seed in P['confirmation_seeds']:
            final_plan.append(dict(candidate=chosen,seed=seed,epochs=E,role='selected'))
            final_plan.append(dict(candidate=candidates['original'],seed=seed,epochs=E,role='matched_original'))
            if chosen['ssl']:
                paired='detail_ema' if chosen['mode']=='detail' else 'ema'
                final_plan.append(dict(candidate=candidates[paired],seed=seed,epochs=E,role='matched_supervised_ablation'))
        if original['refit_epochs']!=E:
            final_plan.append(dict(candidate=candidates['original'],seed=42,epochs=original['refit_epochs'],role='historical_reproduction'))
        selection=dict(frozen_at=now(),source_candidates=source,winner=winner,original=original,final_plan=final_plan,
          prior_test_seen=True,current_outer_labels_parsed=False,source_only_selection=True,protocol_sha256=common.sha(PROTOCOL),
          unlabeled_cache_manifest_sha256=common.sha(UCACHE/'manifest.json'),unlabeled_cache_file_sha256=common.sha(UCACHE/'views.npz'))
        dump(EXP/'selection_frozen_before_test.json',selection);log(None,dict(event='selection_frozen',winner=winner,final_fits=len(final_plan)))
        finals=[]
        for plan in final_plan:
            c=plan['candidate'];seed=plan['seed'];out=ROOT/'runs'/(PREFIX+'_'+plan['role']+'_'+c['name']+'_seed'+str(seed))
            setup(out,c,seed,plan['role']);active.append(out);shutil.copy2(source_dirs[c['name']]/'checkpoints/best_val.pt',out/'checkpoints/best_val.pt')
            dump(out/'artifacts/selection.json',selection);history=[]
            record=fit(out,c,seed,data,P['source_people'],None,plan['epochs'],u,history,False)
            dump(out/'artifacts/refit.json',record);finals.append(dict(**plan,out=str(out),refit=record))
        # Verify all parameters/configuration choices before any current Liu label access.
        frozen=dict(frozen_at=now(),selection_sha256=common.sha(EXP/'selection_frozen_before_test.json'),
          final_checkpoints={f['out']:common.sha(Path(f['out'])/'checkpoints/last.pt') for f in finals},outer_labels_parsed=False)
        dump(EXP/'all_final_models_frozen.json',frozen)
        test=load_person(rows['甲'],'eval')
        dump(EXP/'outer_access.json',dict(accessed_at=now(),freeze_sha256=common.sha(EXP/'all_final_models_frozen.json'),test_points=int((test['y']>=0).sum()),people=['甲']))
        results=[]
        for f in finals:
            source_record=next(r for r in source if r['candidate']==f['candidate']['name'])
            r=evaluate(Path(f['out']),f['candidate'],f['seed'],f['refit'],source_record,test,f['role']);results.append(r)
        historical=ROOT/'runs'/P['historical_full_label_run'];old=torch.load(historical/'checkpoints/last.pt',map_location='cpu',weights_only=False)
        reproduction=next((r for r in results if r['seed']==42 and r['candidate']=='original' and r['refit']['epochs_ran']==4),None)
        if reproduction:
            new=torch.load(Path(reproduction['checkpoint']),map_location='cpu',weights_only=False)
            weights_equal=all(torch.equal(v,new['model_state_dict']['base.'+k]) for k,v in old['model_state_dict'].items())
            with np.load(historical/'predictions/test_predictions.npz') as z:hp=z['probabilities'].copy()
            with np.load(ROOT/'runs'/reproduction['run_id']/'predictions/test_predictions.npz') as z:np_=z['probabilities'].copy()
            repro=dict(weights_exact=weights_equal,probabilities_exact=np.array_equal(hp,np_),historical_macro_f1=json.loads((historical/'metrics.json').read_text())['macro_f1'],current_macro_f1=reproduction['macro_f1'])
        else:repro=dict(status='source-selected original epoch differs from historical; report without claiming exact reproduction')
        table=[dict(run_id=r['run_id'],role=r['role'],candidate=r['candidate'],seed=r['seed'],macro_f1=r['macro_f1'],balanced_accuracy=r['balanced_accuracy'],accuracy=r['accuracy'],
          f1_at_25=r['temporal']['segmental']['f1_at_25']['f1'],epochs=r['refit']['epochs_ran'],updates=r['refit']['steps'],trainable_parameters=r['trainable_parameters'],
          peak_allocated_mib=r['refit']['peak_allocated_mib'],refit_seconds=r['refit']['elapsed_seconds'],checkpoint=r['checkpoint']) for r in results]
        H.write_csv(EXP/'final_results.csv',table)
        summary=dict(status='completed',completed_at=now(),protocol=P,selection=selection,results=table,historical_reproduction=repro,
          source_only_model_selection=True,all_final_models_frozen_before_test=True)
        dump(EXP/'summary.json',summary);log(None,dict(event='experiment_complete',winner=winner['candidate'],historical_reproduction=repro))
    except BaseException as exc:
        status='interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed'
        fail=dict(status=status,traceback=traceback.format_exc(),time=now());dump(EXP/'failure.json',fail)
        for out in active:
            if not (out/'metrics.json').exists():
                dump(out/'failure.json',fail);(out/'summary.md').write_text('# '+status+'\n\n'+fail['traceback']);registry(out,status)
        raise

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--action',choices=['preflight','train'],required=True);args=ap.parse_args()
    assert torch.cuda.is_available() and P['status']=='frozen_before_results'
    torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(P['gpu_allocator_limit_mib']*2**20/torch.cuda.get_device_properties(0).total_memory)
    H.set_determinism(42)
    if args.action=='preflight':preflight()
    else:train()
if __name__=='__main__':main()
