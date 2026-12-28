"""Matched-budget source-only KayakPhaseNet supervised/ACS-HAR pilot.

Each paired fit shares only frozen labeled features and prescribed input randomness.
Trainable heads, optimizers, gradients and source validation records are independent.
"""
from __future__ import annotations
import argparse,copy,csv,datetime as dt,fcntl,gc,hashlib,json,math,os,random,shutil,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

ROOT=Path('/mnt/kayak-lab/SLIP/kayak');HERE=Path(__file__).resolve().parent
PROTOCOL=ROOT/'configs/kayakphase_acs_expanded_20261030/protocol.yaml'
P=yaml.safe_load(PROTOCOL.read_text())
sys.path.insert(0,str(ROOT/'src/main/external_baselines_20260916'))
import run_cnn_lstm_four as helper
common=helper.common;dump=helper.dump_json
head_arch=common.module(ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py','kayak_acs_head_arch')
method=common.module(HERE/'method.py','kayak_acs_method')
extra_data=common.module(HERE/'august_data.py','kayak_august_extra_data')
TEMPORAL=ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py'
ARMS=P['arms']

def confidence_state():
    return method.ConfidenceState('cuda:0',momentum=P['threshold_ema'],
        initial_threshold=P['threshold_initial'],minimum_threshold=P['threshold_floor'])

def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()
def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu(v) for v in x)
    return copy.deepcopy(x)
def tensor_hash(values):
    h=hashlib.sha256()
    for v in values:h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def say(out,row):
    line=json.dumps(row,ensure_ascii=False,default=helper.json_default);print(line,flush=True)
    if out:
        with (out/'train.log').open('a') as f:f.write(line+'\n')
def registry(out,arm,status,record=None):
    path=ROOT/'experiments/experiment_registry.csv';record=record or {}
    with path.open('a+',newline='') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);fields=next(csv.reader(f))
        row=dict(run_id=out.name,date=now(),experiment='KAYAKPHASENET_ACS_EXPANDED_AUGUST_'+arm,
          dataset=P['dataset'],model='Frozen_SLIP_TCN',seed=42,git_commit='NO_COMMIT',status=status,
          best_val_metric=record.get('selected_mean_inner_macro_f1',''),test_metric=record.get('macro_f1',''),
          checkpoint=str(out/'checkpoints/last.pt') if status=='completed' else '',
          notes='append-only; Liu held out; extra August Wang/Xu unlabeled; warmup2 ramp3 confidence>=0.9; 25% labels; fixed7 epochs; NO JULY; '+status)
        f.seek(0,os.SEEK_END);csv.DictWriter(f,fields).writerow({k:row.get(k,'') for k in fields});f.flush();os.fsync(f.fileno())
def snapshot(out,arm):
    out.mkdir(parents=True,exist_ok=False)
    for d in ['checkpoints','predictions','figures/data','artifacts/code_snapshot']:(out/d).mkdir(parents=True)
    helper.set_determinism(42);env=helper.capture_environment(out)
    (out/'environment.txt').write_text(json.dumps(env,ensure_ascii=False,indent=2)+'\n')
    (out/'command.txt').write_text(sys.executable+' '+' '.join(sys.argv)+'\n')
    (out/'config.yaml').write_text(yaml.safe_dump(dict(P,arm=arm),allow_unicode=True,sort_keys=False))
    slip=ROOT.parent/'SLIP'
    files=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[PROTOCOL,ROOT/'AGENTS.md',Path('/mnt/kayak-lab/agent.md'),
      ROOT/'src/main/README.md',ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py',ROOT/'src/main/e2_frozen_slip_tcn/README.md',
      ROOT/'src/main/e1_frozen_slip_linear/train_e1.py',ROOT/'src/main/common_four_deterministic/common_four.py',
      ROOT/'src/main/external_baselines_20260916/run_cnn_lstm_four.py',ROOT/'src/main/external_baselines_20260916/cnn_lstm_model.py',
      HERE/'method.py',ROOT/'src/main/e4_source_domain_semi_supervised/README.md',
      ROOT/'configs/four_deterministic_20260912/protocol.md',TEMPORAL,ROOT/P['prior_budget_source'],
      ROOT/'scripts/eval/audit_kayakphase_acs_expanded_20261030.py',
      ROOT/'scripts/plot/plot_kayakphase_acs_expanded_20261030.py',
      slip/'model_factory/ts_transformer.py',slip/'util/dataset.py',slip/'util/pos_embed.py',slip/'config/sensor_encoder/rope_vit_base.yaml']
    extra_manifest=json.loads((ROOT/P['extra_unlabeled_manifest']).read_text())
    files += [ROOT/P['extra_unlabeled_manifest']] + [Path(v['path']) for v in extra_manifest['source_references'].values()]
    sources={}
    for i,p in enumerate(files):
        dest=out/'artifacts/code_snapshot'/(str(i).zfill(2)+'_'+p.name);shutil.copy2(p,dest)
        sources[str(p)]={'sha256':common.sha(p),'snapshot':str(dest)}
    dump(out/'artifacts/source_hashes.json',sources)
    return env

def source_data(row):
    with np.load(row['aligned_npz']) as z:
        x=z['imu'].astype('float32');t=z['timestamp_ms'].copy();seg=z['continuous_segment_id'].copy()
        valid=z['valid_supervision']&(z['phase_id']>0)
        truth=np.where(valid,z['phase_id']-1,-100).astype('int64')
    assert np.isfinite(x).all()
    ids=np.flatnonzero(valid);n=int(math.floor(len(ids)*P['label_fraction']));lo=(len(ids)-n)//2
    chosen=ids[lo:lo+n];visible=np.zeros(len(x),bool);visible[chosen]=True
    y=np.where(visible,truth,-100)
    labeled=common.windows(x,y,t,seg,200);val=common.windows(x,y,t,seg,400)
    full=common.windows(x,np.zeros(len(x),dtype='int64'),t,seg,200)
    keep=~visible[full['start'][:,None]+np.arange(400)].any(1)
    u={k:full[k][keep] for k in ['x','t','start']}
    assert len(u['x']) and len(labeled['x']) and len(val['x'])
    assert not visible[u['start'][:,None]+np.arange(400)].any()
    record={'person':row['athlete_id'],'source':row['aligned_npz'],'source_sha256':row['aligned_npz_sha256'],
       'visible_points':int(visible.sum()),'first_visible':int(chosen[0]),'last_visible':int(chosen[-1]),
       'labeled_windows':len(labeled['x']),'validation_windows':len(val['x']),'unlabeled_windows':len(u['x']),
       'full_input_windows':len(full['x']),'unlabeled_visible_overlap':0,'july_used':False,'unlabeled_uses_hidden_phase_values':False,
       'unlabeled_x_sha256':hashlib.sha256(u['x'].tobytes()).hexdigest(),'labeled_y_sha256':hashlib.sha256(labeled['y'].tobytes()).hexdigest()}
    return dict(labeled=labeled,validation=val,unlabeled=u,record=record)
def cat(data,people,role,key):return np.concatenate([data[p][role][key] for p in people])
def normalize(x):return (x/(np.abs(x).mean(-1,keepdims=True)+1e-6)).astype('float32')

class FrozenEncoder:
    def __init__(self):
        e1=common.module(ROOT/'src/main/e1_frozen_slip_linear/train_e1.py','kayak_acs_encoder_loader')
        # The original loader already materializes weights on CPU first. Keep them
        # there while waiting, so slow imports/I/O cannot invalidate a stale gate.
        self.model,self.prepare,self.info=e1.load_slip_encoder(ROOT.parent/'SLIP',Path(P['encoder_checkpoint']),torch.device('cpu'))
        assert self.info['checkpoint_sha256']==P['encoder_checkpoint_sha256']
        assert self.info['total_parameters']==P['encoder_parameters'] and self.info['trainable_parameters']==0
        self.model.eval();self.initial_parameter_hash=tensor_hash(self.model.parameters())
        while True:
            free,_=torch.cuda.mem_get_info(0)
            if free/2**20>=P['minimum_free_gpu_mib_before_start']:break
            say(None,{'event':'encoder_waiting_before_GPU_allocation','time':now(),'free_mib':free/2**20,'required_mib':P['minimum_free_gpu_mib_before_start']})
            time.sleep(30)
        self.model.to('cuda:0')
    @torch.no_grad()
    def encode(self,x):
        assert x.ndim==3 and x.shape[1:]==(6,400) and np.isfinite(x).all()
        parts=[]
        for i in range(0,len(x),P['encoder_microbatch']):
            batch=x[i:i+P['encoder_microbatch']];s=[];m=[];t=[]
            for sample in batch:
                values,mask,tm=self.prepare(sample,patch_size=8,return_patches=True)
                s.append([values[c].cuda() for c in range(6)]);m.append([mask[c].cuda() for c in range(6)]);t.append([tm[c].cuda() for c in range(6)])
            tokens,mask=self.model(s,m,t)
            assert tokens.shape==(len(batch),300,768)
            f=tokens.reshape(len(batch),6,50,768).mean(1)
            good=mask.reshape(len(batch),6,50).all(1)
            parts.append(f.masked_fill(~good.unsqueeze(-1),0).transpose(1,2).contiguous())
        result=torch.cat(parts)
        assert not result.requires_grad and torch.isfinite(result).all()
        return result

def seeded_forward(model,features,seed):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed);torch.cuda.manual_seed(seed)
        return model(features)

@torch.no_grad()
def predict_features(model,features,y,embeddings=False):
    model.eval();probs=[];vectors=[];loss=0.;count=0
    for i in range(0,len(features),8):
        f=features[i:i+8]
        h=model.blocks(model.proj(model.norm(f.transpose(1,2)).transpose(1,2)))
        logits=model.head(h)@model.upsample_matrix
        target=torch.as_tensor(y[i:i+8],device='cuda:0')
        loss+=float(F.cross_entropy(logits.transpose(1,2).reshape(-1,4),target.reshape(-1),ignore_index=-100,reduction='sum'))
        count+=int((target>=0).sum());probs.append(logits.softmax(1).transpose(1,2).cpu().numpy())
        if embeddings:vectors.append((h@model.upsample_matrix).transpose(1,2).cpu().numpy())
    return np.concatenate(probs),loss/count,np.concatenate(vectors) if embeddings else None

def unit_checks():
    state=confidence_state();state.global_threshold.fill_(.98)
    state.class_mean.copy_(torch.tensor([.4,.3,.2,.1],device='cuda:0'))
    assert torch.allclose(state.thresholds(),torch.tensor([.98,.9,.9,.9],device='cuda:0'),atol=1e-6)
    state.global_threshold.fill_(.9)
    p=torch.tensor([[[.95,.02,.02,.01],[.96,.02,.01,.01],[.85,.05,.05,.05],[.25]*4]],device='cuda:0')
    state.class_mean.fill_(.25)
    logits=torch.zeros(1,4,4,device='cuda:0',requires_grad=True)
    lu,_,mask,_=method.unsupervised_losses(logits,p,state)
    assert int(mask.sum())==2 and abs(float(lu)-.5*math.log(4))<1e-6
    lu.backward();assert logits.grad.abs().sum()>0
    assert mask.tolist()==[[True,True,False,False]]
    a,b,_,_=method.unsupervised_losses(torch.zeros(1,4,4,device='cuda:0'),torch.full_like(p,.25),state)
    assert float(a)==float(b)==0
    assert [method.unsupervised_weight(x,36) for x in [0,71,72,179,180,251]]==[0.,0.,1/108,1.,1.,1.]
    rng=np.random.default_rng(42);arr=rng.dirichlet(np.ones(4),size=(2,400)).astype('float32')
    _,mapping=method.strong_view(rng.normal(size=(2,6,400)).astype('float32'),rng)
    got=method.warp_probabilities(torch.tensor(arr,device='cuda:0'),mapping).cpu().numpy()
    expected=np.stack([np.stack([np.interp(mapping[i],np.arange(400),arr[i,:,c]) for c in range(4)],-1) for i in range(2)])
    assert np.allclose(got,expected,atol=2e-6)
    return {'strict_dynamic_threshold':True,'low_confidence_rejected':True,'accepted_loss_backward_nonzero':True,
      'warmup_ramp_schedule':True,'full_batch_denominator':True,'empty_mask_zero':True,'time_warp_alignment':True,'gap_windows':common.gap_test()}

def preflight(out,data,rows):
    env=snapshot(out,'preflight');registry(out,'preflight','running')
    try:
        checks=unit_checks();encoder=FrozenEncoder();torch.cuda.reset_peak_memory_stats()
        x=normalize(data['乙']['labeled']['x'][:8]);u=normalize(np.concatenate([data[p]['unlabeled']['x'][:8] for p in P['extra_unlabeled_people']]))
        rng=np.random.default_rng(420);weak=method.scaling(u,rng);strong,mapping=method.strong_view(u,rng)
        original=encoder.encode(x);again=encoder.encode(x)
        assert torch.equal(original,again)
        changed=encoder.encode(method.scaling(x,np.random.default_rng(99)))
        assert not torch.equal(original,changed)
        fw,fs=encoder.encode(weak),encoder.encode(strong)
        helper.set_determinism(42);model=head_arch.FrozenTokenTCN().cuda();initial=cpu(model.state_dict())
        model.train();a=seeded_forward(model,original,999);b=seeded_forward(model,original,999)
        assert torch.equal(a,b)
        model.eval()
        with torch.no_grad():
            raw=model(original).softmax(1).transpose(1,2).cpu().numpy()
            via,_,_=predict_features(model,original,data['乙']['labeled']['y'][:8])
        assert np.array_equal(raw,via)
        gradients=[];durations=[]
        target=torch.as_tensor(data['乙']['labeled']['y'][:8],device='cuda:0')
        for _ in range(2):
            helper.set_determinism(42);model.load_state_dict(initial);model.zero_grad(set_to_none=True)
            state=confidence_state();started=time.time();model.eval()
            with torch.no_grad():prob=model(fw).softmax(1).transpose(1,2)
            state.update(prob);aligned=method.warp_probabilities(prob,mapping)
            model.train();ll=seeded_forward(model,original,1000);ss=seeded_forward(model,fs,2000)
            lu,li,mask,_=method.unsupervised_losses(ss,aligned,state)
            loss=F.cross_entropy(ll.transpose(1,2).reshape(-1,4),target.reshape(-1),ignore_index=-100)+lu+.05*li
            loss.backward();torch.cuda.synchronize();durations.append(time.time()-started)
            gradients.append(tensor_hash([p.grad for p in model.parameters() if p.grad is not None]))
        assert gradients[0]==gradients[1]
        assert all(p.grad is None for p in encoder.model.parameters())
        assert tensor_hash(encoder.model.parameters())==encoder.initial_parameter_hash
        payload={'model_state_dict':cpu(model.state_dict()),'optimizer_state_dict':{},'scheduler_state_dict':{},'epoch':0,'global_step':0,
          'config':P,'seed':42,'encoder':encoder.info,'encoder_parameter_sha256':encoder.initial_parameter_hash,'checkpoint_role':'untrained_preflight'}
        torch.save(payload,out/'checkpoints/last.pt');shutil.copy2(out/'checkpoints/last.pt',out/'checkpoints/best_val.pt')
        model.eval();before=model(original).detach();restored=head_arch.FrozenTokenTCN().cuda().eval()
        restored.load_state_dict(torch.load(out/'checkpoints/last.pt',map_location='cuda:0',weights_only=False)['model_state_dict'])
        assert torch.equal(before,restored(original))
        record={'status':'passed','checks':checks,'encoder_repeatability_exact':True,'head_forward_matches_evaluation':True,
          'labeled_dropout_pair_exact':True,'backward_repeatability_exact':True,'weak_augmentation_changes_encoded_features':True,
          'encoder_frozen_parameter_hash_unchanged':True,'checkpoint_roundtrip_exact':True,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
          'backward_seconds':durations,'encoder':encoder.info,'data_contract':{p:v['record'] for p,v in data.items()},'environment':env}
        dump(out/'metrics.json',record);helper.write_csv(out/'metrics.csv',[{'status':'passed','peak_allocated_mib':record['peak_allocated_mib']}])
        (out/'summary.md').write_text('# KayakPhaseNet ACS GPU preflight\n\nPassed actual pretrained-encoder and head forward/backward, target alignment, frozen parameters, paired dropout and checkpoint checks. No outer test labels opened.\n')
        registry(out,'preflight','completed');say(out,record)
    except Exception:
        dump(out/'failure.json',{'status':'failed','traceback':traceback.format_exc()});(out/'summary.md').write_text('# Preflight failed\n\n'+traceback.format_exc())
        registry(out,'preflight','failed');raise

def checkpoint(out,arm,model,opt,sch,epoch,step,metric,train,val,seed,initial_hash,state,counts,weights,encoder,order_rng,label_rng,u_rng,input_hash,feature_hash,stage):
    return cpu({'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'scheduler_state_dict':sch.state_dict(),
      'epoch':epoch,'global_step':step,'metric':metric,'config':P,'seed':seed,'arm':arm,'train_people':train,'validation_person':val,
      'initial_state_sha256':initial_hash,'class_counts':counts,'class_weights':weights,'normalization':'per-window/channel mean absolute before augmentation',
      'encoder':encoder.info,'encoder_parameter_sha256':encoder.initial_parameter_hash,'encoder_frozen':True,'confidence_state':state.state_dict(),
      'paired_labeled_input_sha256':input_hash,'paired_labeled_feature_sha256':feature_hash,'july_used':False,
      'unlabeled_people':train+P['extra_unlabeled_people'] if arm=='ssl' else [],
      'extra_manifest_sha256':P['extra_unlabeled_manifest_sha256'],
      'checkpoint_role':'outer_refit' if stage=='outer_refit' else 'inner_validation_selection',
      'rng_state':{'python':random.getstate(),'numpy_global':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),
        'order':order_rng.bit_generator.state,'label':label_rng.bit_generator.state,'unlabeled':u_rng.bit_generator.state,
        'labeled_dropout_seed_rule':'fit_seed+100000+global_step','strong_dropout_seed_rule':'fit_seed+300000+global_step'}})

def fit_pair(dirs,encoder,data,train,val,epochs,histories,stage):
    assert '甲' not in train and '甲'!=val
    seed=42 if val is None else 42000+common.INCLUDED.index(val)
    helper.set_determinism(seed)
    models={a:head_arch.FrozenTokenTCN().cuda() for a in ARMS};models['ssl'].load_state_dict(models['supervised'].state_dict())
    initial=tensor_hash(models['supervised'].state_dict().values());assert initial==tensor_hash(models['ssl'].state_dict().values())
    opts={a:torch.optim.AdamW(models[a].parameters(),lr=P['learning_rate'],weight_decay=P['weight_decay']) for a in ARMS}
    schs={a:torch.optim.lr_scheduler.CosineAnnealingLR(opts[a],T_max=P['schedule_horizon_epochs']) for a in ARMS}
    states={a:confidence_state() for a in ARMS}
    u_people=train+P['extra_unlabeled_people']
    assert not set(u_people)&{'甲','戊','己'} and val not in u_people
    x=normalize(cat(data,train,'labeled','x'));y=cat(data,train,'labeled','y');u=normalize(cat(data,u_people,'unlabeled','x'))
    pool_owner=np.concatenate([np.full(len(data[p]['unlabeled']['x']),i,dtype=np.int64) for i,p in enumerate(u_people)])
    all_drawn=np.zeros(len(u),bool)
    counts,weights=helper.class_weights(y);weight=torch.tensor(weights,device='cuda:0')
    exposures=sum(data[p]['record']['full_input_windows'] for p in train)
    steps_per_epoch=math.ceil(exposures/P['batch_size'])
    order_rng=np.random.default_rng(seed+100);label_rng=np.random.default_rng(seed+200);u_rng=np.random.default_rng(seed+300)
    input_hash=hashlib.sha256();feature_hash=hashlib.sha256();step=0
    best={a:-1. for a in ARMS};best_epoch={a:0 for a in ARMS};records={};curves={a:[] for a in ARMS}
    vfeatures=encoder.encode(normalize(data[val]['validation']['x'])) if val else None
    started=time.time();peak_before=torch.cuda.max_memory_allocated()
    for epoch in range(1,epochs+1):
        remaining=exposures;orders=[]
        while remaining:
            order=order_rng.permutation(len(x))[:remaining];orders.append(order);remaining-=len(order)
        order=np.concatenate(orders);assert len(order)==exposures
        values={a:[] for a in ARMS};accepted=0;u_points=0;encoded_l=0;encoded_u=0;ramp_values=[]
        drawn=np.zeros(len(u),bool);person_draws=np.zeros(len(u_people),np.int64)
        accepted_by_class=np.zeros(4,np.int64);predicted_by_class=np.zeros(4,np.int64)
        for start in range(0,len(order),P['batch_size']):
            idx=order[start:start+P['batch_size']];xb=method.scaling(x[idx],label_rng).astype('float32')
            input_hash.update(xb.tobytes());f=encoder.encode(xb);feature_hash.update(f.cpu().numpy().tobytes());encoded_l+=len(f)
            target=torch.tensor(y[idx],device='cuda:0')
            # Paired labeled data AND dropout streams, independent trainable heads.
            for arm in ARMS:models[arm].train();opts[arm].zero_grad(set_to_none=True)
            ll={a:seeded_forward(models[a],f,seed+100000+step) for a in ARMS}
            ls={a:F.cross_entropy(ll[a].transpose(1,2).reshape(-1,4),target.reshape(-1),weight=weight,ignore_index=-100) for a in ARMS}
            if step==0:assert torch.equal(ll['supervised'],ll['ssl'])
            ls['supervised'].backward();nn.utils.clip_grad_norm_(models['supervised'].parameters(),5,error_if_nonfinite=True);opts['supervised'].step()
            ramp=method.unsupervised_weight(step,steps_per_epoch,P['warmup_epochs'],P['unsupervised_ramp_epochs']);ramp_values.append(ramp)
            if ramp>0:
                ui=u_rng.integers(len(u),size=P['unlabeled_batch_size']);weak=method.scaling(u[ui],u_rng).astype('float32')
                drawn[ui]=True;all_drawn[ui]=True;person_draws+=np.bincount(pool_owner[ui],minlength=len(u_people))
                strong,mapping=method.strong_view(u[ui],u_rng)
                fw=encoder.encode(weak);models['ssl'].eval()
                with torch.no_grad():prob=models['ssl'](fw).softmax(1).transpose(1,2)
                states['ssl'].update(prob);aligned=method.warp_probabilities(prob,mapping)
                del fw,prob
                fs=encoder.encode(strong);models['ssl'].train();sl=seeded_forward(models['ssl'],fs,seed+300000+step)
                lu,li,mask,pseudo=method.unsupervised_losses(sl,aligned,states['ssl'])
                accepted_by_class+=torch.bincount(pseudo[mask],minlength=4).cpu().numpy()
                predicted_by_class+=torch.bincount(pseudo.reshape(-1),minlength=4).cpu().numpy()
                assert (states['ssl'].thresholds()>=P['threshold_floor']).all()
                accepted+=int(mask.sum());u_points+=mask.numel();encoded_u+=2*len(ui)
                del fs,sl,aligned,mask
            else:
                lu=ls['ssl'].detach()*0.;li=lu
            loss=ls['ssl']+ramp*(P['consistency_weight']*lu+P['focal_weight']*li)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite SSL loss')
            loss.backward();nn.utils.clip_grad_norm_(models['ssl'].parameters(),5,error_if_nonfinite=True);opts['ssl'].step()
            assert all(p.grad is None for p in encoder.model.parameters())
            values['supervised'].append([float(ls['supervised'].detach()),float(ls['supervised'].detach()),0.,0.])
            values['ssl'].append([float(loss.detach()),float(ls['ssl'].detach()),float(lu.detach()),float(li.detach())])
            step+=1
            del f,ll,ls,lu,li,loss,target
        warmup_exact=''
        if epoch<=P['warmup_epochs']:
            warmup_exact=tensor_hash(models['supervised'].state_dict().values())==tensor_hash(models['ssl'].state_dict().values())
            assert warmup_exact and encoded_u==0 and u_points==0
        for arm in ARMS:
            schs[arm].step();vm={};v_loss=''
            if val:
                probs,v_loss,_=predict_features(models[arm],vfeatures,data[val]['validation']['y']);vm=common.metrics(data[val]['validation']['y'],probs.argmax(-1))
            v=np.mean(values[arm],0)
            row={'stage':stage,'inner_val':val or '', 'epoch':epoch,'global_step':step,'train_loss':float(v[0]),'supervised_loss':float(v[1]),
              'consistency_loss':float(v[2]),'focal_loss':float(v[3]),'val_loss':v_loss,'learning_rate':opts[arm].param_groups[0]['lr'],
              'train_window_exposures':exposures,'unique_labeled_windows':len(x),'unlabeled_pool_windows':len(u) if arm=='ssl' else 0,
              'unlabeled_views_encoded':encoded_u if arm=='ssl' else 0,'labeled_views_encoded_shared':encoded_l,
              'pseudo_acceptance':accepted/u_points if arm=='ssl' and u_points else 0.,'global_threshold':float(states[arm].global_threshold),
              'unlabeled_points_considered':u_points if arm=='ssl' else 0,'unlabeled_points_accepted':accepted if arm=='ssl' else 0,
              'unsupervised_weight_mean':float(np.mean(ramp_values)) if arm=='ssl' else 0.,
              'unsupervised_weight_min':min(ramp_values) if arm=='ssl' else 0.,'unsupervised_weight_max':max(ramp_values) if arm=='ssl' else 0.,
              'warmup_pair_exact':warmup_exact,
              'unlabeled_unique_sampled_windows':int(drawn.sum()) if arm=='ssl' else 0,
              **{'unlabeled_draws_'+p:int(person_draws[i]) if arm=='ssl' else 0 for i,p in enumerate(u_people)},
              **{'pseudo_accepted_'+common.NAMES[c]:int(accepted_by_class[c]) if arm=='ssl' else 0 for c in range(4)},
              **{'pseudo_predicted_'+common.NAMES[c]:int(predicted_by_class[c]) if arm=='ssl' else 0 for c in range(4)},
              **{'threshold_'+common.NAMES[c]:float(t) for c,t in enumerate(states[arm].thresholds())},
              **{'val_'+k:vm.get(k,'') for k in ['accuracy','balanced_accuracy','macro_f1','micro_f1','weighted_f1','precision','recall']}}
            histories[arm].append(row);curves[arm].append(row)
            helper.write_csv(dirs[arm]/'metrics.csv',histories[arm]);helper.write_csv(dirs[arm]/'figures/data/training_curve.csv',histories[arm])
            payload=checkpoint(dirs[arm],arm,models[arm],opts[arm],schs[arm],epoch,step,vm,train,val,seed,initial,states[arm],counts,weights,encoder,
                               order_rng,label_rng,u_rng,input_hash.hexdigest(),feature_hash.hexdigest(),stage)
            stem='outer' if val is None else 'inner_'+{'乙':'p02','丙':'p03','丁':'p04'}[val]
            last=dirs[arm]/'checkpoints'/(('last.pt') if val is None else stem+'_last.pt')
            torch.save(payload,last)
            improved=val is None or vm['macro_f1']>best[arm]+1e-12
            if improved:
                best[arm]=vm.get('macro_f1',0.);best_epoch[arm]=epoch
                torch.save(payload,dirs[arm]/'checkpoints'/(stem+'_best.pt'))
            say(dirs[arm],{'arm':arm,**row})
        if epoch==1 or epoch%5==0:
            say(None,{'event':'paired_fit_progress','stage':stage,'val':val,'epoch':epoch,'epochs':epochs,'steps':step,
              'elapsed_seconds':time.time()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20})
    for arm in ARMS:
        stem='outer' if val is None else 'inner_'+{'乙':'p02','丙':'p03','丁':'p04'}[val]
        records[arm]={'train_people':train,'validation_person':val,'epochs_ran':epochs,'steps':step,'best_epoch':best_epoch[arm],
          'best_macro_f1':best[arm],'initial_state_sha256':initial,'paired_labeled_input_sha256':input_hash.hexdigest(),
          'paired_labeled_feature_sha256':feature_hash.hexdigest(),'class_counts':counts.tolist(),'class_weights':weights.tolist(),
          'exposures_per_epoch':exposures,'unique_labeled_windows':len(x),'source_unlabeled_windows':len(u),
          'unlabeled_people':u_people if arm=='ssl' else [],'unlabeled_sampling':'uniform_window_with_replacement',
          'unlabeled_pool_counts':{p:len(data[p]['unlabeled']['x']) for p in u_people},
          'unlabeled_total_unique_sampled':int(all_drawn.sum()) if arm=='ssl' else 0,
          'checkpoint':str(dirs[arm]/'checkpoints'/(stem+'_best.pt')),
          'last_checkpoint':str(dirs[arm]/'checkpoints'/('last.pt' if val is None else stem+'_last.pt')),
          'paired_fit_wall_seconds':time.time()-started,'curves':curves[arm],'july_used':False}
    del opts,schs,vfeatures;gc.collect();torch.cuda.empty_cache()
    return models,records

def evaluate(out,arm,model,features,test,inner,refit,encoder):
    probabilities,loss,emb=predict_features(model,features,test['y'],True);predicted=probabilities.argmax(-1)
    point=common.metrics(test['y'],predicted);sample_ids=test['start'][:,None]+np.arange(400)
    assert np.unique(test['t']).size==test['t'].size
    np.savez_compressed(out/'predictions/test_predictions.npz',y_true=test['y'],y_pred=predicted,probabilities=probabilities,
      labels=test['y'],predictions=predicted,timestamps_ms=test['t'],timestamp_ms=test['t'],window_start=test['start'],sample_ids=sample_ids,athlete_id=np.array('甲'))
    valid=test['y']>=0
    helper.write_csv(out/'predictions/test_predictions.csv',[{'sample_id':int(sample_ids[w,j]),'subject_id':'甲','window_index':w,
       'timestamp_ms':float(test['t'][w,j]),'ground_truth':int(test['y'][w,j]+1),'prediction':int(predicted[w,j]+1),
       'probability':float(probabilities[w,j].max()),**{'prob_'+common.NAMES[c]:float(probabilities[w,j,c]) for c in range(4)},
       'split':'outer_test','checkpoint':str(out/'checkpoints/last.pt'),'run_id':out.name} for w,j in zip(*np.where(valid))])
    np.savez_compressed(out/'artifacts/test_embeddings.npz',embeddings=emb[valid],labels=test['y'][valid],sample_ids=sample_ids[valid],timestamps_ms=test['t'][valid])
    helper.write_csv(out/'figures/data/confusion_matrix.csv',[{'true_class':common.NAMES[i],**dict(zip(common.NAMES,row))} for i,row in enumerate(point['confusion_matrix'])])
    dump(out/'figures/data/per_class_metrics.json',point['per_class'])
    temporal=common.module(TEMPORAL,'kayak_acs_temporal_eval').evaluate(test['y'],predicted,test['t'])
    dump(out/'artifacts/temporal_metrics.json',temporal)
    restored=head_arch.FrozenTokenTCN().cuda().eval()
    payload=torch.load(out/'checkpoints/last.pt',map_location='cuda:0',weights_only=False);restored.load_state_dict(payload['model_state_dict'])
    p2,_,_=predict_features(restored,features,test['y']);assert np.array_equal(probabilities,p2)
    record={'status':'completed','run_id':out.name,'arm':arm,'seed':42,'test_person':'甲','dataset':P['dataset'],'protocol':P['protocol_version'],
      'label_fraction':P['label_fraction'],'july_used':False,'outer_refit_epochs':refit['epochs_ran'],'optimizer_steps':refit['steps'],
      'metrics':point,**point,'temporal':temporal,'test_loss':loss,'checkpoint':str(out/'checkpoints/last.pt'),'evaluation_weights':'model_state_dict',
      'checkpoint_roundtrip_exact':True,'encoder':encoder.info,'encoder_parameter_sha256':encoder.initial_parameter_hash,
      'trainable_parameters':P['head_parameters'],'frozen_parameters':P['encoder_parameters'],'inner':inner,'refit':refit,
      'selected_mean_inner_macro_f1':float(np.mean([r['curves'][refit['epochs_ran']-1]['val_macro_f1'] for r in inner])),
      'peak_gpu_memory_mib_paired_process':torch.cuda.max_memory_allocated()/2**20,'shared_labeled_encoding':True}
    dump(out/'metrics.json',record)
    (out/'summary.md').write_text(f'# {out.name}\n\nStatus: completed.\n\n- KayakPhaseNet frozen SLIP + unchanged TCN; arm={arm}; August only.\n- Liu held out; Chen/Hu/Li source-only inner validation; 25% visible labels; seed42.\n- Refit: {refit["epochs_ran"]} epochs, {refit["steps"]} updates, paired input/order/dropout; AdamW 1e-3/1e-4.\n- Macro-F1: {point["macro_f1"]:.8f}; Balanced Accuracy: {point["balanced_accuracy"]:.8f}; F1@25: {temporal["segmental"]["f1_at_25"]["f1"]:.6f}.\n- Final: checkpoints/last.pt, current head weights; frozen encoder external path/SHA in checkpoint. best_val.pt is source-inner best, not final three-person model.\n- Warmup2 epochs, ramp3 epochs, confidence floor0.9, threshold EMA0.99; fixed total7 epochs; SSL adds Wang/Xu August activity windows (186 windows, 376 unique seconds).\n- Full optimizer/scheduler/RNG/threshold state retained. Checkpoint prediction reload exact.\n- Single-fold pilot; fixed budget and both final fits frozen before current outer scoring. Historical Liu results previously seen.\n')
    registry(out,arm,'completed',record);say(out,{'event':'outer_complete','arm':arm,'macro_f1':point['macro_f1'],'f1_at_25':temporal['segmental']['f1_at_25']['f1']})
    del restored,payload;gc.collect();torch.cuda.empty_cache();return record

def train(output,rows,data):
    output.mkdir(parents=True,exist_ok=False);dirs={};histories={a:[] for a in ARMS};inner={a:[] for a in ARMS}
    try:
        for arm in ARMS:
            dirs[arm]=ROOT/'runs'/(P['run_prefix']+'_'+arm+'_liu_seed42');snapshot(dirs[arm],arm);registry(dirs[arm],arm,'running')
            dump(dirs[arm]/'artifacts/data_contract.json',{p:v['record'] for p,v in data.items()})
            dump(dirs[arm]/'artifacts/data_manifest.json',common.manifest())
            shutil.copy2(ROOT/P['extra_unlabeled_manifest'],dirs[arm]/'artifacts/extra_unlabeled_manifest.json')
        encoder=FrozenEncoder();dump(output/'encoder.json',dict(encoder.info,parameter_sha256=encoder.initial_parameter_hash))
        for arm in ARMS:dump(dirs[arm]/'artifacts/encoder_reference.json',dict(encoder.info,parameter_sha256=encoder.initial_parameter_hash))
        for val in P['source_people']:
            people=[p for p in P['source_people'] if p!=val]
            models,rec=fit_pair(dirs,encoder,data,people,val,P['max_inner_epochs'],histories,'inner')
            for arm in ARMS:
                inner[arm].append(rec[arm]);dump(dirs[arm]/'artifacts/inner_results.json',inner[arm])
            del models;gc.collect();torch.cuda.empty_cache()
        for i,val in enumerate(P['source_people']):
            a,b=(inner[arm][i] for arm in ARMS)
            for key in ['initial_state_sha256','paired_labeled_input_sha256','paired_labeled_feature_sha256','steps','exposures_per_epoch','train_people']:
                assert a[key]==b[key],key
        prior=ROOT/P['prior_budget_source'];previous=json.loads(prior.read_text())
        assert common.sha(prior)==P['prior_budget_source_sha256']
        epoch=P['final_refit_epochs'];assert epoch==previous['common_refit_epochs']==7
        frozen={'frozen_at':now(),'common_refit_epochs':epoch,'selection_rule':P['selection_rule'],
          'budget_source':str(prior),'budget_source_sha256':common.sha(prior),'inner':inner,
          'inner_role':'fixed_budget_diagnostic_not_epoch_or_hyperparameter_search',
          'historical_liu_results_seen':True,'current_outer_test_labels_accessed':False,'july_used':False}
        dump(output/'model_selection_frozen_before_test.json',frozen)
        for arm in ARMS:
            best=max(inner[arm],key=lambda r:r['best_macro_f1']);shutil.copy2(best['checkpoint'],dirs[arm]/'checkpoints/best_val.pt')
            dump(dirs[arm]/'artifacts/selection.json',frozen)
        say(None,{'event':'fixed_budget_validation_frozen','common_refit_epochs':epoch,'warmup_epochs':P['warmup_epochs'],'ramp_epochs':P['unsupervised_ramp_epochs']})
        models,refit=fit_pair(dirs,encoder,data,P['source_people'],None,epoch,histories,'outer_refit')
        assert refit['supervised']['steps']==refit['ssl']['steps']
        final_freeze={'frozen_at':now(),'source_selection_sha256':common.sha(output/'model_selection_frozen_before_test.json'),
           'checkpoints':{a:{'path':str(dirs[a]/'checkpoints/last.pt'),'sha256':common.sha(dirs[a]/'checkpoints/last.pt')} for a in ARMS},
           'encoder_parameters_unchanged':tensor_hash(encoder.model.parameters())==encoder.initial_parameter_hash,'outer_test_labels_accessed':False}
        assert final_freeze['encoder_parameters_unchanged'];dump(output/'both_final_models_frozen_before_test.json',final_freeze)
        # First outer label inspection in this experiment occurs HERE, after all model choices and both refits.
        test=common.data_for(rows['甲'],'eval',features=False);features=encoder.encode(normalize(test['x']))
        dump(output/'outer_access.json',{'accessed_at':now(),'final_freeze_sha256':common.sha(output/'both_final_models_frozen_before_test.json'),
          'test_points':int((test['y']>=0).sum()),'test_windows':len(test['x']),'features_sha256':hashlib.sha256(features.cpu().numpy().tobytes()).hexdigest()})
        results={arm:evaluate(dirs[arm],arm,models[arm],features,test,inner[arm],refit[arm],encoder) for arm in ARMS}
        comparison=[{'run_id':r['run_id'],'arm':arm,'dataset':P['dataset'],'protocol':P['protocol_version'],'seed':42,'test_person':'甲','july_used':False,
          'label_fraction':.25,'refit_epochs':r['outer_refit_epochs'],'updates':r['optimizer_steps'],'macro_f1':r['macro_f1'],'balanced_accuracy':r['balanced_accuracy'],
          'accuracy':r['accuracy'],'f1_at_25':r['temporal']['segmental']['f1_at_25']['f1'],'checkpoint':r['checkpoint']} for arm,r in results.items()]
        helper.write_csv(output/'comparison.csv',comparison)
        summary={'status':'completed','protocol':P,'runs':{a:dirs[a].name for a in ARMS},'comparison':comparison,
          'macro_f1_delta':results['ssl']['macro_f1']-results['supervised']['macro_f1'],
          'f1_at_25_delta':results['ssl']['temporal']['segmental']['f1_at_25']['f1']-results['supervised']['temporal']['segmental']['f1_at_25']['f1'],
          'source_selection_frozen_before_current_test':True,'both_refits_frozen_before_test':True,'july_used':False}
        dump(output/'summary.json',summary);say(None,{'event':'paired_pilot_complete',**{k:summary[k] for k in ['macro_f1_delta','f1_at_25_delta']}})
    except BaseException as exc:
        status='interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed'
        err={'status':status,'error':str(exc),'traceback':traceback.format_exc(),'time':now()};dump(output/'failure.json',err)
        for arm,out in dirs.items():
            if out.exists() and not (out/'metrics.json').exists():
                dump(out/'failure.json',err);(out/'summary.md').write_text('# '+status+'\n\n'+err['traceback']);registry(out,arm,status)
        raise

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--action',choices=['preflight','train'],required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();assert P['status']=='frozen_before_results' and not P['july_used']
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(P['gpu_allocator_limit_mib']*2**20/torch.cuda.get_device_properties(0).total_memory)
    helper.set_determinism(42);assert common.sha(common.MANIFEST)==P['manifest_sha256']
    manifest=common.manifest();rows={r['athlete_id']:r for r in manifest['sessions']}
    assert list(rows)==P['included_people'] and P['source_people']==[p for p in common.INCLUDED if p!='甲']
    data={p:source_data(rows[p]) for p in P['source_people']}
    extra,extra_manifest=extra_data.load(P['extra_unlabeled_manifest_sha256']);data.update(extra)
    assert set(extra)==set(P['extra_unlabeled_people'])
    assert sum(len(v['unlabeled']['x']) for v in extra.values())==P['extra_pool_train_windows']
    if args.action=='preflight':preflight(args.output,data,rows)
    else:train(args.output,rows,data)
if __name__=='__main__':main()
