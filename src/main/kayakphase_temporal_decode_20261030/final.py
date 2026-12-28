"""Single fixed source-selected probability correction on three frozen models.

No neural fitting/inference. Liu had been evaluated historically; this script
records a re-evaluation, not a fresh blind test. Its state is frozen before any
current input prediction/label array is opened.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import csv,datetime,fcntl,hashlib,importlib.util,json,platform,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import scipy,sklearn,torch,yaml
ROOT=Path('/mnt/kayak-lab/SLIP/kayak'); HERE=Path(__file__).resolve().parent
PROTOCOL=ROOT/'configs/kayakphase_temporal_decode_20261030/final_protocol.yaml'
EXP=ROOT/'experiments/kayakphase_temporal_decode/20261030_final'
SOURCE_EXP=ROOT/'experiments/kayakphase_temporal_decode/20261030_source_only'

def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def mod(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def cmd(args):return subprocess.run(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True).stdout.strip()
def rows_csv(path,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--source-audit',required=True,type=Path);args=ap.parse_args()
    P=yaml.safe_load(PROTOCOL.read_text());selection=ROOT/P['source_selection']
    assert sha(selection)==P['source_selection_sha256']
    S=json.loads(selection.read_text());assert S['eligible_for_outer'] and S['selected_candidate']==P['candidate']
    audit=json.loads(args.source_audit.read_text())
    assert audit.get('status')=='passed', 'Independent source audit must pass first.'
    assert audit['selection_sha256']==P['source_selection_sha256']
    assert not EXP.exists();EXP.mkdir(parents=True)
    source_run=ROOT/'runs'/P['source_run_id']
    M=mod(HERE/'method.py','fixed_prior_method')
    C=mod(ROOT/'src/main/common_four_deterministic/common_four.py','fixed_prior_common')
    T=mod(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py','fixed_prior_temporal')
    source_stats=json.loads((source_run/'artifacts/fold_statistics.json').read_text())
    people=[]; stats_inputs=[]
    for slug in ['p02','p03','p04']:
        record=source_stats['people'][slug];path=Path(record['coverage_path'])
        assert sha(path)==record['coverage_sha256']
        with np.load(path) as z:
            counts,tr,ranges=M.sufficient_statistics(z['labels'],z['timestamp_ms'],z['indices'],z['continuous_segment_id'])
            assert np.array_equal(counts,record['class_counts']) and np.array_equal(tr,record['transition_counts'])
        people.append(dict(class_counts=counts.tolist(),transition_counts=tr.tolist()));stats_inputs.append(path)
    stats=M.combine_statistics(people);stats['training_people']=P['prior_people'];stats['training_slugs']=['p02','p03','p04']
    files=[Path(__file__).resolve(),HERE/'method.py',PROTOCOL,Path(C.__file__),Path(T.__file__),selection,
           SOURCE_EXP/'source_protocol_frozen.json',args.source_audit,source_run/'artifacts/fold_statistics.json']+stats_inputs
    inputs={}
    for seed in P['confirmation_seeds']:
        input_run=ROOT/'runs'/(P['input_run_prefix']+str(seed));run=ROOT/'runs'/(P['run_prefix']+str(seed))
        assert not run.exists()
        ck=input_run/P['input_checkpoint'];pred=input_run/P['input_prediction']
        inputs[str(seed)]=dict(input_run_id=input_run.name,checkpoint=str(ck),checkpoint_sha256=sha(ck),
                              prediction_path=str(pred),prediction_sha256=sha(pred))
        files.extend([ck,pred,input_run/'config.yaml'])
    all_hashes={str(p):sha(p) for p in files}
    freeze=dict(frozen_at=now(),protocol=P,selected_candidate=P['candidate'],all_source_statistics=stats,
                inputs=inputs,files=all_hashes,source_selection_sha256=sha(selection),source_audit_sha256=sha(args.source_audit),
                historical_outer_seen=True,current_outer_arrays_opened=False,training_updates=0)
    dump(EXP/'final_frozen_before_outer.json',freeze)
    freeze_sha=sha(EXP/'final_frozen_before_outer.json')
    env=dict(timestamp=now(),python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
             sklearn=sklearn.__version__,torch=torch.__version__,cuda_build=torch.version.cuda,
             gpu_load_check=cmd(['nvidia-smi','--query-gpu=index,name,memory.used,memory.free,utilization.gpu','--format=csv,noheader']),
             compute_device='cpu',precision=P['precision'],determinism=P['determinism'],neural_forward=False,training=False)
    git=cmd(['git','status','--short','--branch'])+'\n'+cmd(['git','rev-parse','HEAD'])
    # Preserve exact final code/config and shared freeze independently for each seed.
    for seed in P['confirmation_seeds']:
        run=ROOT/'runs'/(P['run_prefix']+str(seed));run.mkdir(parents=True)
        for d in ['checkpoints','figures/data','predictions','artifacts/code_snapshot']:(run/d).mkdir(parents=True)
        shutil.copy2(PROTOCOL,run/'config.yaml');dump(run/'environment.txt',env)
        (run/'git_commit.txt').write_text(git+'\n')
        (run/'command.txt').write_text('OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= /mnt/kayak-lab/conda_envs/kayak/bin/python '+str(Path(__file__).resolve())+' --source-audit '+str(args.source_audit)+'\n')
        shutil.copy2(EXP/'final_frozen_before_outer.json',run/'artifacts/final_frozen_before_outer.json')
        for p in files:
            if p.suffix in ('.py','.yaml'):
                dst=run/'artifacts/code_snapshot'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
        dump(run/'artifacts/all_source_statistics.json',stats)
        state=dict(role='fixed_source_selected_probability_postprocessor_not_new_neural_model',model_state_dict={},optimizer_state_dict={},scheduler_state_dict={},
            epoch=0,global_step=0,seed=seed,config=P,selected_candidate=P['candidate'],source_metric=S['mean_macro_f1'],
            statistics=stats,source_selection_sha256=sha(selection),freeze_sha256=freeze_sha,base_model=inputs[str(seed)])
        torch.save(state,run/'checkpoints/best_val.pt');torch.save(state,run/'checkpoints/last.pt')
    dump(EXP/'outer_access.json',dict(accessed_at=now(),freeze_sha256=freeze_sha,inputs=list(inputs),
                                    historical_outer_seen=True,reason='First array opening in this fixed postprocessing experiment follows this record.'))
    results=[]
    for seed in P['confirmation_seeds']:
        inp=inputs[str(seed)];run=ROOT/'runs'/(P['run_prefix']+str(seed))
        assert sha(inp['prediction_path'])==inp['prediction_sha256']
        with np.load(inp['prediction_path']) as z:d={k:z[k] for k in z.files}
        ids=d['start'][:,None]+np.arange(400)[None,:]
        assert np.array_equal(d['probabilities'].argmax(axis=-1),d['predictions'])
        begin=time.perf_counter();pred,prob,ranges=M.decode(d['probabilities'],d['timestamp_ms'],ids,P['candidate'],stats)
        elapsed=time.perf_counter()-begin;pred=pred.reshape(d['labels'].shape);prob=prob.reshape(d['probabilities'].shape)
        # Repeated numerical decoding checks determinism without another model forward.
        repeated=M.decode(d['probabilities'],d['timestamp_ms'],ids,P['candidate'],stats)
        assert np.array_equal(pred.reshape(-1),repeated[0]) and np.array_equal(prob.reshape(-1,4),repeated[1])
        point=C.metrics(d['labels'],pred);temporal=T.evaluate(d['labels'],pred,d['timestamp_ms'])
        base=C.metrics(d['labels'],d['predictions']);base_temporal=T.evaluate(d['labels'],d['predictions'],d['timestamp_ms'])
        path=run/'predictions/test_predictions.npz';ck=str(run/'checkpoints/last.pt')
        np.savez_compressed(path,labels=d['labels'],predictions=pred,probabilities=prob,
            original_predictions=d['predictions'],original_probabilities=d['probabilities'],timestamp_ms=d['timestamp_ms'],start=d['start'],
            sample_ids=ids,subject_id=np.array('甲'),split=np.array('outer_re_evaluation'),run_id=np.array(run.name),
            checkpoint=np.array(ck),base_checkpoint=np.array(inp['checkpoint']))
        with (run/'predictions/test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['sample_id','subject_id','ground_truth','prediction','original_prediction','timestamp_ms','split','checkpoint','base_checkpoint','run_id']+[f'p{k}' for k in range(4)]+[f'original_p{k}' for k in range(4)])
            for sid,yy,pp,bp,tt,p,bprob in zip(ids.reshape(-1),d['labels'].reshape(-1),pred.reshape(-1),d['predictions'].reshape(-1),d['timestamp_ms'].reshape(-1),prob.reshape(-1,4),d['probabilities'].reshape(-1,4)):
                w.writerow([int(sid),'甲',int(yy),int(pp),int(bp),float(tt),'outer_re_evaluation',ck,inp['checkpoint'],run.name]+p.tolist()+bprob.tolist())
        result=dict(seed=seed,run_id=run.name,input_run_id=inp['input_run_id'],point=point,temporal=temporal,
                    baseline_point=base,baseline_temporal=base_temporal,elapsed_decode_seconds=elapsed,checkpoint=ck,
                    base_checkpoint=inp['checkpoint'],base_checkpoint_sha256=inp['checkpoint_sha256'],
                    delta_macro_f1=point['macro_f1']-base['macro_f1'],selected_candidate=P['candidate'],
                    all_source_statistics=stats,freeze_sha256=freeze_sha,source_selection_sha256=sha(selection),
                    prediction_sha256=sha(path),training_epochs=0,training_steps=0,neural_forward=False,
                    sequence_ranges=ranges,repeated_decode_exact=True,status='completed')
        dump(run/'metrics.json',result);dump(run/'artifacts/temporal_metrics.json',temporal);dump(run/'artifacts/per_class_metrics.json',point['per_class'])
        rows_csv(run/'metrics.csv',[dict(seed=seed,epoch=0,global_step=0,role=role,macro_f1=m['macro_f1'],accuracy=m['accuracy'],
                                       weighted_f1=m['weighted_f1'],elapsed_decode_seconds=elapsed if role=='logprior03' else 0.0)
                                   for role,m in [('original',base),('logprior03',point)]])
        rows_csv(run/'figures/data/confusion_matrix.csv',[dict(true_class=i,**{'pred_'+str(k):int(v) for k,v in enumerate(row)}) for i,row in enumerate(point['confusion_matrix'])])
        rows_csv(run/'figures/data/comparison.csv',[dict(method=role,macro_f1=m['macro_f1'],accuracy=m['accuracy'],segment_f1_at_25=t['segmental']['f1_at_25']['f1']) for role,m,t in [('original',base,base_temporal),('logprior03',point,temporal)]])
        (run/'train.log').write_text(now()+' No training/model forward. Fixed source-selected probability correction. Seed '+str(seed)+'; original_macro_f1='+str(base['macro_f1'])+'; corrected_macro_f1='+str(point['macro_f1'])+'; repeated_decode_exact=true\n')
        (run/'summary.md').write_text('# Fixed probability correction, seed '+str(seed)+'\n\nNo new training or neural inference. Original KayakPhaseNet checkpoint and all probabilities are retained. Source-selected logprior03 uses only Chen/Hu/Li training-label proportions, weight0.3. Liu was seen in earlier experiments; this is not a new blind test.\n\nOriginal Macro-F1 %.9f; corrected %.9f; delta %+.9f. No new training epochs or updates; saved best_val/last checkpoints contain postprocessor state and immutable base-weight references. Full pointwise, segmental and per-class metrics retained.\n\nNo anomaly; this single-person, three-seed result is an engineering postprocessing comparison, not evidence of a semi-supervised contribution. No additional candidate testing is authorized by this result.\n'%(base['macro_f1'],point['macro_f1'],result['delta_macro_f1']))
        registry=ROOT/'experiments/experiment_registry.csv'
        with registry.open('a+',newline='',encoding='utf-8') as f:
            fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);fields=next(csv.reader(f));f.seek(0,2)
            row=dict(run_id=run.name,date=now()[:10],experiment='TEMPORAL_FIXED_PRIOR_FINAL',dataset='kayak_phase_v2_four_20260912',model='original_KayakPhaseNet_plus_logprior03',seed=seed,
                git_commit='unborn_master_dirty',status='completed',best_val_metric=S['mean_macro_f1'],test_metric=point['macro_f1'],checkpoint=ck,notes='No new training; fixed source-selected prior correction; historical outer seen; base '+inp['input_run_id'])
            csv.DictWriter(f,fieldnames=fields).writerow(row);f.flush();fcntl.flock(f,fcntl.LOCK_UN)
        results.append(result);print(json.dumps(dict(seed=seed,macro_f1=point['macro_f1'],original_macro_f1=base['macro_f1'],delta=result['delta_macro_f1']),ensure_ascii=False),flush=True)
    assert all(sha(p)==h for p,h in all_hashes.items())
    rows=[dict(seed=r['seed'],run_id=r['run_id'],input_run_id=r['input_run_id'],macro_f1=r['point']['macro_f1'],baseline_macro_f1=r['baseline_point']['macro_f1'],delta_macro_f1=r['delta_macro_f1'],
        accuracy=r['point']['accuracy'],baseline_accuracy=r['baseline_point']['accuracy'],segment_f1_at_25=r['temporal']['segmental']['f1_at_25']['f1'],
        baseline_segment_f1_at_25=r['baseline_temporal']['segmental']['f1_at_25']['f1'],elapsed_decode_seconds=r['elapsed_decode_seconds']) for r in results]
    rows_csv(EXP/'aggregate_results.csv',rows)
    aggregate={key:dict(mean=float(np.mean([r[key] for r in rows])),sample_std=float(np.std([r[key] for r in rows],ddof=1))) for key in ['macro_f1','baseline_macro_f1','delta_macro_f1','accuracy','baseline_accuracy','segment_f1_at_25','baseline_segment_f1_at_25','elapsed_decode_seconds']}
    dump(EXP/'summary.json',dict(status='completed',completed_at=now(),protocol=P,results=results,aggregate=aggregate,
        all_source_statistics=stats,source_selection_sha256=sha(selection),final_freeze_sha256=freeze_sha,
        source_audit_sha256=sha(args.source_audit),all_frozen_hashes_unchanged=True,historical_outer_seen=True,no_new_training=True))

if __name__=='__main__':main()
