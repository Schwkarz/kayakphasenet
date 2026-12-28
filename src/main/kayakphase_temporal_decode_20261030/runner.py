"""Source-only preregistered temporal decoding; never opens outer-person arrays."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import csv, datetime, fcntl, hashlib, importlib.util, json, platform, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import scipy, sklearn, torch, yaml

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
HERE = Path(__file__).resolve().parent
PROTOCOL = ROOT/'configs/kayakphase_temporal_decode_20261030/protocol.yaml'
EXP = ROOT/'experiments/kayakphase_temporal_decode/20261030_source_only'

def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def mod(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m; spec.loader.exec_module(m); return m
def command(args): return subprocess.run(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True).stdout.strip()
def rows_csv(path,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    P=yaml.safe_load(PROTOCOL.read_text()); run=ROOT/'runs'/P['run_id']
    assert not run.exists() and not EXP.exists(), 'Unique experiment only; no overwrite.'
    run.mkdir(parents=True); EXP.mkdir(parents=True)
    for d in ['checkpoints','figures/data','predictions','artifacts/code_snapshot']:(run/d).mkdir(parents=True)
    shutil.copy2(PROTOCOL,run/'config.yaml')
    (run/'command.txt').write_text('OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= /mnt/kayak-lab/conda_envs/kayak/bin/python '+str(Path(__file__).resolve())+'\n')
    git=command(['git','status','--short','--branch'])+'\n'+command(['git','rev-parse','HEAD'])
    (run/'git_commit.txt').write_text(git+'\n')
    env=dict(timestamp=now(),python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
             sklearn=sklearn.__version__,torch=torch.__version__,cuda_build=torch.version.cuda,
             gpu_preflight=command(['nvidia-smi','--query-gpu=index,name,memory.used,memory.free,utilization.gpu','--format=csv,noheader']),
             compute_device='cpu',reason=P['device_reason'],precision=P['precision'],determinism=P['determinism'])
    dump(run/'environment.txt',env)
    log=(run/'train.log').open('w')
    def note(s):
        line=now()+' '+s; print(line,flush=True);log.write(line+'\n');log.flush()
    C=mod(ROOT/'src/main/common_four_deterministic/common_four.py','temporal_source_common')
    T=mod(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py','temporal_source_metrics')
    M=mod(HERE/'method.py','temporal_source_method')
    manifest_path=C.MANIFEST; manifest=json.loads(manifest_path.read_text())
    source_rows={r['slug']:r for r in manifest['sessions'] if r['athlete_id'] in P['source_people']}
    assert sorted(source_rows)==sorted(P['source_slugs']) and all(r['athlete_id']!='甲' for r in source_rows.values())
    original=ROOT/'runs'/P['source_run_id']
    files=[PROTOCOL,HERE/'runner.py',HERE/'method.py',HERE/'README.md',
           ROOT/'scripts/plot/plot_kayakphase_temporal_decode_20261030.py',
           Path(C.__file__),Path(T.__file__),manifest_path,original/'config.yaml']
    for slug,row in source_rows.items():
        p=Path(row['aligned_npz']);assert sha(p)==row['aligned_npz_sha256'];files.append(p)
        files.extend([original/'predictions'/('inner_'+slug+'_best.npz'),original/'checkpoints'/('inner_'+slug+'_best.pt')])
    hashes={str(p):sha(p) for p in files}
    for p in files:
        if p.suffix in ('.py','.yaml','.md'):
            dst=run/'artifacts/code_snapshot'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    freeze=dict(frozen_at=now(),protocol=P,files=hashes,source_only=True,outer_arrays_accessed=False,
                historical_outer_access_acknowledged=P['history'],candidate_count=10,
                timing='Written before loading any source prediction arrays or computing candidate scores.')
    dump(EXP/'source_protocol_frozen.json',freeze);shutil.copy2(EXP/'source_protocol_frozen.json',run/'artifacts/source_protocol_frozen.json')
    dump(run/'artifacts/preflight.json',M.self_test())
    note('Frozen fixed10 candidates; no neural forward or training; no outer arrays access.')
    started=time.monotonic()
    people_statistics={}; data={}; fold_statistics={}
    for slug,row in source_rows.items():
        # common.load_raw implements the frozen original training-window rules.
        w=C.load_raw(row,200)
        ids=np.unique((w['start'][:,None]+np.arange(400)[None,:]).reshape(-1))
        with np.load(row['aligned_npz']) as z:
            y=np.where(z['valid_supervision']&(z['phase_id']>0),z['phase_id']-1,-100)[ids]
            t=z['timestamp_ms'][ids]; seg=z['continuous_segment_id'][ids]
        counts,transitions,ranges=M.sufficient_statistics(y,t,ids,seg)
        coverage=run/'artifacts'/('training_coverage_'+slug+'.npz')
        np.savez_compressed(coverage,indices=ids,labels=y,timestamp_ms=t,continuous_segment_id=seg,training_window_start=w['start'])
        people_statistics[slug]=dict(subject_id=row['athlete_id'],class_counts=counts.tolist(),transition_counts=transitions.tolist(),
            covered_samples=len(ids),valid_samples=int((y>=0).sum()),training_windows=len(w['start']),ranges=ranges,
            source_raw_path=row['aligned_npz'],source_raw_sha256=sha(row['aligned_npz']),
            coverage_path=str(coverage),coverage_sha256=sha(coverage),
            covered_indices_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())
        path=original/'predictions'/('inner_'+slug+'_best.npz')
        with np.load(path) as z:data[slug]={k:z[k] for k in z.files}
        assert np.array_equal(data[slug]['predictions'],data[slug]['probabilities'].argmax(axis=-1))
    for slug in P['source_slugs']:
        others=[s for s in P['source_slugs'] if s!=slug]
        stats=M.combine_statistics([people_statistics[s] for s in others])
        stats.update(validation_slug=slug,training_slugs=others,training_people=[source_rows[s]['athlete_id'] for s in others])
        fold_statistics[slug]=stats
    dump(run/'artifacts/fold_statistics.json',dict(people=people_statistics,folds=fold_statistics))
    results=[]; metric_rows=[]
    for candidate in P['candidates']:
        result=dict(candidate=candidate,folds={})
        for slug in P['source_slugs']:
            d=data[slug]; ids=d['start'][:,None]+np.arange(400)[None,:]
            pred,emission,ranges=M.decode(d['probabilities'],d['timestamp_ms'],ids,candidate,fold_statistics[slug])
            pred=pred.reshape(d['labels'].shape);emission=emission.reshape(d['probabilities'].shape)
            point=C.metrics(d['labels'],pred); temporal=T.evaluate(d['labels'],pred,d['timestamp_ms'])
            path=run/'predictions'/(candidate['id']+'_'+slug+'.npz')
            checkpoint=str(original/'checkpoints'/('inner_'+slug+'_best.pt'))
            sample_ids=np.array([slug+':'+str(i) for i in ids.reshape(-1)]).reshape(ids.shape)
            np.savez_compressed(path,labels=d['labels'],predictions=pred,probabilities=d['probabilities'],emission_probabilities=emission,
                timestamp_ms=d['timestamp_ms'],start=d['start'],sample_index=ids,sample_id=sample_ids,
                subject_id=np.array(source_rows[slug]['athlete_id']),split=np.array('source_validation'),
                checkpoint=np.array(checkpoint),run_id=np.array(P['run_id']),candidate=np.array(candidate['id']),
                probability_semantics=np.array('original probabilities; emission_probabilities are decoder emissions, not Viterbi state marginals'))
            # Compact flat per-point CSV provides all required identifiers and four original/emission class values.
            csv_path=path.with_suffix('.csv')
            with csv_path.open('w',newline='',encoding='utf-8') as f:
                writer=csv.writer(f);writer.writerow(['sample_id','subject_id','ground_truth','prediction','timestamp_ms','split','checkpoint','run_id']+[f'p{k}' for k in range(4)]+[f'emission_p{k}' for k in range(4)])
                for sid,yy,pp,tt,prob,emit in zip(sample_ids.reshape(-1),d['labels'].reshape(-1),pred.reshape(-1),d['timestamp_ms'].reshape(-1),d['probabilities'].reshape(-1,4),emission.reshape(-1,4)):
                    writer.writerow([sid,source_rows[slug]['athlete_id'],int(yy),int(pp),float(tt),'source_validation',checkpoint,P['run_id']]+prob.tolist()+emit.tolist())
            result['folds'][slug]=dict(point=point,temporal=temporal,prediction_path=str(path),prediction_sha256=sha(path),
                csv_path=str(csv_path),csv_sha256=sha(csv_path),sequence_ranges=ranges,checkpoint=checkpoint,checkpoint_sha256=sha(checkpoint))
            metric_rows.append(dict(candidate=candidate['id'],subject=slug,epoch=0,global_step=0,role='saved_probability_postprocessing',
                macro_f1=point['macro_f1'],accuracy=point['accuracy'],weighted_f1=point['weighted_f1'],support=point['support']))
            assert time.monotonic()-started<=P['max_source_compute_seconds'],'Fixed source compute time bound exceeded.'
        result['mean_macro_f1']=float(np.mean([v['point']['macro_f1'] for v in result['folds'].values()]));results.append(result)
        note(candidate['id']+' mean_macro_f1='+str(result['mean_macro_f1']))
    best=max(range(len(results)),key=lambda i:results[i]['mean_macro_f1'])
    selected=results[best];identity=results[0]['mean_macro_f1'];delta=selected['mean_macro_f1']-identity
    selection=dict(selected_at=now(),run_id=P['run_id'],selected_candidate=selected['candidate'],mean_macro_f1=selected['mean_macro_f1'],
        identity_mean_macro_f1=identity,delta=delta,eligible_for_outer=delta>P['improvement_required'],
        criterion=P['selection'],tie_break=P['tie_break'],protocol_freeze_sha256=sha(EXP/'source_protocol_frozen.json'),
        outer_accessed=False,requires_separate_outer_authorization=True,training_statistics_for_future_outer='all three source people, same frozen training-window coverage')
    dump(EXP/'selection.json',selection)
    summary=dict(protocol=P,run_id=P['run_id'],results=results,selection=selection,elapsed_seconds=time.monotonic()-started,
        role='source_only_postprocessing',outer_accessed=False,model_training_steps=0,trainable_parameter_change=0,
        frozen_input_hashes_unchanged=all(sha(p)==h for p,h in hashes.items()))
    assert summary['frozen_input_hashes_unchanged']
    dump(EXP/'source_summary.json',summary);dump(run/'metrics.json',summary)
    rows_csv(run/'metrics.csv',metric_rows)
    aggregate=[dict(candidate=r['candidate']['id'],mean_macro_f1=r['mean_macro_f1'],delta_to_identity=r['mean_macro_f1']-identity,
                    **{s:r['folds'][s]['point']['macro_f1'] for s in P['source_slugs']}) for r in results]
    rows_csv(EXP/'aggregate_results.csv',aggregate);rows_csv(run/'figures/data/source_candidates.csv',aggregate)
    state=dict(role='source_selected_postprocessor_not_neural_checkpoint',model_state_dict={},optimizer_state_dict={},scheduler_state_dict={},
        epoch=0,global_step=0,seed=P['seed'],config=P,selection=selection,fold_statistics=fold_statistics,
        all_source_statistics=M.combine_statistics(list(people_statistics.values())),metric=selected['mean_macro_f1'],
        source_model_checkpoints={s:dict(path=str(original/'checkpoints'/('inner_'+s+'_best.pt')),sha256=sha(original/'checkpoints'/('inner_'+s+'_best.pt'))) for s in P['source_slugs']})
    torch.save(state,run/'checkpoints/best_val.pt');torch.save(dict(state,all_candidate_results=results),run/'checkpoints/last.pt')
    summary_text='''# Source-only temporal postprocessing\n\nPurpose: test temporal consistency using fixed saved KayakPhaseNet probabilities. No new neural training, no semi-supervised contribution.\n\nDataset: Chen/Hu/Li full source labels, three held-person validation folds, seed42 original checkpoints. No July or unlabeled data; no Liu arrays accessed. Original checkpoint parameters and training budget unchanged.\n\nFixed10 candidates: identity, symmetric mean3/5/9/15 points, training-derived Viterbi weights0.1/0.3/1.0, logprior weights0.1/0.3. Training statistics use only the other two people and deduplicated original training-window coverage. Decoding resets only on timestamp/index/session gaps.\n\nBest source candidate: %s; three-person mean Macro-F1 %.9f versus identity %.9f (difference %+.9f). Candidate selection uses source scores only. No training epochs/optimizer updates. Final test: not performed.\n\nBest checkpoint: checkpoints/best_val.pt (decoder state and original model references, not new neural weights). All candidates and point/segment metrics are retained. No anomalies. Hypothesis supported on source only: %s. This is a source ablation; a publication claim requires a separate fixed-method outer evaluation. Next action: await root authorization; no extra grid search.\n'''%(selection['selected_candidate']['id'],selection['mean_macro_f1'],identity,delta,selection['eligible_for_outer'])
    (run/'summary.md').write_text(summary_text)
    registry=ROOT/'experiments/experiment_registry.csv'
    with registry.open('a+',newline='',encoding='utf-8') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);fields=next(csv.reader(f));f.seek(0,2)
        row=dict(run_id=P['run_id'],date=now()[:10],experiment='TEMPORAL_POSTPROCESSING_SOURCE',dataset='kayak_phase_v2_four_20260912_source3',
            model='unchanged_KayakPhaseNet_original_plus_temporal_decoder',seed=42,git_commit='unborn_master_dirty',status='completed',
            best_val_metric=selection['mean_macro_f1'],test_metric='',checkpoint=str(run/'checkpoints/best_val.pt'),notes='No neural training; fixed10 source-only candidates; no outer arrays access; selected '+selection['selected_candidate']['id'])
        csv.DictWriter(f,fieldnames=fields).writerow(row);f.flush();fcntl.flock(f,fcntl.LOCK_UN)
    note('Completed source-only; eligible_for_outer='+str(selection['eligible_for_outer'])+'; selection_sha256='+sha(EXP/'selection.json'))
    log.close()
    subprocess.run([sys.executable,str(ROOT/'scripts/plot/plot_kayakphase_temporal_decode_20261030.py'),'--run',str(run)],check=True)
    dump(EXP/'completion.json',dict(completed_at=now(),selection_sha256=sha(EXP/'selection.json'),run_id=P['run_id'],outer_accessed=False))
    print(json.dumps(selection,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
