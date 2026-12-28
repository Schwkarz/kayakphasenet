"""Independent artifact audit + script-derived versioned paper tables. No training."""
import argparse,csv,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
import yaml
ROOT=Path('/mnt/kayak-lab/SLIP/kayak');sys.path.insert(0,str(ROOT/'src/main/common_v2'))
from common_v2 import dump,sha,manifest,MANIFEST,CACHE,metrics,data_for,module

def saved_validation_metrics(exp,state,data):
    """Recover loss only for saved checkpoints, never invent missing epoch losses."""
    if exp=='E1':
        model=torch.nn.Linear(768,4,dtype=torch.float64).cuda();model.load_state_dict(state['model_state_dict'])
        x=torch.tensor(data['x'].transpose(0,2,1),dtype=torch.float64,device='cuda')
        mean=state['scaler_mean'].cuda();std=state['scaler_scale'].cuda()
        with torch.inference_mode():prob=model((x-mean)/std).softmax(-1).cpu().numpy().repeat(8,axis=1)
    else:
        if exp=='E0':model=module(ROOT/'src/main/e0_tcn_cnn/train_e0.py','audit_e0').RawImuTCN().cuda()
        else:model=module(ROOT/'src/main/e2_frozen_slip_tcn/model_v2.py','audit_e2').FrozenTokenTCN().cuda()
        model.load_state_dict(state['model_state_dict']);model.eval();norm=state['normalization']
        x=torch.tensor((data['x']-norm['mean'])/norm['std'],device='cuda');parts=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(x),32):parts.append(model(x[i:i+32]).float().softmax(1).transpose(1,2).cpu().numpy())
        prob=np.concatenate(parts)
    y=data['y'];v=y>=0;pred=prob.argmax(-1);score=metrics(y,pred)['macro_f1']
    assert abs(score-state['metric']['macro_f1'])<1e-9, (exp,score,state['metric'])
    nll=float(-np.log(np.maximum(prob[v][np.arange(v.sum()),y[v]].astype('float64'),1e-300)).mean())
    return nll,score

def table(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--prefix',required=True);a.add_argument('--e1-prefix',required=True);a.add_argument('--wait',action='store_true');args=a.parse_args()
    source=manifest();runs=[]
    for prefix,exp in [(args.prefix,'e0'),(args.e1_prefix,'e1p'),(args.prefix,'e2')]:
        runs.extend(ROOT/'runs'/f"{prefix}_v2_{exp}_test{row['slug']}_seed42" for row in source['sessions'])
    deadline=time.monotonic()+3600
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True
    m=manifest();subjects={r['athlete_id'] for r in m['sessions']};records=[];audits=[];eff=[];checkpoint_count=0;warnings=[]
    for r in runs:
        while args.wait and (not (r/'metrics.json').exists() or not (r/'train.log').exists()):
            if (r/'failure.json').exists():raise RuntimeError(f'Failed run {r}')
            if time.monotonic()>deadline:raise TimeoutError(str(r))
            time.sleep(5)
        for name in ['config.yaml','command.txt','git_commit.txt','environment.txt','metrics.json','metrics.csv','train.log','summary.md','checkpoints/last.pt','checkpoints/best_val.pt','predictions/test_predictions.csv','predictions/test_predictions.npz','artifacts/per_class_metrics.csv','figures/data/confusion_matrix.csv']:
            assert (r/name).is_file(),str(r/name)
        met=json.loads((r/'metrics.json').read_text());cfg=yaml.safe_load((r/'config.yaml').read_text())
        assert met['status']=='completed' and met['manifest_sha256']==sha(MANIFEST)
        if met['experiment']=='E1':assert met['final_solver_converged'] is True
        test=met['test_athlete'];assert set(met['outer_train'])==subjects-{test}
        with np.load(r/'predictions/test_predictions.npz') as z:
            assert np.isfinite(z['probabilities']).all() and np.allclose(z['probabilities'].sum(-1),1,atol=1e-5)
            recomputed=metrics(z['labels'],z['predictions']);assert abs(recomputed['macro_f1']-met['macro_f1'])<1e-12
            assert np.array_equal(z['predictions'],z['probabilities'].argmax(-1))
            assert len(np.unique(z['timestamp_ms']))==z['timestamp_ms'].size
            y=z['labels'].copy();ts=z['timestamp_ms'].copy()
        with (r/'predictions/test_predictions.csv').open() as f:preds=list(csv.DictReader(f))
        assert len(preds)==met['support']
        assert all(p['subject_id']==test and p['run_id']==r.name and p['checkpoint']==met['checkpoint'] and p['split']=='test' for p in preds)
        assert len({p['sample_id'] for p in preds})==len(preds)
        eval_data={row['athlete_id']:data_for(row,'eval',met['experiment']!='E0') for row in m['sessions'] if row['athlete_id']!=test}
        saved_losses=[]
        for ck in sorted((r/'checkpoints').glob('*.pt')):
            st=torch.load(ck,map_location='cpu',weights_only=False);checkpoint_count+=1
            assert 'model_state_dict' in st and 'optimizer_state_dict' in st and 'rng_state' in st
            assert test not in st['train_athletes']
            if ck.name=='last.pt':assert st['checkpoint_role']=='outer_train_refit' and set(st['train_athletes'])==subjects-{test}
            else:assert len(st['train_athletes'])==4 and st['val_athlete'] not in st['train_athletes']+[test]
            if st.get('converged') is False:warnings.append(dict(run_id=r.name,checkpoint=ck.name,gradient_inf=st['gradient_inf'],iterations=st['iterations']))
            if ck.name not in ['last.pt','best_val.pt']:
                nll,f1=saved_validation_metrics(met['experiment'],st,eval_data[st['val_athlete']])
                saved_losses.append(dict(checkpoint=ck.name,val_athlete=st['val_athlete'],epoch=st['epoch'],C=st.get('C',''),val_loss_unweighted_nll=nll,val_macro_f1=f1,scope='saved inner checkpoint only; not all epoch losses'))
        table(r/'artifacts/validation_losses_at_saved_checkpoints.csv',saved_losses)
        if met['experiment']!='E0':
            with np.load(r/'artifacts/test_embeddings.npz') as z:
                assert z['embeddings'].shape[0]==len(z['labels'])==len(z['sample_ids']) and z['embeddings'].shape[1]==768 and np.isfinite(z['embeddings']).all()
        subprocess.run([sys.executable,str(ROOT/'scripts/plot/plot_v2.py'),str(r)],check=True,stdout=subprocess.DEVNULL)
        # Plotting is exclusively based on saved metrics and predictions.
        for f in ['confusion_matrix.png','confusion_matrix.pdf','validation_curve.png','validation_curve.pdf','first_three_windows.png','first_three_windows.pdf']:assert (r/'figures'/f).exists()
        records.append(met);audits.append(dict(run_id=r.name,status='passed',test=test,prediction_rows=len(preds),checkpoint_files=len(list((r/'checkpoints').glob('*.pt')))))
        eff.append({k:met[k] for k in ['run_id','experiment','test_athlete','seed','elapsed_seconds','peak_gpu_memory_mb','trainable_parameters','frozen_parameters','total_parameters']})
        eff[-1].update(dataset=met['dataset'],scope='nested training+test; excludes shared feature cache',feature_cache_seconds=json.loads((CACHE/'manifest.json').read_text())['elapsed_seconds'])
        print(json.dumps(dict(audited=r.name,completed_audits=len(audits),required=18)),flush=True)
    # All three models must be scored on identical data support within each athlete.
    for subject in subjects:
        sr=[r for r in runs if json.loads((r/'metrics.json').read_text())['test_athlete']==subject]
        reference=None
        for r in sr:
            with np.load(r/'predictions/test_predictions.npz') as z:
                if reference is None:reference=(z['labels'].copy(),z['timestamp_ms'].copy())
                else:assert np.array_equal(reference[0],z['labels']) and np.array_equal(reference[1],z['timestamp_ms'])
    target=ROOT/'paper/results/kayak_phase_v2_20260910_seed42';assert not target.exists();target.mkdir()
    main=[]
    for exp in ['E0-majority','E0','E1','E2']:
        group=[r for r in records if r['experiment']==('E0' if exp=='E0-majority' else exp)];assert len(group)==6
        row=dict(experiment=exp,dataset=m['dataset_version'],protocol='6x5 nested LOSO',subjects=6,seed=42,std_scope='between-subject sample std; not multi-seed')
        for k in ['accuracy','balanced_accuracy','macro_f1','weighted_f1']:
            vals=[r['majority'][k] if exp=='E0-majority' else r[k] for r in group];row[k+'_mean']=float(np.mean(vals));row[k+'_std']=float(np.std(vals,ddof=1))
        row['run_ids']=';'.join(r['run_id'] for r in group);main.append(row)
    pairs=[]
    for s in sorted(subjects):
        group={r['experiment']:r for r in records if r['test_athlete']==s}
        pairs.append(dict(athlete=s,seed=42,**{e:group[e]['macro_f1'] for e in ['E0','E1','E2']},
            E1_minus_E0=group['E1']['macro_f1']-group['E0']['macro_f1'],E2_minus_E0=group['E2']['macro_f1']-group['E0']['macro_f1'],E2_minus_E1=group['E2']['macro_f1']-group['E1']['macro_f1'],
            run_ids=';'.join(group[e]['run_id'] for e in ['E0','E1','E2'])))
    per=[{k:r[k] for k in ['run_id','experiment','test_athlete','seed','macro_f1','accuracy','balanced_accuracy','weighted_f1','coverage','selected_epoch','selected_C','final_solver_converged','checkpoint']} for r in records]
    table(target/'main_results.csv',main);table(target/'paired_results.csv',pairs);table(target/'per_subject_results.csv',per);table(target/'efficiency.csv',eff)
    assert not warnings, 'Corrected E1 must converge for all candidates, not only the final model'
    audit=dict(status='passed',runs=18,checkpoints=checkpoint_count,manifest_sha256=sha(MANIFEST),audits=audits,linear_convergence_warnings=warnings,
        superseded_e1_runs=[p.name for p in sorted((ROOT/'runs').glob(args.prefix+'_v2_e1_test*_seed42'))],
        e1_selection_policy='all six folds use preconditioned original-objective solver; replacement driven by convergence, never by test score',
        validation_loss_limit='initial fast runners record epoch validation F1, not epoch validation loss; blank val_loss is unavailable, not zero',
        same_evaluation_support=True,metrics_recomputed=True,old_results_not_overwritten=True)
    dump(ROOT/'experiments'/f'{args.prefix}_v2_artifact_audit.json',audit)
    dump(target/'summary.json',dict(main_results=main,paired_results=pairs,audit=audit))
    lines=['# Six-person v2, seed 42 E0/E1/E2','', 'Full nested LOSO; between-athlete SD, not multiple seeds. Prior-constrained clock alignment is not physical ground truth.','', '| Model | Macro-F1 | Balanced accuracy |','| --- | --- | --- |']
    lines += [f"| {r['experiment']} | {r['macro_f1_mean']:.6f} ± {r['macro_f1_std']:.6f} | {r['balanced_accuracy_mean']:.6f} ± {r['balanced_accuracy_std']:.6f} |" for r in main]
    lines += ['',f'Audit: 18 runs, {checkpoint_count} checkpoints; {len(warnings)} inner/final checkpoint convergence warnings (including copied best_val).','', 'v1 results retained separately. No claim that v2−v1 is a pure synchronization effect.']
    (target/'README.md').write_text('\n'.join(lines)+'\n')
    with (ROOT/'experiments/README.md').open('a') as f:f.write('\n\n## 2026-09-10 六人 v2 GPU E0/E1/E2\n\n'+ '\n'.join(lines[2:])+f'\n\nResults: `{target}`. Full configs, raw predictions, checkpoints and audit retained. Next: inspect paired results, then preplanned multi-seed confirmation; no automatic E3/E4 launch.\n')
    print(json.dumps(dict(results=str(target),main=main,audit_status='passed',warnings=warnings),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
