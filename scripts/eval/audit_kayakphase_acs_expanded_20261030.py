"""Independent saved-prediction audit and automatic report; no model inference."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np
import torch
ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
sys.path.insert(0,str(ROOT/'src/main/common_four_deterministic'))
import common_four as common
TEMPORAL=common.module(ROOT/'scripts/eval/temporal_segmentation_metrics_20260913.py','independent_kayak_acs_temporal')
NAMES=common.NAMES
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def csv_write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);args=ap.parse_args()
    exp=args.experiment;summary=json.loads((exp/'summary.json').read_text());assert summary['status']=='completed'
    records={a:json.loads((ROOT/'runs'/name/'metrics.json').read_text()) for a,name in summary['runs'].items()}
    selection=json.loads((exp/'model_selection_frozen_before_test.json').read_text())
    frozen=json.loads((exp/'both_final_models_frozen_before_test.json').read_text())
    access=json.loads((exp/'outer_access.json').read_text())
    assert frozen['frozen_at']<=access['accessed_at'];assert frozen['source_selection_sha256']==common.sha(exp/'model_selection_frozen_before_test.json')
    assert access['final_freeze_sha256']==common.sha(exp/'both_final_models_frozen_before_test.json')
    assert selection['common_refit_epochs']==summary['protocol']['final_refit_epochs']==7
    budget=Path(selection['budget_source']);assert common.sha(budget)==selection['budget_source_sha256']==summary['protocol']['prior_budget_source_sha256']
    assert json.loads(budget.read_text())['common_refit_epochs']==7
    assert selection['inner_role']=='fixed_budget_diagnostic_not_epoch_or_hyperparameter_search'
    assert selection['historical_liu_results_seen'] is True
    extra_path=ROOT/summary['protocol']['extra_unlabeled_manifest']
    assert common.sha(extra_path)==summary['protocol']['extra_unlabeled_manifest_sha256']
    extra=json.loads(extra_path.read_text())
    assert extra['people']==['庚','辛'] and not extra['july_used'] and extra['no_phase_labels']
    assert extra['excluded_people']==['戊','己'] and extra['outer_test_excluded']=='甲'
    for source in extra['source_references'].values():assert common.sha(Path(source['path']))==source['sha256']
    assert common.sha(Path(extra['builder']['path']))==extra['builder']['sha256']
    align=common.module(Path(extra['source_references']['reconstruction']['path']),'independent_extra_reconstruction')
    historical={r['athlete']['full_name']:r for r in json.loads(Path(extra['source_references']['activity_and_identity']['path']).read_text())}
    extra_checks=[]
    for r in extra['records']:
        raw=Path(r['raw_path']);assert common.sha(raw)==r['raw_sha256']
        assert r['relative_path'].startswith('20260813/') and r['person'] in ['庚','辛']
        assert not r['phase_labels_read'] and not r['phase_labels_present'] and not r['selection_uses_model_confidence']
        assert r['wear_side'].startswith('unknown')
        h=historical[r['person']];assert '20260813/'+h['source_file']==r['relative_path'] and h['selection']['passes_minimum']
        w=align.read_watch_jsonl(raw,100.);base=float(w.packet_timestamps_ms[0]);span=h['selection']
        ix=np.flatnonzero((w.timestamp_ms>=base+span['start_s']*1000)&(w.timestamp_ms<base+span['end_s']*1000))
        cuts=np.r_[0,1+np.flatnonzero((np.diff(ix)!=1)|(np.diff(w.timestamp_ms[ix])>15)),len(ix)]
        sample_ids=np.stack([ix[j:j+400] for a,b in zip(cuts[:-1],cuts[1:]) for j in range(int(a),int(b)-399,200)])
        assert common.sha(Path(r['cache']))==r['cache_sha256']
        with np.load(r['cache']) as cached:
            assert set(cached.files)=={'x','t','start','sample_ids'}
            assert np.array_equal(cached['sample_ids'],sample_ids)
            assert np.array_equal(cached['x'],w.imu[sample_ids].transpose(0,2,1).astype('float32'))
            assert np.array_equal(cached['t'],w.timestamp_ms[sample_ids])
            assert hashlib.sha256(cached['x'].tobytes()).hexdigest()==r['unlabeled_x_sha256']
            assert len(cached['x'])==r['train_windows']
        assert np.unique(sample_ids).size/100==r['unique_training_seconds']
        extra_checks.append({'person':r['person'],'windows':r['train_windows'],'unique_seconds':r['unique_training_seconds'],'raw_reconstruction_exact':True})
    assert sum(x['windows'] for x in extra_checks)==186
    assert sum(x['unique_seconds'] for x in extra_checks)==376
    per_run={};supports={};sources_verified=0
    for arm,record in records.items():
        out=ROOT/'runs'/record['run_id'];snap=json.loads((out/'artifacts/source_hashes.json').read_text())
        for source,info in snap.items():
            assert common.sha(Path(info['snapshot']))==info['sha256']
            assert common.sha(Path(source))==info['sha256'];sources_verified+=1
        d=np.load(out/'predictions/test_predictions.npz');metric=common.metrics(d['y_true'],d['y_pred'])
        contract=json.loads((out/'artifacts/data_contract.json').read_text())
        assert set(contract)=={'乙','丙','丁','庚','辛'}
        for person in ['乙','丙','丁']:
            source=contract[person]
            assert '202608' in source['source'] and common.sha(Path(source['source']))==source['source_sha256']
            with np.load(source['source']) as raw:
                imu=raw['imu'].astype('float32');t=raw['timestamp_ms'];seg=raw['continuous_segment_id']
                valid=raw['valid_supervision']&(raw['phase_id']>0)
                ids=np.flatnonzero(valid);count=int(np.floor(len(ids)*.25));lo=(len(ids)-count)//2
                visible=np.zeros(len(imu),bool);visible[ids[lo:lo+count]]=True
                all_windows=common.windows(imu,np.zeros(len(imu),dtype='int64'),t,seg,200)
                keep=~visible[all_windows['start'][:,None]+np.arange(400)].any(1)
                ux=all_windows['x'][keep]
            assert len(ux)==source['unlabeled_windows'] and hashlib.sha256(ux.tobytes()).hexdigest()==source['unlabeled_x_sha256']
        for key in ['macro_f1','balanced_accuracy','accuracy','micro_f1','weighted_f1','support']:
            assert abs(metric[key]-record[key])<1e-12,(arm,key)
        assert metric['confusion_matrix']==record['confusion_matrix']
        assert np.array_equal(d['probabilities'].argmax(-1),d['y_pred'])
        temporal=TEMPORAL.evaluate(d['y_true'],d['y_pred'],d['timestamps_ms'])
        assert abs(temporal['segmental']['f1_at_25']['f1']-record['temporal']['segmental']['f1_at_25']['f1'])<1e-12
        assert np.unique(d['timestamps_ms']).size==d['timestamps_ms'].size
        supports[arm]={k:d[k].copy() for k in ['sample_ids','timestamps_ms','y_true']}
        final=out/'checkpoints/last.pt';assert common.sha(final)==frozen['checkpoints'][arm]['sha256']
        checkpoint=torch.load(final,map_location='cpu',weights_only=False)
        for field in ['model_state_dict','optimizer_state_dict','scheduler_state_dict','rng_state','confidence_state','encoder','encoder_parameter_sha256']:
            assert field in checkpoint
        assert checkpoint['global_step']==record['optimizer_steps'] and checkpoint['epoch']==record['outer_refit_epochs']
        assert checkpoint['encoder']['checkpoint_sha256']==summary['protocol']['encoder_checkpoint_sha256']
        assert checkpoint['extra_manifest_sha256']==common.sha(extra_path)
        assert checkpoint['unlabeled_people']==(['乙','丙','丁','庚','辛'] if arm=='ssl' else [])
        assert checkpoint['train_people']==['乙','丙','丁'] and checkpoint['validation_person'] is None and not checkpoint['july_used']
        inner_best=torch.load(out/'checkpoints/best_val.pt',map_location='cpu',weights_only=False)
        assert inner_best['checkpoint_role']=='inner_validation_selection' and inner_best['validation_person'] in ['乙','丙','丁']
        for fit in record['inner']+[record['refit']]:
            assert '甲' not in fit['train_people'] and fit['validation_person'] not in fit['train_people']
            assert all(x in ['乙','丙','丁'] for x in fit['train_people']) and not fit['july_used']
            assert fit['unlabeled_people']==(fit['train_people']+['庚','辛'] if arm=='ssl' else [])
            assert fit['validation_person'] not in fit['unlabeled_people']
            assert not set(fit['unlabeled_people'])&{'甲','戊','己'}
            assert fit['unlabeled_pool_counts']['庚']==88 and fit['unlabeled_pool_counts']['辛']==98
            assert fit['source_unlabeled_windows']==sum(fit['unlabeled_pool_counts'].values())
        assert record['refit']['source_unlabeled_windows']==394
        curves=list(csv.DictReader((out/'metrics.csv').open(encoding='utf-8-sig')))
        inner_rows=[x for x in curves if x['stage']=='inner'];refit_rows=[x for x in curves if x['stage']=='outer_refit']
        assert len(inner_rows)==21
        assert all(x['val_loss']!='' and np.isfinite(float(x['val_loss'])) for x in inner_rows)
        assert all(x['val_loss']=='' and x['val_macro_f1']=='' for x in refit_rows)
        assert len(refit_rows)==7 and len(curves)==28
        assert record['optimizer_steps']==252 and sum(z['steps'] for z in record['inner'])==511
        assert checkpoint['confidence_state']['minimum_threshold']==.9
        for fit in record['inner']+[record['refit']]:
            rows=[x for x in curves if x['stage']==('outer_refit' if fit['validation_person'] is None else 'inner') and x['inner_val']==(fit['validation_person'] or '')]
            assert len(rows)==7 and fit['epochs_ran']==7
            steps_per_epoch=int(np.ceil(fit['exposures_per_epoch']/8))
            for row in rows:
                epoch=int(row['epoch']);assert int(row['global_step'])==epoch*steps_per_epoch
                if epoch<=2:
                    assert row['warmup_pair_exact']=='True'
                    assert float(row['consistency_loss'])==float(row['focal_loss'])==0
                    assert int(row['unlabeled_views_encoded'])==int(row['unlabeled_points_considered'])==0
                if arm=='ssl':
                    weights=[min(1.,max(0.,(step-2*steps_per_epoch+1)/(3*steps_per_epoch))) for step in range((epoch-1)*steps_per_epoch,epoch*steps_per_epoch)]
                    assert abs(float(row['unsupervised_weight_mean'])-np.mean(weights))<1e-12
                    assert float(row['unsupervised_weight_min'])==min(weights) and float(row['unsupervised_weight_max'])==max(weights)
                    for phase in NAMES:assert float(row['threshold_'+phase])>=.9-1e-6
                    considered=int(row['unlabeled_points_considered']);accepted=int(row['unlabeled_points_accepted'])
                    assert 0<=accepted<=considered
                    assert float(row['pseudo_acceptance'])==(accepted/considered if considered else 0.)
                    if epoch>2:
                        assert int(row['unlabeled_views_encoded'])==2*16*steps_per_epoch
                        assert sum(int(row['unlabeled_draws_'+p]) for p in fit['unlabeled_people'])==16*steps_per_epoch
                        assert int(row['unlabeled_draws_庚'])>0 and int(row['unlabeled_draws_辛'])>0
                    assert sum(int(row['pseudo_accepted_'+phase]) for phase in NAMES)==accepted
                    assert sum(int(row['pseudo_predicted_'+phase]) for phase in NAMES)==considered
        if arm=='ssl':assert max(float(x['pseudo_acceptance']) for x in curves)>0
        if arm=='supervised':
            prior=ROOT/'runs'/summary['protocol']['historical_supervised_run']
            previous=np.load(prior/'predictions/test_predictions.npz')
            for k in ['sample_ids','timestamps_ms','y_true','y_pred','probabilities']:assert np.array_equal(d[k],previous[k]),('supervised_repeat',k)
            old=torch.load(prior/'checkpoints/last.pt',map_location='cpu',weights_only=False)
            for k,v in old['model_state_dict'].items():assert torch.equal(v,checkpoint['model_state_dict'][k]),k
            del old
        del checkpoint,inner_best
        per_run[arm]={'run_id':record['run_id'],'prediction_metrics_recomputed':True,'temporal_recomputed':True,'checkpoint_and_rng_complete':True,
          'source_snapshots_verified':True,'inner_real_val_loss':True,'refit_blank_val_loss':True,'person_isolation':True,'july_used':False}
    for key in ['sample_ids','timestamps_ms','y_true']:assert np.array_equal(supports['supervised'][key],supports['ssl'][key])
    for a,b in zip(records['supervised']['inner']+[records['supervised']['refit']],records['ssl']['inner']+[records['ssl']['refit']]):
        for key in ['initial_state_sha256','paired_labeled_input_sha256','paired_labeled_feature_sha256','class_counts','class_weights','steps','epochs_ran','exposures_per_epoch']:
            assert a[key]==b[key],key
    assert common.sha(Path(summary['protocol']['encoder_checkpoint']))==summary['protocol']['encoder_checkpoint_sha256']
    audit={'status':'passed','runs':per_run,'saved_predictions_recomputed':True,'matched_test_support':True,'matched_initialization_labeled_inputs_features_and_updates':True,
      'fixed_source_budget_verified':True,'warmup_zero_unlabeled_and_pair_exact':True,'ramp_and_strict_threshold_verified':True,'old_supervised_predictions_and_final_weights_reproduced_exactly':True,'selection_and_both_refits_before_current_test':True,'encoder_reference_sha256_verified':True,
      'extra_unlabeled_raw_reconstruction':extra_checks,'extra_people_sampled_each_active_epoch':True,'extra_pool_has_no_phase_labels':True,'source_files_verified':sources_verified,'phase_labels_used_only_as_declared':True,'exploratory_followup_prior_liu_results_seen':True,'july_used':False,'test_points':int((supports['ssl']['y_true']>=0).sum())}
    dump(exp/'audit.json',audit)
    import subprocess
    subprocess.run([sys.executable,str(ROOT/'scripts/plot/plot_kayakphase_acs_expanded_20261030.py'),'--experiment',str(exp)],check=True)
    print(json.dumps({'audit':'passed','comparison':summary['comparison']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
