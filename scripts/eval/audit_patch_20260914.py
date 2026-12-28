#!/usr/bin/env python3
"""Independent audit of one completed patch-ablation outer run."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import yaml

ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
sys.path.insert(0,str(ROOT/'src/main/common_four_deterministic'))
from common_four import EXCLUDED,INCLUDED,MANIFEST,metrics,sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);args=ap.parse_args();run=args.run
    required=['config.yaml','command.txt','git_commit.txt','environment.txt','metrics.json','metrics.csv','train.log','summary.md','checkpoints/best_val.pt','checkpoints/last.pt',
        'predictions/test_predictions.npz','predictions/test_predictions.csv','figures/data/training_curve.csv','figures/data/confusion_matrix.csv','artifacts/per_class_metrics.csv',
        'artifacts/data_checks.json','artifacts/code_hashes.json','artifacts/temporal_metrics.json','artifacts/temporal_metrics.csv']
    missing=[p for p in required if not (run/p).is_file()];assert not missing,missing
    m=json.loads((run/'metrics.json').read_text());cfg=yaml.safe_load((run/'config.yaml').read_text());p=int(m['patch_size'])
    assert p in (4,16) and cfg['patch_size']==p and m['experiment']==f'E2_PATCH_P{p}' and m['status']=='completed'
    assert m['test_athlete'] in INCLUDED and set(m['outer_train'])==set(INCLUDED)-{m['test_athlete']} and not (set(m['outer_train']+[m['test_athlete']])&set(EXCLUDED))
    assert m['manifest_sha256']==sha(MANIFEST) and m['trainable_parameters']==1778436 and m['frozen_parameters']==116044800
    assert cfg['execution_device']=='cpu' and cfg['augmentation'] is False and cfg['inference_attention_dropout']==0.0 and cfg['feature_repeatability']['exact_equal']
    with np.load(run/'predictions/test_predictions.npz') as z:
        r=metrics(z['labels'],z['predictions']);assert len(np.unique(z['timestamp_ms']))==z['timestamp_ms'].size
    for k in ['accuracy','micro_f1','balanced_accuracy','macro_f1','weighted_f1']:assert abs(r[k]-m[k])<1e-12
    assert abs(m['micro_f1']-m['accuracy'])<1e-12
    t=json.loads((run/'artifacts/temporal_metrics.json').read_text());assert abs(t['point']['macro_f1']-m['macro_f1'])<1e-12 and abs(t['point']['micro_f1']-m['micro_f1'])<1e-12
    hist=list(csv.DictReader((run/'metrics.csv').open()));assert {x['inner_val'] for x in hist if x['stage']=='inner_validation'}==set(INCLUDED)-{m['test_athlete']}
    checks=dict(status='passed',run_id=m['run_id'],patch_size=p,seed=m['seed'],test_athlete=m['test_athlete'],macro_f1=m['macro_f1'],micro_f1=m['micro_f1'],
        metric_recompute='exact',cohort='primary_four_gold',capacity_match=1778436)
    (run/'artifacts/audit.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n');print(json.dumps(checks,ensure_ascii=False))

if __name__=='__main__':main()
