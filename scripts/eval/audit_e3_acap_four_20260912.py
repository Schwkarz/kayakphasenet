#!/usr/bin/env python3
"""Independent artifact and metric audit for one four-athlete E3/A-CAP run."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np

ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
sys.path.insert(0,str(ROOT/'src/main/common_four_deterministic'))
from common_four import CACHE,EXCLUDED,INCLUDED,MANIFEST,metrics,sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);args=ap.parse_args();run=args.run
    required=['config.yaml','command.txt','git_commit.txt','environment.txt','metrics.json','metrics.csv','train.log','summary.md',
        'checkpoints/best_val.pt','checkpoints/last.pt','predictions/test_predictions.npz','predictions/test_predictions.csv',
        'figures/data/training_curve.csv','figures/data/confusion_matrix.csv','artifacts/per_class_metrics.csv','artifacts/data_checks.json','artifacts/code_hashes.json']
    missing=[p for p in required if not (run/p).is_file()];assert not missing,missing
    m=json.loads((run/'metrics.json').read_text());assert m['status']=='completed' and m['experiment'] in ['E3','ACAP']
    assert m['test_athlete'] in INCLUDED and set(m['outer_train'])==set(INCLUDED)-{m['test_athlete']}
    assert not (set(m['outer_train']+[m['test_athlete']])&set(EXCLUDED))
    assert m['manifest_sha256']==sha(MANIFEST)
    with np.load(run/'predictions/test_predictions.npz') as z:recomputed=metrics(z['labels'],z['predictions'])
    for key in ['accuracy','balanced_accuracy','macro_f1','weighted_f1']:
        assert abs(recomputed[key]-m[key])<1e-12,(key,recomputed[key],m[key])
    cache=json.loads((CACHE/'manifest.json').read_text());assert cache['repeatability']['exact_equal'] and cache['inference_attention_dropout']==0.0
    config=(run/'config.yaml').read_text();assert 'match_relative_difference: 0.0' in config and 'adapter_rank: 32' in config
    rows=list(csv.DictReader((run/'predictions/test_predictions.csv').open()))
    assert len(rows)==m['support'] and {r['subject_id'] for r in rows}=={m['test_athlete']}
    result=dict(status='passed',run_id=m['run_id'],experiment=m['experiment'],seed=m['seed'],test_athlete=m['test_athlete'],
        macro_f1=m['macro_f1'],required_files=len(required),prediction_rows=len(rows),metric_recompute='exact',
        excluded_absent=True,cache_manifest_sha256=sha(CACHE/'manifest.json'))
    (run/'artifacts/audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
