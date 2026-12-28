"""Static preflight for the frozen label-budget contract; no training."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import yaml

ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
runner=ROOT/'src/main/label_budget_20260914/run_label_budget.py'
spec=importlib.util.spec_from_file_location('budget_runner',runner)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
sys.path.insert(0,str(ROOT/'src/main/common_four_deterministic'))
import common_four as common
ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
protocol=ROOT/'configs/label_budget_20260914/protocol.yaml';cfg=yaml.safe_load(protocol.read_text())
assert cfg['status']=='frozen_before_results' and cfg['fractions']==[.25,.5,1.]
rows={r['athlete_id']:r for r in common.manifest()['sessions']}
reports=[]
masks={f:mod.build_visible(rows,f) for f in [.25,.5,1.]}
for p,row in rows.items():
    assert np.all(masks[.25][p]['mask']<=masks[.5][p]['mask'])
    assert np.all(masks[.5][p]['mask']<=masks[1.][p]['mask'])
    for fraction in [.25,.5,1.]:
        mod.SOURCE=common;mod.FRACTION=fraction;mod.OUTER_TEST='__none__';mod.VISIBLE=masks[fraction];mod.CALL_AUDIT=[]
        for features in [False,True]:
            for role in ['train','eval']:
                full=common.data_for(row,role,features);got=mod.budget_data_for(row,role,features)
                assert len(got['y'])>0 and np.all((got['y']>=0).mean(1)>=.95)
                valid=got['y'][got['y']>=0];counts=np.bincount(valid,minlength=4);assert np.all(counts>0), (p,fraction,role,counts)
                if fraction==1:
                    assert np.array_equal(got['y'],full['y']) and np.array_equal(got['x'],full['x'])
                reports.append(dict(person=p,fraction=fraction,features=features,role=role,windows=len(got['y']),
                    visible_points=len(valid),class_counts=counts.tolist()))
random=[]
for seed in [42,43,44]:
    import os;os.environ['KAYAK_RANDOM_ENCODER_SEED']=str(seed)
    path=ROOT/f'data/derived/slip_features_v2_four_random_frozen_20260913_seed{seed}/manifest.json'
    cm=json.loads(path.read_text());assert cm['encoder_seed']==seed and cm['repeatability']['exact_equal']
    random.append(dict(seed=seed,manifest=str(path),encoder_state_sha256=cm['encoder']['state_sha256']))
result=dict(status='passed',protocol_sha256=common.sha(protocol),runner_sha256=common.sha(runner),checks=reports,
    random_caches=random,gpu_available=__import__('torch').cuda.is_available(),july_used=False)
common.dump(args.output/'preflight.json',result)
print(json.dumps(dict(status='passed',checks=len(reports),gpu_available=result['gpu_available']),ensure_ascii=False))
