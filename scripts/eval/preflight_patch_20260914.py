#!/usr/bin/env python3
"""Preflight for the locked four-person p=4/8/16 E2 ablation."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
sys.path.insert(0,str(ROOT/'src/main/e2_patch_ablation_20260914'))
from model_patch import FrozenTokenTCN

def sha(path):
    import hashlib
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();assert not args.output.exists()
    manifests={}
    for p in [4,16]:
        d=ROOT/f'data/derived/slip_features_v2_four_patch{p}_deterministic_20260914_b0845831';mp=d/'manifest.json';assert mp.is_file()
        m=json.loads(mp.read_text());assert m['patch']==p and m['token_count']==400//p and m['inference_attention_dropout']==0.0
        assert m['repeatability']['exact_equal'] and m['repeatability']['labels_equal'] and len(m['files'])==8
        for key,v in m['files'].items():
            assert sha(v['path'])==v['sha256']
            with np.load(v['path']) as z:
                assert z['x'].shape[1:]==(768,400//p) and z['patch_y'].shape[1]==400//p and z['y'].shape[1]==400
                assert np.isfinite(z['x']).all()
        manifests[p]=dict(path=str(mp),sha256=sha(mp),repeatability=m['repeatability'],files=len(m['files']))
    models=[]
    for p in [4,8,16]:
        model=FrozenTokenTCN(p);out=model(torch.zeros(2,768,400//p));n=sum(q.numel() for q in model.parameters())
        assert out.shape==(2,4,400) and n==1778436
        models.append(dict(patch_size=p,token_count=400//p,dilations=model.dilations,trainable_parameters=n))
    result=dict(status='passed',scope='four-person gold cohort',patches=[4,8,16],p8_action='reuse already audited E2 results',new_training=[4,16],
        protocol='4 outer LOSO x 3 inner LOSO; 3 seeds; no test tuning',execution_device='cpu',manifests=manifests,models=models,
        invariant_controls=['same SLIP checkpoint','attention dropout=0','same labels/windows/splits/loss/optimizer/search','exact trainable parameter count'])
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
