"""Curated four-athlete random-frozen SLIP control using audited six-cache subsets."""
import json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common_four_deterministic'))
import common_four as base

ROOT=base.ROOT;MANIFEST=base.MANIFEST;NAMES=base.NAMES;INCLUDED=base.INCLUDED;EXCLUDED=base.EXCLUDED
sha=base.sha;dump=base.dump;module=base.module;manifest=base.manifest;seed=base.seed
load_raw=base.load_raw;metrics=base.metrics;gap_test=base.gap_test
ENCODER_SEED=int(os.environ.get('KAYAK_RANDOM_ENCODER_SEED','42'))
CACHE=ROOT/f'data/derived/slip_features_v2_four_random_frozen_20260913_seed{ENCODER_SEED}'
CKPT_HASH=None

def data_for(row,role,features=False):
    if not features:return load_raw(row,200 if role=='train' else 400)
    cm=json.loads((CACHE/'manifest.json').read_text())
    assert cm['source_manifest_sha256']==sha(MANIFEST)
    assert cm['encoder_type']=='random_initialized_frozen' and cm['encoder_seed']==ENCODER_SEED
    assert cm['inference_attention_dropout']==0.0 and cm['repeatability']['exact_equal']
    item=cm['files'][row['slug']+'_'+role];assert sha(item['path'])==item['sha256']
    with np.load(item['path']) as z:return {k:z[k] for k in z.files}
