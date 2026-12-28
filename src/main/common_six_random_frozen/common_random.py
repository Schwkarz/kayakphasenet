"""Complete-six random-initialized frozen SLIP control with seed-specific caches."""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common_six_deterministic'))
import common_six as base

ROOT=base.ROOT;MANIFEST=base.MANIFEST;NAMES=base.NAMES;INCLUDED=base.INCLUDED;EXCLUDED=[]
sha=base.sha;dump=base.dump;module=base.module;manifest=base.manifest;seed=base.seed
load_raw=base.load_raw;metrics=base.metrics;gap_test=base.gap_test
ENCODER_SEED=int(os.environ.get('KAYAK_RANDOM_ENCODER_SEED','42'))
CACHE=ROOT/f'data/derived/slip_features_v2_six_random_frozen_20260913_seed{ENCODER_SEED}'
CKPT_HASH=None

def state_sha256(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def data_for(row,role,features=False):
    if not features:return load_raw(row,200 if role=='train' else 400)
    cm=json.loads((CACHE/'manifest.json').read_text())
    assert cm['source_manifest_sha256']==sha(MANIFEST)
    assert cm['encoder_type']=='random_initialized_frozen' and cm['encoder_seed']==ENCODER_SEED
    assert cm['inference_attention_dropout']==0.0 and cm['repeatability']['exact_equal']
    item=cm['files'][row['slug']+'_'+role];assert sha(item['path'])==item['sha256']
    with np.load(item['path']) as z:return {k:z[k] for k in z.files}

def prepare_cache(device_name,encoder_seed):
    global CACHE,ENCODER_SEED
    ENCODER_SEED=int(encoder_seed);CACHE=ROOT/f'data/derived/slip_features_v2_six_random_frozen_20260913_seed{ENCODER_SEED}'
    started=time.time();m=manifest();CACHE.mkdir(parents=True,exist_ok=False)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True);seed(ENCODER_SEED)
    slip_root=ROOT.parent/'SLIP';sys.path.insert(0,str(slip_root.resolve()))
    from util.dataset import prepare_patches
    config_path=slip_root/'config/sensor_encoder/rope_vit_base.yaml'
    encoder=instantiate(OmegaConf.load(config_path));encoder.requires_grad_(False);encoder.eval().to(torch.device(device_name))
    info=dict(type='random_initialized_frozen',initialization_seed=ENCODER_SEED,config=str(config_path),config_sha256=sha(config_path),
        state_sha256=state_sha256(encoder),total_parameters=sum(p.numel() for p in encoder.parameters()),trainable_parameters=0)
    e1=module(ROOT/'src/main/e1_frozen_slip_linear/train_e1.py',f'random_e1_extract_{ENCODER_SEED}')
    attention_source=slip_root/'model_factory/ts_transformer.py';attention_text=attention_source.read_text()
    assert attention_text.count('if self.training else 0.0')>=3
    first=m['sessions'][0];probe=load_raw(first,400)
    records=[e1.WindowRecord(x,y,first['athlete_id'],first['session_id'],int(i)) for x,y,i in zip(probe['x'][:2],probe['y'][:2],probe['start'][:2])]
    seed(ENCODER_SEED);a,apy,asy=e1.extract_tokens(encoder,prepare_patches,records,8,2,torch.device(device_name))
    seed(ENCODER_SEED+10000);b,bpy,bsy=e1.extract_tokens(encoder,prepare_patches,records,8,2,torch.device(device_name))
    repeatability=dict(exact_equal=bool(np.array_equal(a,b)),max_abs_difference=float(np.max(np.abs(a-b))),
        relative_l2_difference=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12)),probe_windows=2,
        labels_equal=bool(np.array_equal(apy,bpy) and np.array_equal(asy,bsy)))
    assert repeatability['exact_equal'] and repeatability['labels_equal'],repeatability
    cm=dict(cache_version='slip_features_v2_six_random_frozen_v1',source_manifest=str(MANIFEST),source_manifest_sha256=sha(MANIFEST),
        encoder_type='random_initialized_frozen',encoder_seed=ENCODER_SEED,encoder=info,patch=8,window=400,strides=[200,400],min_valid_fraction=.95,
        normalization='per-window/channel mean absolute + 1e-6',aggregation='channel mean, 6 x 50 -> 50 x 768',encoder_mode='eval',
        extraction_device=str(torch.device(device_name)),inference_attention_dropout=0.0,deterministic_algorithms=True,repeatability=repeatability,
        code_sha256=sha(__file__),extractor_sha256=sha(ROOT/'src/main/e1_frozen_slip_linear/train_e1.py'),attention_source=str(attention_source),
        attention_source_sha256=sha(attention_source),included_athletes=INCLUDED,excluded_athletes=[],cohort_role='complete available six-person A-PRETRAIN control',files={})
    for row in m['sessions']:
        for role,stride in [('train',200),('eval',400)]:
            d=load_raw(row,stride)
            records=[e1.WindowRecord(x,y,row['athlete_id'],row['session_id'],int(i)) for x,y,i in zip(d['x'],d['y'],d['start'])]
            f,py,sy=e1.extract_tokens(encoder,prepare_patches,records,8,4 if device_name=='cpu' else 32,torch.device(device_name))
            assert f.shape==(len(records),50,768) and np.isfinite(f).all() and np.array_equal(sy,d['y'])
            key=row['slug']+'_'+role;path=CACHE/(key+'.npz');np.savez(path,x=f.transpose(0,2,1),y=sy,patch_y=py,t=d['t'],start=d['start'])
            cm['files'][key]=dict(path=str(path),sha256=sha(path),windows=len(records),source_npz_sha256=row['aligned_npz_sha256'])
    cm['elapsed_seconds']=time.time()-started;cm['tests']=gap_test();dump(CACHE/'manifest.json',cm)
    print(json.dumps(dict(cache='complete',encoder_seed=ENCODER_SEED,state_sha256=info['state_sha256'],elapsed=cm['elapsed_seconds'],files=len(cm['files'])),ensure_ascii=False),flush=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['cpu','cuda:0'],default='cpu');ap.add_argument('--encoder-seed',type=int,required=True);args=ap.parse_args()
    prepare_cache(args.device,args.encoder_seed)
