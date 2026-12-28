"""Four-athlete deterministic SLIP cache for the locked patch-resolution ablation."""
import argparse,hashlib, importlib.util, json, os, random, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support, f1_score

ROOT=Path('/mnt/kayak-lab/SLIP/kayak')
SOURCE_MANIFEST=ROOT/'data/manifests/kayak_phase_v2/frozen_manifest.json'
MANIFEST=ROOT/'data/manifests/kayak_phase_v2_four_20260912/frozen_manifest.json'
PATCH=int(os.environ.get('KAYAK_PATCH_SIZE','8'))
if PATCH not in (4,8,16):raise ValueError(f'Unsupported patch size: {PATCH}')
CACHE=ROOT/f'data/derived/slip_features_v2_four_patch{PATCH}_deterministic_20260914_b0845831'
CKPT=ROOT.parent/'SLIP/ckpt/SLIP_gemma270.pth'
CKPT_HASH='b084583124654bb6e9d8d8514740e6698af8fc0318b0182ca706f6dcfcfa690f'
NAMES=['entry_catch','pull_drive','exit_release','recovery']
INCLUDED=['甲','乙','丙','丁']
EXCLUDED=['戊','己']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def dump(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n')

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)

def manifest():
    m=json.loads(MANIFEST.read_text())
    assert m['schema_version']=='kayak-phase-manifest-v2' and m['quality_gate_passed']
    assert m['source_manifest']==str(SOURCE_MANIFEST) and m['source_manifest_sha256']==sha(SOURCE_MANIFEST)
    assert [r['athlete_id'] for r in m['sessions']]==INCLUDED
    assert m['included_athletes']==INCLUDED and m['excluded_athletes']==EXCLUDED
    assert sha(Path(m['sync_config']))==m['sync_config_sha256']
    for r in m['sessions']:
        assert r['sync_status']=='source_audited_prior_constrained' and not r['accepted_as_physical_ground_truth']
        assert r['annotation_selection_status']=='frozen_after_audit'
        assert sha(r['aligned_npz'])==r['aligned_npz_sha256']
    return m

def windows(imu,y,t,seg,stride):
    xs=[];ys=[];ts=[];starts=[]
    cuts=np.r_[0,1+np.flatnonzero((np.diff(t)>15)|(np.diff(seg)!=0)),len(t)]
    for a,b in zip(cuts[:-1],cuts[1:]):
        for i in range(int(a),int(b)-399,stride):
            yy=y[i:i+400]
            if (yy>=0).mean()<.95: continue
            assert np.allclose(np.diff(t[i:i+400]),10,atol=1e-3)
            xs.append(imu[i:i+400].T);ys.append(yy);ts.append(t[i:i+400]);starts.append(i)
    if not xs: raise ValueError('No valid contiguous windows')
    return dict(x=np.stack(xs).astype('float32'),y=np.stack(ys).astype('int64'),t=np.stack(ts),start=np.array(starts))

def load_raw(row,stride):
    with np.load(row['aligned_npz']) as z:
        y=np.where(z['valid_supervision']&(z['phase_id']>0),z['phase_id']-1,-100)
        return windows(z['imu'],y,z['timestamp_ms'],z['continuous_segment_id'],stride)

def data_for(row,role,features=False):
    if not features:return load_raw(row,200 if role=='train' else 400)
    cm=json.loads((CACHE/'manifest.json').read_text()); assert cm['source_manifest_sha256']==sha(MANIFEST)
    assert cm['patch']==PATCH and cm['token_count']==400//PATCH
    assert cm['inference_attention_dropout']==0.0 and cm['repeatability']['exact_equal']
    item=cm['files'][row['slug']+'_'+role]
    assert sha(item['path'])==item['sha256']
    with np.load(item['path']) as z:return {k:z[k] for k in z.files}

def metrics(y,p):
    y=np.asarray(y).reshape(-1);p=np.asarray(p).reshape(-1);mask=y>=0;y=y[mask];p=p[mask]
    pr,re,f,s=precision_recall_fscore_support(y,p,labels=[0,1,2,3],zero_division=0)
    return dict(accuracy=float(accuracy_score(y,p)),balanced_accuracy=float(balanced_accuracy_score(y,p)),
        macro_f1=float(f1_score(y,p,labels=[0,1,2,3],average='macro',zero_division=0)),
        micro_f1=float(f1_score(y,p,labels=[0,1,2,3],average='micro',zero_division=0)),
        weighted_f1=float(f1_score(y,p,labels=[0,1,2,3],average='weighted',zero_division=0)),
        precision=float(pr.mean()),recall=float(re.mean()),f1=float(f.mean()),support=int(len(y)),
        confusion_matrix=confusion_matrix(y,p,labels=[0,1,2,3]).tolist(),
        per_class={n:dict(precision=float(pr[i]),recall=float(re[i]),f1=float(f[i]),support=int(s[i])) for i,n in enumerate(NAMES)})

def gap_test():
    t=np.arange(1000,dtype='float64')*10;t[500:]+=30000
    w=windows(np.ones((1000,6)),np.arange(1000)%4,t,np.r_[np.zeros(500),np.ones(500)],200)
    assert len(w['x'])==2 and np.all(np.diff(w['t'],axis=1)==10)
    assert np.array_equal(w['start'],[0,500])
    # Known offset sign and unknown-mask regression.
    ft=np.array([1000,1010,1020]); corrected=np.array([910])+100
    assert (np.searchsorted(ft,corrected,side='right')-1).item()==1
    return dict(gap_window_test='passed',known_offset_sign='passed',test_windows=len(w['x']))

def prepare_cache(device_name):
    import time
    started=time.time(); m=manifest(); CACHE.mkdir(parents=True,exist_ok=False)
    e1=module(ROOT/'src/main/e1_frozen_slip_linear/train_e1.py','legacy_e1_extract')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True);seed(42)
    device=torch.device(device_name)
    encoder,prep,info=e1.load_slip_encoder(ROOT.parent/'SLIP',CKPT,device)
    assert info['checkpoint_sha256']==CKPT_HASH and info['trainable_parameters']==0
    attention_source=ROOT.parent/'SLIP/model_factory/ts_transformer.py'
    attention_text=attention_source.read_text()
    assert attention_text.count('if self.training else 0.0')>=3
    first=m['sessions'][0];probe=load_raw(first,400)
    probe_records=[e1.WindowRecord(x,y,first['athlete_id'],first['session_id'],int(i)) for x,y,i in zip(probe['x'][:2],probe['y'][:2],probe['start'][:2])]
    seed(42);a,apy,asy=e1.extract_tokens(encoder,prep,probe_records,PATCH,2,device)
    seed(777);b,bpy,bsy=e1.extract_tokens(encoder,prep,probe_records,PATCH,2,device)
    repeatability=dict(exact_equal=bool(np.array_equal(a,b)),max_abs_difference=float(np.max(np.abs(a-b))),
        relative_l2_difference=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12)),probe_windows=2,
        labels_equal=bool(np.array_equal(apy,bpy) and np.array_equal(asy,bsy)))
    assert repeatability['exact_equal'] and repeatability['labels_equal'],repeatability
    token_count=400//PATCH
    cm=dict(cache_version='slip_features_v2_four_patch_ablation_v1_20260914',source_manifest=str(MANIFEST),
        source_manifest_sha256=sha(MANIFEST),checkpoint=info,patch=PATCH,token_count=token_count,window=400,strides=[200,400],min_valid_fraction=.95,
        normalization='per-window/channel mean absolute + 1e-6',aggregation=f'channel mean, 6 x {token_count} -> {token_count} x 768',
        encoder_mode='eval',extraction_device=str(device),inference_attention_dropout=0.0,deterministic_algorithms=True,repeatability=repeatability,
        code_sha256=sha(__file__),extractor_sha256=sha(ROOT/'src/main/e1_frozen_slip_linear/train_e1.py'),
        attention_source=str(attention_source),attention_source_sha256=sha(attention_source),included_athletes=INCLUDED,
        excluded_athletes=EXCLUDED,files={})
    for row in m['sessions']:
        for role,stride in [('train',200),('eval',400)]:
            d=load_raw(row,stride)
            records=[e1.WindowRecord(x,y,row['athlete_id'],row['session_id'],int(i)) for x,y,i in zip(d['x'],d['y'],d['start'])]
            f,py,sy=e1.extract_tokens(encoder,prep,records,PATCH,4 if device.type=='cpu' else 32,device)
            assert f.shape==(len(records),token_count,768) and np.isfinite(f).all() and np.array_equal(sy,d['y'])
            key=row['slug']+'_'+role; path=CACHE/(key+'.npz')
            np.savez(path,x=f.transpose(0,2,1),y=sy,patch_y=py,t=d['t'],start=d['start'])
            cm['files'][key]=dict(path=str(path),sha256=sha(path),windows=len(records),source_npz_sha256=row['aligned_npz_sha256'])
    cm['elapsed_seconds']=time.time()-started;cm['tests']=gap_test();dump(CACHE/'manifest.json',cm)
    print(json.dumps(dict(cache='complete',elapsed=cm['elapsed_seconds'],files=len(cm['files'])),ensure_ascii=False),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['cpu','cuda:0'],default='cpu');args=ap.parse_args();prepare_cache(args.device)
