from pathlib import Path
import sys,numpy as np, json,hashlib
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'runs/canoe_fusion_realtime_v1'
sys.path.insert(0,str(ROOT/'src/main/canoe_cadence_20261031'))
sys.path.insert(0,str(ROOT/'src/main/canoe_stroke_online_20261103'))
from prepare import PAIRS,read_watch
from replay import sample_availability,causal_filter
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
manifest={}
for w,p in PAIRS.items():
    raw=ROOT/'数据/20261030'/w/(p['session']+'.jsonl')
    t,a,g,pkt,audit=read_watch(raw)
    av=sample_availability(t,pkt)
    pkt.n_gyro=pkt.n_acc
    assert np.array_equal(av,sample_availability(t,pkt))
    old=ROOT/f'runs/20261103_canoe_stroke_online_v1/artifacts/{w}_causal.npz'
    ref=np.load(old)
    assert np.allclose(causal_filter(g),ref['gyro'],rtol=1e-10,atol=1e-9)
    assert np.array_equal(av,ref['available_s'])
    np.savez(OUT/f'{w}_input.npz',gyro=g,accel=a,available=av)
    manifest[w]=dict(audit=audit,hashes={str(f.relative_to(ROOT)):digest(f) for f in [raw,raw.with_suffix('.json'),old,OUT/f'{w}_input.npz']})
    print(w,len(g),np.median(np.linalg.norm(a,axis=1)),len(np.unique(av)),flush=True)
(OUT/'inputs.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
