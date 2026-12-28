from pathlib import Path
import numpy as np
import pandas as pd
import time,json,hashlib,sys
from online import Watch
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'runs/20261216_canoe_derivative_v1'
SRC=ROOT/'runs/20261103_canoe_stroke_online_v1/artifacts'
def replay(w,mode,cap,derivative):
    d=np.load(SRC/f'{w}_causal.npz')
    g=d['gyro'];av=d['available_s']
    watch=Watch(cap,derivative,True,guarded=mode.startswith('guard'))
    updates=[]
    starts=np.r_[0,np.flatnonzero(np.diff(av))+1,len(g)]
    for a,b in zip(starts[:-1],starts[1:]):
        updates.extend(watch.feed(g[a:b],av[a],filtered=True))
    u=pd.DataFrame(updates)
    assert (u.raw_spm.dropna()<=cap+1e-8).all()
    assert (u.publish_s>=u.sample_s-1e-7).all()
    assert u.publish_s.is_monotonic_increasing
    assert np.allclose(u.raw_spm.dropna(),60/u.interval_s.dropna())
    u.to_csv(OUT/f'{w}_{mode}.csv',index=False)
    print(w,mode,len(starts)-1,len(u),flush=True)

if __name__=='__main__':
    for w in ['w1','w2','w3']:
        for mode,cap,der in [('drop100',100,False),('der100',100,True),('der105',105,True),('guard100',100,True),('guard105',105,True)]:
            if sys.argv[1:] and mode not in sys.argv[1:]:continue
            replay(w,mode,cap,der)
