from pathlib import Path
import sys,hashlib,time,json,platform
from fusion import Fusion
import scipy,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'runs/canoe_fusion_realtime_v1'
def main():
    rows=[]
    for w in ['w1','w2','w3']:
        d=np.load(OUT/f'{w}_input.npz')
        g,a,av=d['gyro'],d['accel'],d['available']
        edges=np.r_[0,np.flatnonzero(np.diff(av))+1,len(av)]
        for mode in ['base','phase','litegyro','light','guarded']:
            pre=OUT/f'{w}_{mode}'
            callbacks=[];events=[];resets=[];updates=[];times=[]
            f=Fusion(mode,callbacks.append,events.append,resets.append)
            for l,h in zip(edges,edges[1:]):
                start=time.process_time_ns()
                u=f.feed(g[l:h],a[l:h],av[l])
                times.append((time.process_time_ns()-start)/1e6)
                updates.extend(u)
            assert callbacks==[r for r in updates if r['kind']=='stroke']
            if mode=='base':
                old=pd.read_csv(ROOT/f'runs/20261216_canoe_derivative_v1/{w}_guard100.csv')
                new=pd.DataFrame(updates)
                pd.testing.assert_frame_equal(new[old.columns],old,check_dtype=False,atol=1e-7,rtol=1e-8)
            for suffix,log in [('',updates),('_events',events),('_resets',resets)]:
                pd.DataFrame(log).to_csv(str(pre)+suffix+'.csv',index=False)
            row=dict(watch=w,mode=mode,packets=len(times),callbacks=len(callbacks),cpu_ms_100_samples=sum(times)*100/len(g),
                     p95_packet_ms=np.quantile(times,.95),ring_bytes=f.ring.nbytes+(0 if f.ah is None else f.ah.nbytes),
                     checked=f.checked,lifted=f.lifted,tightened=f.tightened)
            rows.append(row);print(row,flush=True)
            pd.DataFrame(rows).to_csv(OUT/'runtime.csv',index=False)
    files=[*Path(__file__).parent.glob('*.py'),ROOT/'src/main/canoe_derivative_20261216/online.py',ROOT/'src/main/canoe_derivative_20261216/tracker.py',OUT/'inputs.json']
    record=dict(device='CPU deterministic DSP (no model)',host=platform.platform(),precision='float64',python=sys.version,
                numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
                sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT/'run.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':main()
