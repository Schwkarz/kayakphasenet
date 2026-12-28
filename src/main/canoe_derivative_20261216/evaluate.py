from replay import ROOT, OUT, SRC
import numpy as np
import pandas as pd
import hashlib,json,sys,scipy
from pathlib import Path

grid=ROOT/'outputs/canoe_cadence_all_comparisons/aligned_2s.csv'
data=pd.read_csv(grid)
data=data[data.eligible].copy()
assert len(data)==1799
stats=[]
lat=[]
sources=[grid,*Path(__file__).parent.glob('*.py')]
for w in ['w1','w2','w3']:
    flag=data.watch==w
    t=data.loc[flag,'watch_time_s'].values
    sources.append(SRC/f'{w}_causal.npz')
    for mode in ['v3','drop100','der105','der100','guard100','guard105']:
        path=OUT/f'{w}_{mode}.csv' if mode!='v3' else ROOT/f'runs/20261106_canoe_causal_reacquire_v3/predictions/{w}_axis_updates.csv'
        if mode=='v3':sources.append(path)
        u=pd.read_csv(path)
        inds=np.searchsorted(u.publish_s,t,side='right')-1
        valid=(inds>=0)&(t<=u.expiry_s.values[inds])
        for col in ['raw','display']:
            val=np.where(valid,u[col+'_spm'].values[inds],np.nan)
            if mode=='v3':assert np.allclose(data.loc[flag,'v3_axis'+('_raw' if col=='raw' else '')],val,equal_nan=True)
            data.loc[flag,mode+'_'+col]=val
        e=u[u.kind=='stroke'].copy()
        lat.append(pd.DataFrame(dict(watch=w,mode=mode,decision=e.sample_s-e.peak_sample_s,packet_wait=e.publish_s-e.sample_s,total=e.publish_s-e.peak_sample_s)))
l=pd.concat(lat)
ls=l.groupby('mode')[['decision','packet_wait','total']].quantile([.5,.95])
print(ls)
ls.to_csv(OUT/'latency.csv')
data.to_csv(OUT/'evaluation.csv',index=False)
methods=[m+'_'+v for m in ['v3','drop100','der105','der100','guard100','guard105'] for v in ['raw','display']]
for group,p in [('all',data),*data.groupby('watch'),('W1_known',data[(data.watch=='w1')&data.watch_time_s.between(684,720)])]:
    common=p[methods].notna().all(axis=1)
    for m in methods:
        y=p[m];ref=p.nk_nearest_spm
        err=(y-ref).abs();ratio=y/ref
        stats.append(dict(group=group,method=m,n=len(p),valid=y.count(),coverage=100*y.notna().mean(),mae=err.mean(),mape=(err/ref).mean()*100,half=ratio.between(.45,.60).sum(),double=ratio.between(1.7,2.3).sum(),large5=(err>5).sum(),common=common.sum(),common_mape=(err[common]/ref[common]).mean()*100))
s=pd.DataFrame(stats)
print(s[(s.group=='all')|s.method.isin(['v3_raw','der100_raw'])].round(4).to_string(index=False))
print('changed 105 to 100',(~np.isclose(data.der105_raw,data.der100_raw,equal_nan=True)).sum())
s.to_csv(OUT/'metrics.csv',index=False)
(OUT/'record.json').write_text(json.dumps(dict(device='CPU causal DSP, float64, no model',versions=[sys.version,np.__version__,scipy.__version__,pd.__version__],source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},cap_spm=100,derivative='four consecutive falling samples and drop >= 0.06 sigma',input='frozen 100 Hz causally filtered gyro and recorded availability',count='C1, 1 per cycle',reference='ICF Sprint Coaching Manual ch. 15, 26 https://www.canoeicf.com/sites/default/files/icf_canoe_sprint_coaching_manual_2-3.pdf'),indent=2))
