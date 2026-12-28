"""Diagnostic of the largest spectral peak alone, independent of the event tracker."""
import numpy as np
import pandas as pd
from replay import OUT, ROOT, SRC
p=pd.read_csv(ROOT/'outputs/canoe_cadence_all_comparisons/aligned_2s.csv')
rows=[]
for watch, group in p[p.eligible].groupby('watch'):
    f=np.load(SRC/f'{watch}_causal.npz')
    g=f['gyro']; available=f['available_s']
    freq=np.fft.rfftfreq(8192,.01)*60
    for r in group.itertuples():
        end=np.searchsorted(available,r.watch_time_s,side='right')
        seg=g[end-1200:end]
        if len(seg)!=1200:continue
        y=seg[:,np.argmax(seg.std(axis=0))]
        power=abs(np.fft.rfft(y-y.mean(),8192))**2
        row=dict(watch=watch,t=r.watch_time_s,nk=r.nk_nearest_spm)
        for cap in [180,105,100]:
            row[str(cap)]=freq[np.argmax(np.where((freq>=15)&(freq<=cap),power,-1))]
        rows.append(row)
d=pd.DataFrame(rows)
for c in ['180','105','100']:
    print(c,len(d), (d[c]/d.nk).between(1.7,2.3).sum(), (d[c]!=d['100']).sum())
d.to_csv(OUT/'fft_only.csv',index=False)
