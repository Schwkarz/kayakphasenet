"""Independent checks on inputs, cadence math, time support and numeric summaries."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
from detect import estimate

root=Path(sys.argv[1]);checks={}
for rate in [20.,25.,40.,60.,90.]:
 t=np.arange(2000)/100;f=rate/60
 wave=np.sin(2*np.pi*f*t)+.25*np.sin(4*np.pi*f*t+.3)
 seg=np.column_stack([wave,.8*np.sin(2*np.pi*f*t+.6),.4*np.sin(2*np.pi*f*t+1.2)])
 r=estimate(seg,100)
 assert r is not None and abs(r[2]-rate)<.7,(rate,r)
 checks[f'synthetic_{rate:g}_spm']=r[2]
assert estimate(np.zeros((2000,3)),100) is None
checks['zero_motion_no_rate']=True
summ=pd.read_csv(root/'summary.csv')
for _,s in summ.iterrows():
 p=pd.read_csv(root/s.watch/'comparison_2s.csv');q=p[p.primary];n=pd.read_csv(root/s.watch/'nk_gps_matched.csv')
 assert q.watch_time_s.diff().dropna().min()>=20
 assert q.active.all() and q.alignment_valid.all() and q.imu_spm.notna().all()
 e=q.imu_spm.to_numpy()-q.nk_spm.to_numpy()
 assert abs(np.mean(abs(e))-s.mae_spm)<1e-10
 assert abs(np.sqrt(np.mean(e*e))-s.rmse_spm)<1e-10
 assert len(q)==s.n_windows
 assert (np.diff(n.watch_time_s)>0).all()
 checks[s.watch]=dict(primary_windows=len(q),mae_recomputed=float(np.mean(abs(e))),monotonic_gps_mapping=True)
checks['all_passed']=True
(root/'verification.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
