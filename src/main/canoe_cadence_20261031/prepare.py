"""Read-only raw parsing, packet-clock reconstruction, GPS-only alignment."""
from pathlib import Path
import argparse, csv, hashlib, json, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

PAIRS = {
 'w1': dict(color='白色',side='左',wrist='右',nk='橙色',session='training-session01'),
 'w2': dict(color='红色',side='右',wrist='左',nk='黄色',session='training-session02'),
 'w3': dict(color='蓝色',side='右',wrist='左',nk='黑色',session='training-session03'),
}

def parse_time(s):
 h,m,s=map(float,s.split(':')); return h*3600+m*60+s

def read_nk(path):
 lines=path.read_text(encoding='utf-8-sig').splitlines()
 i=lines.index('Per-Stroke Data:')+2
 rows=list(csv.DictReader([lines[i]]+lines[i+2:]))
 out=[]
 for r in rows:
  if not r.get('Elapsed Time'): continue
  out.append([parse_time(r['Elapsed Time'])]+[float(r[k]) for k in ['Stroke Rate','Total Strokes','Speed (GPS)','Distance (GPS)','GPS Lon.','GPS Lat.']])
 return pd.DataFrame(out,columns=['nk_time_s','nk_spm','nk_count','nk_speed_mps','nk_distance_m','lon','lat'])

def read_watch(path):
 meta=json.loads(path.with_suffix('.json').read_text())
 t=[]; a=[]; g=[]; at=[]; gt=[]; packets=[]; prev=0.; bad=0
 for line in path.open():
  d=json.loads(line); end=(d['timestamp']-meta['startedAt'])/1000
  if end<=prev: bad+=1; continue
  loc=d.get('location') or [np.nan,np.nan]
  packets.append([end,d.get('speedMps',np.nan),*loc,d.get('heartRate',np.nan),len(d['accelData']),len(d['gyroData'])])
  for key,values,times in [('accelData',a,at),('gyroData',g,gt)]:
   x=np.asarray([[v['x'],v['y'],v['z']] for v in d[key]],float)
   if len(x):
    values.append(x); times.append(np.linspace(prev,end,len(x),endpoint=False))
  prev=end
 grid=np.arange(0,prev,0.01)
 arrays=[]
 for x,tx in [(a,at),(g,gt)]:
  x=np.concatenate(x);tx=np.concatenate(tx)
  arrays.append(np.column_stack([np.interp(grid,tx,x[:,j]) for j in range(3)]))
 p=pd.DataFrame(packets,columns=['watch_time_s','speed_mps','lon','lat','hr','n_acc','n_gyro'])
 audit=dict(duration_s=float(prev),packets=len(p),acc_samples=int(p.n_acc.sum()),gyro_samples=int(p.n_gyro.sum()),
  actual_gyro_hz=float(p.n_gyro.sum()/prev),nonmonotone_packets=bad,packet_gap_max_s=float(np.max(np.diff(np.r_[0,p.watch_time_s]))),
  start_epoch_ms=meta['startedAt'],clock_invalid=meta['startedAt']<1e12,
  reconstruction='均匀分布于相邻数据包时间戳之间，再重采样至100Hz',fs=100.)
 return grid,arrays[0],arrays[1],p,audit

def align(p,nk,out):
 # NK elapsed time can start at any offset; fit one constant using coordinates only.
 nt=nk.nk_time_s.to_numpy(); wt=p.watch_time_s.to_numpy()
 cos=np.cos(np.deg2rad(31.11)); scales=np.array([111320*cos,111320])
 nxy=nk[['lon','lat']].to_numpy()*scales
 wxy=p[['lon','lat']].to_numpy()*scales
 def objective(off,ix=None):
  ix=np.arange(len(nt)) if ix is None else ix
  qt=nt[ix]+off; ok=(qt>=wt[0])&(qt<=wt[-1])
  if ok.mean()<0.98:return 1e6+1e3*(1-ok.mean())
  xx=np.column_stack([np.interp(qt,wt,wxy[:,j]) for j in range(2)])
  ds=np.linalg.norm(xx-nxy[ix],axis=1)
  return np.mean(np.sort(ds[ok])[:int(ok.sum()*.9)])
 offsets=np.arange(-nt[-1]+60,wt[-1]-60,1.)
 costs=np.array([objective(o) for o in offsets])
 b=offsets[np.argmin(costs)]
 fit=minimize_scalar(objective,bounds=(b-2,b+2),method='bounded',options={'xatol':.005})
 off=float(fit.x)
 check=[]
 for ix in np.array_split(np.arange(len(nt)),3):
  f=minimize_scalar(lambda z:objective(z,ix),bounds=(off-20,off+20),method='bounded')
  check.append(float(f.x))
 qt=nt+off
 xx=np.column_stack([np.interp(qt,wt,wxy[:,j]) for j in range(2)])
 err=np.linalg.norm(xx-nxy,axis=1)
 nk=nk.copy(); nk['watch_time_s']=qt; nk['watch_speed_mps']=np.interp(qt,wt,p.speed_mps)
 nk['gps_separation_m']=err
 nk.to_csv(out/'nk_aligned.csv',index=False)
 pd.DataFrame({'offset_s':offsets,'gps_trimmed_mean_m':costs}).to_csv(out/'alignment_search.csv',index=False)
 return dict(offset_s=off,gps_median_m=float(np.median(err)),gps_p90_m=float(np.percentile(err,90)),third_offsets_s=check,
  speed_correlation=float(np.corrcoef(nk.watch_speed_mps,nk.nk_speed_mps)[0,1]),
  alignment_source='GPS坐标；不读取桨频',nk_start_watch_s=float(qt[0]),nk_end_watch_s=float(qt[-1]))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 args.output.mkdir(parents=True,exist_ok=True)
 inventory=[]
 for path in sorted(args.input.rglob('*')):
  if path.is_file() and path.suffix in ['.json','.jsonl','.csv']:
   inventory.append(dict(path=str(path.relative_to(args.input)),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 (args.output/'raw_manifest.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2))
 audits={}
 for wid,info in PAIRS.items():
  folder=args.output/wid;folder.mkdir(exist_ok=True)
  t,a,g,p,audit=read_watch(args.input/wid/(info['session']+'.jsonl'))
  np.savez_compressed(folder/'imu.npz',t=t,acc=a,gyro=g,fs=100.)
  p.to_csv(folder/'packets.csv',index=False)
  nk=read_nk(next((args.input/'nk表'/info['nk']).glob('*.csv')))
  nk.to_csv(folder/'nk_raw.csv',index=False)
  audit.update(info);audit['alignment']=align(p,nk,folder);audits[wid]=audit
  print(wid,json.dumps(audit,ensure_ascii=False),flush=True)
 (args.output/'audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
