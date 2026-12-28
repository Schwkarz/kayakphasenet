"""GPS-only piecewise clock matching across NK recording gaps; no stroke rates used."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);args=ap.parse_args()
 audits=json.loads((args.input/'audit.json').read_text());allblocks=[]
 for wid in ['w1','w2','w3']:
  folder=args.input/wid;p=pd.read_csv(folder/'packets.csv');nk=pd.read_csv(folder/'nk_raw.csv')
  wt=p.watch_time_s.to_numpy();nt=nk.nk_time_s.to_numpy()
  scales=np.array([111320*np.cos(np.deg2rad(31.11)),111320])
  wxy=p[['lon','lat']].to_numpy()*scales;nxy=nk[['lon','lat']].to_numpy()*scales
  # ≥6 s is a timestamp gap, not a condition based on the target cadence.
  group=np.r_[0,np.cumsum(np.diff(nt)>=6)]
  # NK may continue after the watch stops; do not force its tail into the watch recording.
  offsets=np.arange(0,np.ceil(wt[-1]-nt[0])+1,1.)
  groups=[np.where(group==j)[0] for j in np.unique(group)]
  costs=[]
  def residual(off,ix):
   qt=nt[ix]+off
   xx=np.column_stack([np.interp(qt,wt,wxy[:,j]) for j in range(2)])
   return np.linalg.norm(xx-nxy[ix],axis=1)
  for ix in groups:
   c=[]
   for o in offsets:
    err=residual(o,ix)
    c.append(np.mean(np.minimum(err,100)**2)*min(20,len(ix)))
   costs.append(np.array(c))
  # Offsets may increase when NK recording omits elapsed wall time; 2s tolerance for GPS jitter.
  dp=costs[0].copy();backs=[]
  for c in costs[1:]:
   adjusted=dp-.05*offsets
   prefix=np.minimum.accumulate(adjusted);best=np.zeros(len(dp),int);j=0
   for k in range(len(dp)):
    if adjusted[k]<adjusted[j]:j=k
    best[k]=j
   kk=np.minimum(np.arange(len(dp))+2,len(dp)-1)
   backs.append(best[kk]);dp=c+prefix[kk]+.05*offsets
  k=int(np.argmin(dp));ks=[k]
  for back in backs[::-1]:k=int(back[k]);ks.append(k)
  ks=ks[::-1];mapped=np.zeros(len(nt));errs=np.zeros(len(nt));records=[]
  for j,(ix,k) in enumerate(zip(groups,ks)):
   coarse=offsets[k]
   f=minimize_scalar(lambda o:np.mean(np.minimum(residual(o,ix),100)**2),bounds=(coarse-1.5,coarse+1.5),method='bounded')
   off=float(f.x);mapped[ix]=nt[ix]+off;errs[ix]=residual(off,ix)
   rec=dict(watch=wid,block=j+1,nk_start_s=float(nt[ix[0]]),nk_end_s=float(nt[ix[-1]]),watch_start_s=float(mapped[ix[0]]),watch_end_s=float(mapped[ix[-1]]),offset_s=off,rows=len(ix),gps_median_m=float(np.median(errs[ix])),gps_p90_m=float(np.percentile(errs[ix],90)))
   records.append(rec);allblocks.append(rec)
  nk['watch_time_s']=mapped;nk['gps_separation_m']=errs;nk['block']=group+1
  nk['inside_watch_record']=(mapped>=wt[0])&(mapped<=wt[-1])
  nk['watch_speed_mps']=np.interp(mapped,wt,p.speed_mps)
  nk.to_csv(folder/'nk_gps_matched.csv',index=False)
  pd.DataFrame(records).to_csv(folder/'alignment_blocks.csv',index=False)
  audits[wid]['piecewise_alignment']=dict(blocks=len(groups),gps_median_m=float(np.median(errs)),gps_p90_m=float(np.percentile(errs,90)),speed_correlation=float(np.corrcoef(nk.watch_speed_mps,nk.nk_speed_mps)[0,1]),watch_start_s=float(mapped[0]),watch_end_s=float(mapped[-1]),offset_start_s=records[0]['offset_s'],offset_end_s=records[-1]['offset_s'],nonmonotonic_pairs=int(np.sum(np.diff(mapped)<=0)))
  print(wid,json.dumps(audits[wid]['piecewise_alignment']),flush=True)
 (args.input/'audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2))
 pd.DataFrame(allblocks).to_csv(args.input/'alignment_blocks_all.csv',index=False)

if __name__=='__main__':main()
