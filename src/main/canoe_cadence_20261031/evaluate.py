"""Summarize frozen IMU predictions against GPS-matched NK export."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd

def metrics(df):
 e=df.imu_spm-df.nk_spm
 return dict(n_windows=int(len(df)),imu_mean_spm=float(df.imu_spm.mean()),nk_mean_spm=float(df.nk_spm.mean()),
  bias_spm=float(e.mean()),mae_spm=float(e.abs().mean()),rmse_spm=float(np.sqrt(np.mean(e**2))),
  within_2_spm_pct=float(100*np.mean(e.abs()<=2)),within_5_spm_pct=float(100*np.mean(e.abs()<=5)),
  correlation=float(df[['imu_spm','nk_spm']].corr().iloc[0,1]),p95_abs_error_spm=float(np.percentile(e.abs(),95)) if len(df) else None)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);args=ap.parse_args()
 audits=json.loads((args.input/'audit.json').read_text());summaries=[];allpairs=[];allsegments=[]
 for wid in ['w1','w2','w3']:
  folder=args.input/wid;pred=pd.read_csv(folder/'imu_cadence_2s.csv');nk=pd.read_csv(folder/'nk_gps_matched.csv');p=pd.read_csv(folder/'packets.csv');blocks=pd.read_csv(folder/'alignment_blocks.csv')
  pred['watch']=wid;pred['nk_spm']=np.nan;pred['nk_count_spm']=np.nan;pred['block']=np.nan;pred['nk_rows']=0;pred['alignment_valid']=False
  pred['speed_mps']=[p.loc[p.watch_time_s.between(t-10,t+10),'speed_mps'].median() for t in pred.watch_time_s]
  pred['active']=pred.speed_mps>=1.5
  for _,b in blocks.iterrows():
   if b.gps_p90_m>15 or b.rows<5:continue
   ids=pred.index[(pred.watch_time_s-10>=b.watch_start_s)&(pred.watch_time_s+10<=b.watch_end_s)]
   n=nk[nk.block==b.block]
   for idx in ids:
    t=pred.at[idx,'watch_time_s'];part=n[n.watch_time_s.between(t-10,t+10)]
    if len(part)<4:continue
    pred.loc[idx,['nk_spm','nk_count_spm','block','nk_rows','alignment_valid']]=[part.nk_spm.median(),len(part)*3,int(b.block),len(part),True]
  pred['paired']=pred.alignment_valid & pred.imu_spm.notna()
  pred['primary']=pred.paired & pred.active & (np.mod(pred.watch_time_s-10,20)==0)
  pred['difference_spm']=pred.imu_spm-pred.nk_spm
  pred.to_csv(folder/'comparison_2s.csv',index=False);allpairs.append(pred)
  active=pred[pred.active];valid=active[active.imu_spm.notna()]
  eligibility=pred.alignment_valid & pred.active & (np.mod(pred.watch_time_s-10,20)==0)
  s=dict(watch=wid,**{k:audits[wid][k] for k in ['color','side','wrist','nk','duration_s','actual_gyro_hz']},
   active_duration_s=int(len(active)*2),imu_periodic_duration_s=int(len(valid)*2),active_coverage_pct=float(100*len(valid)/len(active)),
   full_active_imu_mean_spm=float(valid.imu_spm.mean()),full_active_imu_median_spm=float(valid.imu_spm.median()),
   full_active_imu_p10_spm=float(valid.imu_spm.quantile(.1)),full_active_imu_p90_spm=float(valid.imu_spm.quantile(.9)),
   nk_raw_rows=len(nk),nk_export_mean_spm=float(nk.nk_spm.mean()),matched_window_candidates=int(eligibility.sum()),
   comparison_coverage_pct=float(100*pred.primary.sum()/eligibility.sum()) if eligibility.sum() else None,
   **metrics(pred[pred.primary]))
  summaries.append(s)
  # Fixed 60s blocks across the original watch time; every block retained.
  pred['minute']=np.floor(pred.watch_time_s/60).astype(int)
  seg=[]
  for minute,sub in pred.groupby('minute'):
   v=sub[sub.active & sub.imu_spm.notna()]
   c=sub[sub.active & sub.paired]
   seg.append(dict(watch=wid,start_s=int(minute*60),end_s=int((minute+1)*60),active_s=int(2*sub.active.sum()),valid_imu_s=int(2*len(v)),
    imu_spm=float(v.imu_spm.median()),nk_spm=float(c.nk_spm.median()),speed_mps=float(sub.speed_mps.median()),paired_s=int(2*len(c))))
  sd=pd.DataFrame(seg);sd.to_csv(folder/'minute_summary.csv',index=False);allsegments.append(sd)
  print(json.dumps(s,ensure_ascii=False),flush=True)
 pd.DataFrame(summaries).to_csv(args.input/'summary.csv',index=False)
 pd.concat(allpairs).to_csv(args.input/'comparison_all.csv',index=False)
 pd.concat(allsegments).to_csv(args.input/'minute_summary_all.csv',index=False)
 (args.input/'metrics.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
