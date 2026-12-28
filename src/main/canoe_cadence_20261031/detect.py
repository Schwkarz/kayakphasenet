"""IMU-only cadence estimator. NK is never loaded by this program."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfiltfilt,periodogram,find_peaks,correlate,medfilt

CONFIG=dict(fs=100,band_hz=[0.20,2.0],cadence_search_hz=[0.25,1.75],window_s=20,step_s=2,
 median_filter_samples=5,minimum_gyro_std=.12,minimum_acf=.45,
 peak_prominence_std_fraction=.35,peak_distance_period_fraction=.60,
 cycle_definition='单桨完整动作周期；SPM=60/相邻同相位峰间隔，不乘2',
 version='imu-canoe-v1',deterministic=True,device='CPU scipy float64 (signal processing, no model inference)')

def estimate(seg,fs):
 n=len(seg); candidates=[]
 for axis in range(3):
  y=seg[:,axis]-np.mean(seg[:,axis]); std=np.std(y)
  if std<CONFIG['minimum_gyro_std']:continue
  f,p=periodogram(y,fs,nfft=8192)
  ac=correlate(y,y,mode='full',method='fft')[n-1:]/(np.dot(y,y)+1e-12)
  # Normalize by available pairs to reduce long-lag bias within the 20s window.
  ac=ac/(1-np.arange(n)/n)
  low,high=CONFIG['cadence_search_hz']
  band=(f>=low)&(f<=high)
  sp,_=find_peaks(p)
  sp=[i for i in sp if band[i]]
  sp=sorted(sp,key=lambda i:p[i],reverse=True)[:5]
  for i in sp:
   f0=f[i]; lag=int(round(fs/f0));lo=max(1,int(.88*lag));hi=min(n//2,int(1.12*lag)+1)
   lag=lo+np.argmax(ac[lo:hi]);f0=fs/lag
   conc=p[(f>=f0-.08)&(f<=f0+.08)].sum()/(p[band].sum()+1e-12)
   quality=float(ac[lag]); score=quality*np.sqrt(conc)
   peaks,pr=find_peaks(y,distance=max(1,int(.60*lag)),prominence=.35*std)
   intervals=np.diff(peaks)/fs
   valid=intervals[(intervals>=.60/f0)&(intervals<=1.60/f0)]
   if len(valid)<3:continue
   rate=60/np.median(valid)
   agreement=abs(rate/(60*f0)-1)
   score*=max(0,1-agreement)
   candidates.append((score,axis,rate,quality,f0,std,peaks,float(conc)))
 if not candidates:return None
 return max(candidates,key=lambda z:z[0])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);args=ap.parse_args()
 (args.input/'detector_config.json').write_text(json.dumps(CONFIG,ensure_ascii=False,indent=2))
 for wid in ['w1','w2','w3']:
  folder=args.input/wid;d=np.load(folder/'imu.npz');t=d['t'];g=d['gyro'];fs=100
  filt=np.column_stack([medfilt(g[:,j],5) for j in range(3)])
  filt=sosfiltfilt(butter(3,CONFIG['band_hz'],fs=fs,btype='bandpass',output='sos'),filt,axis=0)
  rows=[];pool=[];half=CONFIG['window_s']/2
  for c in np.arange(half,t[-1]-half,CONFIG['step_s']):
   i=int(round((c-half)*fs));r=estimate(filt[i:i+int(2*half*fs)],fs)
   row=dict(watch_time_s=c,imu_spm=np.nan,axis='',acf=np.nan,spectral_concentration=np.nan,gyro_std=np.nan,status='low_motion')
   if r:
    score,axis,rate,ac,f0,std,peaks,conc=r
    status='periodic' if ac>=CONFIG['minimum_acf'] else 'irregular'
    row.update(imu_spm=rate if status=='periodic' else np.nan,raw_spm=rate,axis='xyz'[axis],acf=ac,spectral_concentration=conc,gyro_std=std,status=status,spectral_spm=60*f0)
    # Center interval from each window owns its events; avoid window-overlap duplicate counts.
    if status=='periodic':
     pt=(peaks+i)/fs
     for v in pt[(pt>=c-1)&(pt<c+1)]:pool.append([v,axis,ac])
   rows.append(row)
  result=pd.DataFrame(rows);result.to_csv(folder/'imu_cadence_2s.csv',index=False)
  pd.DataFrame(pool,columns=['watch_time_s','axis_index','acf']).to_csv(folder/'candidate_events.csv',index=False)
  np.savez_compressed(folder/'filtered_gyro.npz',t=t,gyro=filt)
  print(wid,result.status.value_counts().to_dict(),result.imu_spm.describe().to_dict(),flush=True)

if __name__=='__main__':main()
