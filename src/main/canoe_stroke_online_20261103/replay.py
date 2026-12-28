"""Causal IMU-only prototype. This module never reads NK or GPS."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('canoe_original',ROOT/'src/main/canoe_cadence_20261031/detect.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
CONFIG=dict(fs=100,median_samples=5,filter_order=3,band_hz=[.2,2.],guide_window_s=12,
    guide_step_s=2,minimum_acf=.45,minimum_std=.12,arm_negative_std=.20,
    minimum_peak_std=.35,confirmation_drop_std=.35,minimum_confirmation_s=.08,
    interval_period_range=[.60,1.60],absolute_period_range_s=[60/105,4.],
    axis_reacquire_periods=2,axis_reacquire_minimum_s=4,guide_expiry_s=6,
    display_median_intervals=3,display_expiry_periods=1.8,display_expiry_min_s=3,
    display_expiry_max_s=6,filter='causal trailing median + one-pass Butterworth SOS',
    device='CPU SciPy float64; deterministic DSP, no neural inference',seed=None,checkpoint=None,
    tuning='one fixed prototype, all three athletes; no NK-based parameter search')

def causal_filter(gyro):
    x=np.pad(np.asarray(gyro,dtype=np.float64),((4,0),(0,0)),mode='edge')
    m=np.median(np.lib.stride_tricks.sliding_window_view(x,5,axis=0),axis=-1)
    return sosfilt(butter(3,[.2,2.],fs=100,btype='bandpass',output='sos'),m,axis=0)

def sample_availability(t,packets):
    """Exact right interpolation support availability under frozen packet reconstruction."""
    times=[];available=[];previous=0.
    for r in packets.itertuples():
        end=float(r.watch_time_s);n=int(r.n_gyro)
        if n:
            times.append(np.linspace(previous,end,n,endpoint=False));available.append(np.full(n,end))
        previous=end
    st=np.concatenate(times);av=np.concatenate(available)
    indices=np.minimum(np.searchsorted(st,t,side='left'),len(st)-1)
    result=av[indices]
    assert np.all(result>=t-1e-8) and np.all(np.diff(result)>=0)
    return result

def replay(gyro,available=None):
    y=causal_filter(gyro);n=len(y);t=np.arange(n)/100
    if available is None:available=t.copy()
    axis=None;period=None;std=None;last_good=-np.inf;anchor=None
    armed=False;peak_idx=None;peak_value=-np.inf;history=[]
    events=[];guides=[];updates=[];candidate_id=0
    for i in range(n):
        now=t[i]
        if i>=1199 and (i-1199)%200==0:
            r=original.estimate(y[i-1199:i+1],100)
            good=r is not None and r[3]>=.45
            guides.append(dict(sample_end_s=now,publish_s=float(available[i]),
                spm=float(r[2]) if good else np.nan,axis='xyz'[r[1]] if r else '',
                acf=float(r[3]) if r else np.nan,status='periodic' if good else 'invalid'))
            if good:
                score,new_axis,rate,ac,f0,new_std,peaks,conc=r
                reacquire=axis is None or (anchor is not None and now-t[anchor]>max(4,2*period))
                if reacquire:
                    axis=new_axis;period=1/f0;anchor=None;history=[]
                    armed=False;peak_idx=None;peak_value=-np.inf
                elif not history:period=1/f0
                std=float(np.std(y[i-1199:i+1,axis]));last_good=now
        if axis is None:continue
        if now-last_good>6:
            axis=None;anchor=None;history=[];armed=False;peak_idx=None
            continue
        value=y[i,axis]
        if not armed:
            if value<-.20*std:
                armed=True;peak_idx=i;peak_value=value
            continue
        if value>peak_value:
            peak_value=value;peak_idx=i
        if peak_value<.35*std or i-peak_idx<8 or peak_value-value<.35*std:continue
        candidate_id+=1
        row=dict(candidate_id=candidate_id,axis='xyz'[axis],peak_sample_s=t[peak_idx],
            confirmation_sample_s=now,publish_s=float(available[i]),
            confirm_after_peak_s=now-t[peak_idx],packet_wait_s=float(available[i]-now),
            period_hint_s=period,interval_s=np.nan,raw_spm=np.nan,display_spm=np.nan,
            status='anchor',expiry_s=np.nan)
        if anchor is None:anchor=peak_idx
        else:
            dt=t[peak_idx]-t[anchor];row['interval_s']=dt
            if dt<max(60/105,.60*period):row['status']='too_short'
            elif dt>min(4.,1.60*period):
                row['status']='gap_reset';anchor=peak_idx;history=[]
            else:
                anchor=peak_idx;history=(history+[dt])[-3:];period=float(np.median(history))
                expiry=float(available[i]+np.clip(1.8*period,3,6))
                row.update(raw_spm=60/dt,display_spm=60/period,status='stroke',expiry_s=expiry)
                updates.append(dict(publish_s=float(available[i]),raw_spm=60/dt,display_spm=60/period,
                    expiry_s=expiry,peak_sample_s=t[peak_idx],confirmation_sample_s=now,
                    interval_s=dt,axis='xyz'[axis],candidate_id=candidate_id))
        events.append(row);armed=False;peak_idx=None;peak_value=-np.inf
    return (pd.DataFrame(events),pd.DataFrame(updates),pd.DataFrame(guides),y)

def held_values(updates,query,column,expiry_column='expiry_s',max_age=None):
    result=np.full(len(query),np.nan)
    if len(updates)==0:return result
    times=updates.publish_s.to_numpy();idx=np.searchsorted(times,query,side='right')-1
    ok=idx>=0;safe=np.maximum(idx,0)
    if max_age is not None:ok &= query-times[safe]<=max_age
    if expiry_column:ok &= query<=updates[expiry_column].to_numpy()[safe]
    vals=updates[column].to_numpy();result[ok]=vals[safe[ok]]
    return result
