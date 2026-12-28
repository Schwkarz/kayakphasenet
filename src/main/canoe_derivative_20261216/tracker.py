"""Derived from 20261106 V3. Bounds apply before FFT ranking, after ACF refinement and to events."""
from collections import deque
import numpy as np
from scipy.signal import periodogram, correlate, find_peaks

def reference(seg, cap):
    n=len(seg);out=[]
    for axis in range(3):
        y=seg[:,axis]-seg[:,axis].mean();std=float(y.std());best=None
        if std<.12:out.append(None);continue
        ys=float(y.std());f,p=periodogram(y,100,nfft=8192)
        ac=correlate(y,y,mode='full',method='fft')[n-1:]/(np.dot(y,y)+1e-12)
        ac=ac/(1-np.arange(n)/n);band=(f>=.25)&(f<=cap/60)
        indices,_=find_peaks(p);indices=sorted([i for i in indices if band[i]],key=lambda i:p[i],reverse=True)[:5]
        for k in indices:
            lag=int(round(100/f[k]));lo=max(int(np.ceil(6000/cap)),int(.88*lag));hi=min(n//2,int(1.12*lag)+1)
            if hi<=lo:continue
            lag=lo+int(np.argmax(ac[lo:hi]));freq=100/lag
            conc=p[(f>=freq-.08)&(f<=freq+.08)].sum()/(p[band].sum()+1e-12)
            peaks,_=find_peaks(y,distance=max(1,int(.6*lag)),prominence=.35*ys)
            dt=np.diff(peaks)/100;v=dt[(dt>=max(60/cap,.6/freq))&(dt<=1.6/freq)]
            if len(v)<3:continue
            period=float(np.median(v));agreement=abs((1/period)/freq-1)
            score=float(ac[lag]*np.sqrt(conc)*max(0,1-agreement))
            r=dict(axis=axis,score=score,acf=float(ac[lag]),period=period,std=std,
                spectral_period=1/freq,concentration=float(conc))
            if best is None or r['score']>best['score']:best=r
        out.append(best)
    return out

def reliable(r,threshold=.60):return r is not None and r['acf']>=threshold

class Tracker:
    def __init__(self,cap):
        self.cap=cap
        self.axis=None;self.period=None;self.anchor=None;self.history=[]
        self.last_display=None;self.refs=[None]*3;self.last_good=-np.inf;self.last_switch=-np.inf
        self.buffers=[deque(maxlen=48) for _ in range(3)];self.pending=None;self.pending_count=0
        self.switch_axis=None;self.switch_count=0;self.events=[];self.updates=[];self.resets=[]

    def chain(self,axis,period,now):
        peaks=[r['peak'] for r in self.buffers[axis] if now-r['time']<=12]
        if len(peaks)<3:return []
        # Select actual confirmed peaks at the proposed period, never synthesize missing events.
        for last in reversed(peaks[-3:]):
            chain=[last]
            for _ in range(3):
                prev=[v for v in peaks if v<chain[0] and max(60/self.cap-1e-10,.75*period)<=chain[0]-v<=1.25*period]
                if not prev:break
                chain.insert(0,min(prev,key=lambda v:abs(chain[0]-v-period)))
            if len(chain)>=3 and abs(np.median(np.diff(chain))/period-1)<=.20:return chain
        return []

    def reset(self,axis,period,r,reason,chain=None):
        before=self.axis;old=self.period;self.axis=axis;self.period=period;self.history=[];self.last_display=None
        self.anchor=chain[-1] if chain else None
        self.last_switch=r['time'];self.pending=None;self.pending_count=0;self.switch_axis=None;self.switch_count=0
        self.resets.append(dict(sample_s=r['time'],publish_s=r['publish'],reason=reason,
            old_axis=before,new_axis=axis,old_period_s=old,new_period_s=period,
            evidence_peaks=';'.join(f'{p:.2f}' for p in (chain or []))))
        self.updates.append(dict(sample_s=r['time'],publish_s=r['publish'],raw_spm=np.nan,
            display_spm=np.nan,expiry_s=r['publish'],kind=reason,axis=axis))

    def feed(self,r):
        now=r['time']
        for b in self.buffers:
            while b and now-b[0]['time']>12:b.popleft()
        if r['kind']=='guide':
            self.refs=r['refs'];good=[v for v in self.refs if reliable(v,.45)]
            if not good:
                self.pending=None;self.pending_count=0;self.switch_axis=None;self.switch_count=0
                if self.axis is not None and now-self.last_good>6:
                    self.reset(None,None,r,'lost_reference')
                return
            best=max(good,key=lambda v:v['score']);self.last_good=now
            if self.axis is None:
                self.reset(best['axis'],best['period'],r,'acquire');return
            if self.anchor is not None and now-self.anchor>max(4,2*self.period):
                chain=self.chain(best['axis'],best['period'],now)
                self.reset(best['axis'],best['period'],r,'timeout_reacquire',chain);return
            current=self.refs[self.axis]
            # Until an interval is accepted, the initial estimate can no longer
            # be trusted indefinitely. Refresh from the latest periodic guide.
            if not self.history:
                startup_guide=current if reliable(current,.45) else best
                self.period=startup_guide['period']
            # Harmonic correction remains on the tracked axis; axis ablation is separate.
            ref=current if reliable(current) else None
            if ref is not None and self.period is not None:
                ratio=self.period/ref['period'];harmonic=1.7<=ratio<=2.3 or .43<=ratio<=.59
                if harmonic:
                    if self.pending is not None and abs(ref['period']/self.pending-1)<=.2:self.pending_count+=1
                    else:self.pending_count=1
                    self.pending=ref['period'];chain=self.chain(self.axis,ref['period'],now)
                    if self.pending_count>=2 and chain:
                        self.reset(self.axis,float(np.median(np.diff(chain))),r,'harmonic_reacquire',chain);return
                else:self.pending=None;self.pending_count=0
            else:self.pending=None;self.pending_count=0
            if best['axis']!=self.axis and reliable(best):
                cscore=current['score'] if current else 0
                superior=best['score']>max(1.35*cscore,cscore+.05)
                if superior:
                    if self.switch_axis==best['axis']:self.switch_count+=1
                    else:self.switch_axis=best['axis'];self.switch_count=1
                    chain=self.chain(best['axis'],best['period'],now)
                    if self.switch_count>=3 and now-self.last_switch>=12 and chain:
                        self.reset(best['axis'],best['period'],r,'axis_switch',chain);return
                else:self.switch_count=0;self.switch_axis=None
            else:self.switch_count=0;self.switch_axis=None
            return
        self.buffers[r['axis']].append(r)
        if self.axis is None or r['axis']!=self.axis or now-self.last_good>6:return
        record=dict(sample_s=now,publish_s=r['publish'],peak_sample_s=r['peak'],axis=self.axis,
            period_hint_s=self.period,status='anchor',interval_s=np.nan,raw_spm=np.nan,display_spm=np.nan)
        if self.anchor is None:self.anchor=r['peak']
        else:
            dt=round(r['peak']-self.anchor, 8);record['interval_s']=dt
            if dt+1e-10<max(60/self.cap,.6*self.period):record['status']='too_short'
            elif dt>min(4,1.6*self.period):
                self.anchor=r['peak'];self.history=[];self.last_display=None;record['status']='gap_reset'
            else:
                self.anchor=r['peak'];self.history=(self.history+[dt])[-3:]
                self.period=float(np.median(self.history));display_period=self.period;adaptive=False
                self.last_display=display_period
                record.update(status='stroke',raw_spm=60/dt,display_spm=60/display_period,adaptive=adaptive)
                self.updates.append(dict(sample_s=now,publish_s=r['publish'],raw_spm=60/dt,
                    display_spm=60/display_period,expiry_s=r['publish']+float(np.clip(1.8*self.period,3,6)),
                    kind='stroke',axis=self.axis,peak_sample_s=r['peak'],interval_s=dt,adaptive=adaptive))
        self.events.append(record)

