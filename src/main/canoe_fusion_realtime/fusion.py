"""C1 causal IMU cadence. Each accepted interval invokes on_stroke synchronously.
100 Hz samples, gyro rad/s, accelerometer m/s². No NK/GPS input."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'canoe_derivative_20261216'))
from online import Watch
from tracker import reference
from scipy.signal import find_peaks, sosfilt
import numpy as np
from collections import deque

def lightweight(window,cap,guard=False):
    """25 Hz, last 12 s, normalized linear autocorrelation, no spectral transform."""
    result=[]
    for col in window.T:
        y=col-col.mean()
        s=y.std()
        if s<.12:
            result.append(None)
            continue
        power=y@y
        ac=np.correlate(y,y,'full')[299:401]/power
        ac*=300/(300-np.arange(len(ac)))
        li=int(np.ceil(1500/cap))
        local=find_peaks(ac)[0]
        local=local[(local>=li)&(local<=100)]
        # Compare ACF maxima using agreement with the observed inter-peak intervals.
        best=None
        choices=[]
        for lag in sorted(local,key=lambda i: -ac[i])[:4]:
            if ac[lag]<.3:continue
            period=lag/25
            ix=find_peaks(y,distance=int(.6*lag),prominence=.35*s)[0]
            dt=np.diff(ix)/25
            dt=dt[(dt>=max(60/cap,.6*period))&(dt<=1.6*period)]
            if len(dt)<3:continue
            med=float(np.median(dt))
            variation=float(np.median(np.abs(dt-med))/med)
            score=ac[lag]*max(0,1-abs(period/med-1))/(1+3*variation)
            candidate=dict(axis=len(result),score=score,acf=ac[lag],period=med,std=s)
            choices.append(candidate)
            if best is None or score>best['score']:best=candidate
        # Do not prefer a 2T or 3T alias just because it lies exactly on the
        # decimated sampling grid. Require an independently supported shorter T.
        if guard and best:
            shorter=[v for v in choices if v['score']>=.85*best['score']
                     and v['acf']>=max(.60,.85*best['acf'])
                     and min(abs(best['period']/v['period']-n) for n in (2,3))<=.15]
            if shorter:best=min(shorter,key=lambda v:v['period'])
        result.append(best)
    return result

class Fusion(Watch):
    def __init__(self,mode,on_stroke=None,on_event=None,on_reset=None):
        if mode not in ('base','phase','litegyro','light','guarded'): raise ValueError(mode)
        super().__init__()
        self.cheap=mode in ('litegyro','light','guarded')
        self.fuse=mode in ('phase','light','guarded')
        self.mode=mode
        if self.cheap:self.ring=np.zeros((300,3))
        self.on_stroke=on_stroke
        self.on_event=on_event
        self.on_reset=on_reset
        self.ah=np.zeros(401) if self.fuse else None
        self.templates=deque(maxlen=4)
        self.sim=None
        self.checked=0
        self.lifted=0
        self.tightened=0
        self.memo=None
        self.scale=0.
        self.lastphase=np.nan
        self.lastscore=np.nan

    def template(self,idx,period):
        # Sample 16 phase positions ending at the gyro maximum, using past only.
        offsets=np.rint(np.linspace(-min(.75*period*100,300),0,16)).astype(int)
        if idx+offsets[0]<0 or self.i-1-idx-offsets[0]>=401:return None
        q=self.ah[(idx+offsets)%401]
        q=q-q.mean()
        length=float(np.linalg.norm(q))
        return q/length if length>.35 else None

    def rule(self,axis,idx):
        if self.tr.axis!=axis or self.tr.anchor is None or not self.tr.period:return .06
        ratio=(idx/100-self.tr.anchor)/self.tr.period
        threshold=.35 if ratio<.88 else .06
        if not self.fuse or len(self.templates)<3 or not .60<=ratio<.96:return threshold
        key=(axis,idx,self.tr.anchor)
        if self.memo==key:return self.scale
        self.memo=key
        self.lastscore=self.lastphase=np.nan
        q=self.template(idx,self.tr.period)
        if q is not None:
            self.checked+=1
            # Agreement among preceding accepted strokes prevents an unstable reference from voting.
            h=np.array(self.templates)
            strength=np.linalg.norm(h.mean(axis=0))
            score=float(np.median(h@q))
            self.lastphase=ratio; self.lastscore=score
            if strength>=.67:
                if score>=.70 and .72<=ratio<.88:
                    self.lifted+=1
                    threshold=.16
                elif score<.15:
                    self.tightened+=1
                    threshold=.52 if ratio<.88 else .25
        self.scale=threshold
        return threshold

    def feed(self,gyro,accel=None,arrival_s=None):
        x=np.asarray(gyro,float)
        if x.ndim!=2 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all():raise ValueError('gyro')
        if self.fuse:
            a=np.asarray(accel,float)
            if a.shape!=x.shape or not np.isfinite(a).all():raise ValueError('accel')
            magnitude=np.linalg.norm(a,axis=1)
        end=(self.i+len(x)-1)/100
        if arrival_s is not None and (not np.isfinite(arrival_s) or arrival_s+1e-8<max(end,self.last_arrival)):raise ValueError('late/inverted packet')
        if arrival_s is None and self.i/100<self.last_arrival:raise ValueError('mixed clock')
        self.last_arrival=end if arrival_s is None else arrival_s
        if self.tail is None:self.tail=np.repeat(x[:1],4,axis=0)
        joined=np.vstack([self.tail,x]);self.tail=joined[-4:].copy()
        m=np.median(np.lib.stride_tricks.sliding_window_view(joined,5,axis=0),axis=-1)
        x,self.zi=sosfilt(self.sos,m,axis=0,zi=self.zi)
        output=[]
        for j,v in enumerate(x):
            if self.fuse:
                self.ah[self.i%401]=magnitude[j] if self.i==0 else .22*magnitude[j]+.78*self.ah[(self.i-1)%401]
            self._step(v,self.i/100 if arrival_s is None else arrival_s)
            if self.tr.resets:
                self.templates.clear()
                if self.on_reset:
                    for r in self.tr.resets:self.on_reset(r)
                self.tr.resets.clear()
            for e in self.tr.events:
                if e['status']=='gap_reset':self.templates.clear()
                if e['status']=='stroke' and self.fuse:
                    q=self.template(round(e['peak_sample_s']*100),e['interval_s'])
                    if q is not None:self.templates.append(q)
                if self.on_event:
                    key=self.memo
                    match=key and key[:2]==(e['axis'],round(e['peak_sample_s']*100))
                    self.on_event(dict(e,confirm_s=e['sample_s'],similarity=self.lastscore if match else np.nan,
                                       ratio=self.lastphase if match else np.nan,drop_threshold=self.scale if match else np.nan))
            self.tr.events.clear()
            for r in self.tr.updates:
                r['confirm_s']=r['sample_s']
                if r['kind']=='stroke' and self.on_stroke:self.on_stroke(r.copy())
                output.append(r)
            self.tr.updates.clear()
        return output
    def _step(self,v,arrival):
        i=self.i; self.i+=1
        now=i/100
        k=i%1200
        if not self.cheap:self.ring[k]=v
        elif i%4==3:self.ring[k//4]=v  # Input already band-limited to 2 Hz by causal SOS.
        prior=self.previous
        self.previous=v.copy()
        if i<1199:
            if not self.fast_start or i<99:return
            if i%50==49:
                self.std=self.ring[:(i+1)//4 if self.cheap else i+1].std(axis=0)
                if self.tr.axis is None and self.std.max()>=.12:
                    self.tr.axis=int(self.std.argmax())
                    self.tr.period=None
                self.tr.last_good=now
        elif (i-1199)%200==0:
            if self.cheap:k//=4
            window=np.concatenate((self.ring[k+1:],self.ring[:k+1]))
            self.std=window.std(axis=0)
            refs=lightweight(window,self.cap,self.mode=='guarded') if self.cheap else reference(window,self.cap)
            if i==1199 and self.fast_start and (not self.tr.history or
                    refs[self.tr.axis] is None or refs[self.tr.axis]['acf']<.45):
                self.tr.reset(None,None,dict(time=now,publish=arrival),'end_warmup')
            self.tr.feed(dict(kind='guide',time=now,publish=arrival,refs=refs))
        for axis,s in enumerate(self.std):
            if s<.12:
                self.armed[axis]=False
                continue
            y=v[axis]
            if not self.armed[axis]:
                if y<-.2*s:
                    self.armed[axis]=True;self.maxima[axis]=y;self.peak[axis]=i
                    self.falling[axis]=0
                continue
            if y>self.maxima[axis]:
                self.maxima[axis]=y;self.peak[axis]=i
            dy=(y-prior[axis])*100
            self.falling[axis]=self.falling[axis]+1 if dy<0 else 0
            drop=self.maxima[axis]-y
            # A local maximum followed by 40 ms of negative slope and a small drop.
            if self.maxima[axis]<.35*s or self.falling[axis]<4 or drop<.06*s:continue
            threshold=self.rule(axis,self.peak[axis])
            if drop<threshold*s:continue
            self.armed[axis]=False
            peak=self.peak[axis]/100
            if i<1199 and self.tr.axis==axis and self.tr.period is None and self.tr.anchor is not None:
                dt=round(peak-self.tr.anchor,8)
                if dt<60/self.cap:continue
                if dt>4:
                    self.tr.anchor=peak
                    continue
                self.tr.period=dt
            self.tr.feed(dict(kind='peak',time=now,publish=arrival,axis=axis,peak=peak))
