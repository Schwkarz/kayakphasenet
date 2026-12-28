"""Single-paddle IMU prototype, 100 Hz ordered rad/s. No reference device input."""
import numpy as np
from scipy.signal import butter, sosfilt
from tracker import Tracker, reference

LIMITS = {"canoe":100, "kayak":180}  # engineering settings in blade strokes/min

def max_hz(sport, same_side=False):
    if same_side and sport != "kayak":
        raise ValueError("same_side is for kayak cycles only")
    return LIMITS[sport] / (120 if same_side else 60)

class Watch:
    """feed returns every update in order, including invalidations. raw_spm is immediate."""
    def __init__(self, cap=LIMITS["canoe"], derivative=True, fast_start=True, guarded=True):
        if not 30 <= cap <= 120:
            raise ValueError("Canoe sensor filter supports caps 30..120")
        self.cap=cap
        self.derivative=derivative
        self.guarded=guarded
        self.fast_start=fast_start
        self.tr=Tracker(cap)
        self.i=0
        self.ring=np.zeros((1200,3))
        self.std=np.zeros(3)
        self.armed=[False]*3
        self.maxima=[0.]*3
        self.peak=[0]*3
        self.falling=[0]*3
        self.previous=np.zeros(3)
        self.last_arrival=-np.inf
        self.sos=butter(3,[.2,2.],fs=100,btype='bandpass',output='sos')
        self.zi=np.zeros((3,2,3))
        self.tail=None

    def feed(self, gyro, arrival_s=None, *, filtered=False):
        # filtered=True is for frozen streaming-filter replays. None means samples
        # delivered individually. A packet timestamp applies to all contained updates.
        x=np.asarray(gyro,dtype=float)
        if x.ndim!=2 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite (n,3) gyro samples")
        end=(self.i+len(x)-1)/100
        if arrival_s is not None and (not np.isfinite(arrival_s) or arrival_s+1e-8<max(end,self.last_arrival)):
            raise ValueError("Invalid arrival time")
        if arrival_s is None and self.i/100 < self.last_arrival:
            raise ValueError("Nonmonotone delivery")
        self.last_arrival=end if arrival_s is None else arrival_s
        if not filtered:
            if self.tail is None:self.tail=np.repeat(x[:1],4,axis=0)
            joined=np.vstack([self.tail,x])
            self.tail=joined[-4:].copy()
            m=np.median(np.lib.stride_tricks.sliding_window_view(joined,5,axis=0),axis=-1)
            x,self.zi=sosfilt(self.sos,m,axis=0,zi=self.zi)
        for v in x:
            self._step(v, self.i/100 if arrival_s is None else arrival_s)
        result=self.tr.updates
        self.tr.updates=[]; self.tr.events.clear();self.tr.resets.clear()
        return result

    def _step(self,v,arrival):
        i=self.i; self.i+=1
        now=i/100
        k=i%1200
        self.ring[k]=v
        prior=self.previous
        self.previous=v.copy()
        if i<1199:
            if not self.fast_start or i<99:return
            if i%50==49:
                self.std=self.ring[:i+1].std(axis=0)
                if self.tr.axis is None and self.std.max()>=.12:
                    self.tr.axis=int(self.std.argmax())
                    self.tr.period=None
                self.tr.last_good=now
        elif (i-1199)%200==0:
            window=np.concatenate((self.ring[k+1:],self.ring[:k+1]))
            self.std=window.std(axis=0)
            refs=reference(window,self.cap)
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
            threshold=.06
            if self.guarded and self.tr.axis==axis and self.tr.anchor is not None and self.tr.period:
                # Early shoulders can turn one normal pair into a short and a long interval.
                if self.peak[axis]/100-self.tr.anchor < .88*self.tr.period:
                    threshold=.35
            confirmed=(self.falling[axis]>=4 and drop>=threshold*s) if self.derivative else (i-self.peak[axis]>=8 and drop>=.35*s)
            if self.maxima[axis]<.35*s or not confirmed:continue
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
