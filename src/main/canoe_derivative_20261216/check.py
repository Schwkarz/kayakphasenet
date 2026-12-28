import numpy as np
from online import Watch, max_hz
import json
from pathlib import Path
from tracker import reference
from replay import OUT
assert max_hz("kayak")==3 and max_hz("kayak",True)==1.5
def series(spm, duration=40,harmonic=0):
    t=np.arange(duration*100)/100
    p=2*np.pi*spm/60*t
    z=np.sin(p)+harmonic*np.sin(2*p)
    return z[:,None]*np.array([.3,1.,.5])
def sim(x,block):
    w=Watch()
    u=[]
    for i in range(0,len(x),block):u.extend(w.feed(x[i:i+block]))
    return [(e['peak_sample_s'],e['sample_s'],e['raw_spm']) for e in u if e['kind']=='stroke']
assert not sim(np.zeros((3000,3)),20)
result={}
for freq in [25,40,90,100]:
    x=series(freq)
    a=sim(x,1); b=sim(x,113)
    assert a==b and max(r[2] for r in a)<=100.00001
    result[freq]=dict(first=a[0],last=a[-1],after20=len([e for e in a if e[1]>20]))
for freq in [30,60]:
    x=series(freq,harmonic=1.4)[-1200:]
    f=np.fft.rfftfreq(1200,.01)*60
    power=abs(np.fft.rfft(x[:,1]))
    result['harmonic'+str(freq)]={str(cap):float(f[np.argmax(power*(f<=cap))]) for cap in [180,100]}
print(result)
(OUT/'signal_checks.json').write_text(json.dumps(result,indent=2))
