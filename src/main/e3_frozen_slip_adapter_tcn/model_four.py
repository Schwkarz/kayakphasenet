"""E3 residual output Adapter and an exactly capacity-matched non-residual MLP."""
from pathlib import Path
import sys
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e2_frozen_slip_tcn'))
from model_v2 import FrozenTokenTCN

class BottleneckMLP(nn.Module):
    def __init__(self,rank=32,zero_up=False):
        super().__init__();self.norm=nn.LayerNorm(768);self.down=nn.Linear(768,rank);self.act=nn.GELU();self.up=nn.Linear(rank,768)
        if zero_up:
            nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,h):return self.up(self.act(self.down(self.norm(h))))

class E3AdapterTCN(nn.Module):
    """Residual Adapter: starts exactly as E2 because the up projection is zero."""
    def __init__(self,rank=32):
        super().__init__();self.tcn=FrozenTokenTCN();self.neck=BottleneckMLP(rank,zero_up=True)
    def forward(self,x):
        h=x.transpose(1,2);return self.tcn((h+self.neck(h)).transpose(1,2))

class CapacityMLPTCN(nn.Module):
    """A-CAP: same bottleneck parameter count, but no residual connection."""
    def __init__(self,rank=32):
        super().__init__();self.tcn=FrozenTokenTCN();self.neck=BottleneckMLP(rank,zero_up=False)
    def forward(self,x):
        h=x.transpose(1,2);return self.tcn(self.neck(h).transpose(1,2))

def parameter_audit():
    e2=sum(p.numel() for p in FrozenTokenTCN().parameters())
    e3=E3AdapterTCN();acap=CapacityMLPTCN();e3n=sum(p.numel() for p in e3.parameters());an=sum(p.numel() for p in acap.parameters())
    assert e3n==an and e3n>e2
    return dict(e2=e2,e3=e3n,acap=an,added=e3n-e2,match_relative_difference=0.0)

if __name__=='__main__':
    audit=parameter_audit();x=torch.randn(2,768,50);e3=E3AdapterTCN().eval();acap=CapacityMLPTCN().eval()
    with torch.inference_mode():
        y=e3(x);z=acap(x);base=e3.tcn(x)
    assert y.shape==z.shape==(2,4,400) and torch.equal(y,base)
    print(audit)
