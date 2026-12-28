"""Capacity-matched E2 heads for the locked p=4/8/16 patch ablation."""
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(256,256,3,padding=d,dilation=d),nn.GroupNorm(8,256),nn.GELU(),
            nn.Dropout(.2),nn.Conv1d(256,256,3,padding=d,dilation=d),nn.GroupNorm(8,256))
    def forward(self,x):return F.gelu(x+self.net(x))

class FrozenTokenTCN(nn.Module):
    def __init__(self,patch_size):
        super().__init__();assert patch_size in (4,8,16)
        token_count=400//patch_size
        # Scale dilations inversely with patch width so the physical-time receptive field
        # stays approximately matched while parameter count remains exactly constant.
        dilations=[max(1,int(round(d*8/patch_size))) for d in [1,2,4,8]]
        self.patch_size=patch_size;self.dilations=dilations
        self.norm=nn.LayerNorm(768);self.proj=nn.Conv1d(768,256,1)
        self.blocks=nn.Sequential(*[Block(d) for d in dilations]);self.head=nn.Conv1d(256,4,1)
        matrix=F.interpolate(torch.eye(token_count).unsqueeze(1),size=400,mode='linear',align_corners=False).squeeze(1)
        self.register_buffer('upsample_matrix',matrix,persistent=False)
    def forward(self,x):
        h=self.blocks(self.proj(self.norm(x.transpose(1,2)).transpose(1,2)))
        return self.head(h) @ self.upsample_matrix
