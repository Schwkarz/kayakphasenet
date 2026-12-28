"""Independent implementation of the shared LIMU-BERT base_v1 encoder."""
import hashlib
from pathlib import Path
import torch
from torch import nn
import numpy as np
from preprocess import downsample

UP = Path("data/external/limu_decffee7")


def digest(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(72))
        self.beta = nn.Parameter(torch.zeros(72))

    def forward(self, x):
        z = x - x.mean(-1, keepdim=True)
        return (
            self.gamma * (z / torch.sqrt(z.square().mean(-1, keepdim=True) + 1e-12))
            + self.beta
        )


class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.ModuleDict(
            dict(lin=nn.Linear(6, 72), pos_embed=nn.Embedding(120, 72), norm=Norm())
        )
        self.attn = nn.ModuleDict(
            {k: nn.Linear(72, 72) for k in ("proj_q", "proj_k", "proj_v")}
        )
        self.proj = nn.Linear(72, 72)
        self.norm1 = Norm()
        self.pwff = nn.ModuleDict(dict(fc1=nn.Linear(72, 144), fc2=nn.Linear(144, 72)))
        self.norm2 = Norm()
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x, trace=None):
        b, t, d = x.shape
        assert d == 6 and t <= 120
        e = self.embed
        h = e.norm(e.norm(e.lin(x)) + e.pos_embed(torch.arange(t, device=x.device)))
        if trace is not None:
            trace.append(list(h.shape))
        for _ in range(self.depth):
            q, k, v = [
                f(h).reshape(b, t, 4, 18).transpose(1, 2) for f in self.attn.values()
            ]
            a = (q @ k.transpose(-2, -1) / np.sqrt(18)).softmax(-1)
            u = (a @ v).transpose(1, 2).reshape(b, t, 72)
            # The upstream residual starts from attention output, not its input.
            h = self.norm1(u + self.proj(u))
            z = self.pwff.fc1(h)
            h = self.norm2(
                h + self.pwff.fc2(z * 0.5 * (1 + torch.erf(z / np.sqrt(2.0))))
            )
            if trace is not None:
                trace.append(list(h.shape))
        return h


def build(branch, cfg):
    assert branch in cfg["depth"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        m = Frozen()
    m.depth = cfg["depth"][branch]
    info = dict(
        depth=m.depth,
        initial=digest(m),
        parameters=sum(v.numel() for v in m.parameters()),
    )
    if branch in cfg["pretrained"]:
        p = UP / cfg["limu"]["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == cfg["limu"]["sha256"]
        sd = torch.load(p, map_location="cpu", weights_only=True)
        discarded = sorted(k for k in sd if not k.startswith("transformer."))
        assert set(discarded) == {
            a + "." + b for a in ["fc", "linear", "decoder"] for b in ["weight", "bias"]
        } | {"norm.gamma", "norm.beta"}
        trunk = {k[12:]: v for k, v in sd.items() if k.startswith("transformer.")}
        m.load_state_dict(trunk, strict=True)
        assert all(
            torch.equal(v, trunk[k])
            and torch.isfinite(v).all()
            and v.dtype == trunk[k].dtype
            for k, v in m.state_dict().items()
        )
        assert digest(m) != info["initial"]
        info.update(
            keys={k: list(v.shape) for k, v in trunk.items()},
            discarded=discarded,
            bytes=p.stat().st_size,
        )
    info["before"] = digest(m)
    return m.cuda(), info


def encode(m, x, t):
    assert np.allclose(t - t[:, :1], np.arange(400) * 10, atol=0.001, rtol=0)
    raw = downsample(x)
    f = raw if m is None else m(torch.from_numpy(raw).cuda()).cpu().numpy()
    assert np.isfinite(f).all()
    return f.transpose(0, 2, 1), np.arange(80) * 50, np.ones(80, dtype=bool)
