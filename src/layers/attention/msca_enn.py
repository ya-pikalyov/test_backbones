import torch
import torch.nn as nn
from e2cnn import gspaces
from e2cnn import nn as enn

# -----------------------------
# helpers
# -----------------------------

def _ft(r2, C):
    # trivial reps, keep channel count exact
    return enn.FieldType(r2, [r2.trivial_repr] * C)

class ENNR2Conv(nn.Module):
    """R2Conv (+ optional InnerBN) returning a plain Tensor."""
    def __init__(self, c1, c2, k=3, s=1, p=None, bias=False, with_bn=True, r2=None):
        super().__init__()
        self.r2 = r2
        assert isinstance(k, int) and k % 2 == 1, "R2Conv requires odd integer kernel_size"
        if p is None: p = k // 2
        self.in_type  = _ft(self.r2, c1)
        self.out_type = _ft(self.r2, c2)
        mods = [enn.R2Conv(self.in_type, self.out_type, kernel_size=k, stride=s, padding=p, bias=bias)]
        if with_bn: mods.append(enn.InnerBatchNorm(self.out_type))
        self.block = enn.SequentialModule(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = enn.GeometricTensor(x, self.in_type)
        y = self.block(gx)
        return y.tensor

class ENNR2ConvGrouped(nn.Module):
    """Simulate grouped ENN conv by slicing channels, applying ENNR2Conv per slice, then concat."""
    def __init__(self, c1, c2, k=3, s=1, p=None, bias=False, with_bn=True, groups=4, r2=None):
        super().__init__()
        assert c1 % groups == 0 and c2 % groups == 0, "c1/c2 must be divisible by groups"
        self.groups = groups
        self.c1g = c1 // groups
        self.c2g = c2 // groups
        self.blocks = nn.ModuleList([
            ENNR2Conv(self.c1g, self.c2g, k=k, s=s, p=p, bias=bias, with_bn=with_bn, r2=r2)
            for _ in range(groups)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x.split(self.c1g, dim=1)
        ys = [b(t) for b, t in zip(self.blocks, xs)]
        return torch.cat(ys, dim=1)

class ENNPointwise(nn.Module):
    """Equivariant 1x1 + InnerBN + activation (returns Tensor)."""
    def __init__(self, c1, c2, act='gelu', r2=None):
        super().__init__()
        self.conv = ENNR2Conv(c1, c2, k=1, with_bn=True, r2=r2)
        self.act  = nn.GELU() if act == 'gelu' else nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.conv(x))

class ENNInnerBN(nn.Module):
    """Standalone InnerBatchNorm for trivial reps (Tensor in/out)."""
    def __init__(self, C, r2=None):
        super().__init__()
        self.r2 = r2
        self.ft = _ft(self.r2, C)
        self.bn = enn.InnerBatchNorm(self.ft)
    def forward(self, x):
        gx = enn.GeometricTensor(x, self.ft)
        return self.bn(gx).tensor

# -----------------------------
# ENN MSCA (strict E(2), isotropic), with bottleneck + grouped spatial
# -----------------------------
class ENN_MSCA_ISO(nn.Module):
    """
    Strict E(2)-equivariant MSCA using isotropic multi-scale convs, but
    with a cheap spatial core:
      1x1 (C->C/r) -> 3x3(grouped) branches -> 1x1 (C/r->C)
    """
    def __init__(self, dim: int, k_list=(3,5,7), use_sigmoid: bool = True,
                 r2=None,  groups: int = 8, bottleneck_ratio: int = 2):
        super().__init__()
        self.use_sigmoid = use_sigmoid
        self.r2 = r2
        mid = max(8, dim // bottleneck_ratio)

        # local aggregation (5x5, grouped)
        self.local_reduce = ENNPointwise(dim, mid, act='gelu', r2=self.r2,)
        self.local_spatial = ENNR2ConvGrouped(mid, mid, k=5, p=2, with_bn=True, groups=groups, r2=self.r2)
        self.local_expand = ENNPointwise(mid, dim, act='relu', r2=self.r2, )

        # multi-scale branches on reduced channels
        self.branches = nn.ModuleList([
            nn.Sequential(
                ENNPointwise(dim, mid, act='gelu', r2=self.r2),
                ENNR2ConvGrouped(mid, mid, k=k, p=k//2, with_bn=True, groups=groups, r2=self.r2, ),
                ENNPointwise(mid, dim, act='relu', r2=self.r2),
            )
            for k in k_list
        ])

        # channel mixing to produce attention map
        self.mix_1x1 = ENNPointwise(dim, dim, act='relu', r2=self.r2)
        # final 1x1 producing the gate (plain 1x1 is fine)
        self.proj_1x1 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # local path
        f = self.local_expand(self.local_spatial(self.local_reduce(x)))

        # multi-scale aggregation
        s = f
        for b in self.branches:
            s = s + b(x)  # each branch has its own reduce→spatial→expand

        s = self.act(s)
        s = self.mix_1x1(s)
        att = self.proj_1x1(s)
        if self.use_sigmoid:
            att = torch.sigmoid(att)
        return x * att


# ---------- Hybrid MSCA with cheap equivariant path ----------
class MSCA_HYBRID_ENN_BN(nn.Module):
    """
    Hybrid MSCA:
      • Gate (cheap, non-equivariant): strip DW-convs (your original).
      • Feature path (equivariant & cheap): 1x1 (C→C/r) -> ENN 3x3 (grouped) -> 1x1 (C/r→C).
      • Output = fe * att
    """
    def __init__(
        self,
        dim: int,
        use_sigmoid: bool = True,
        r2=None,
        groups: int = 8,
        bottleneck_ratio: int = 2,
        gate_detach: bool = False,
    ):
        super().__init__()
        self.use_sigmoid = use_sigmoid
        self.gate_detach = gate_detach

        # ---- CNN strip gate (unchanged; depthwise & anisotropic) ----
        self.dw = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.dw_7x1  = nn.Conv2d(dim, dim, (7,1),  padding=(3,0), groups=dim, bias=False)
        self.dw_1x7  = nn.Conv2d(dim, dim, (1,7),  padding=(0,3), groups=dim, bias=False)
        self.dw_11x1 = nn.Conv2d(dim, dim, (11,1), padding=(5,0), groups=dim, bias=False)
        self.dw_1x11 = nn.Conv2d(dim, dim, (1,11), padding=(0,5), groups=dim, bias=False)
        self.dw_21x1 = nn.Conv2d(dim, dim, (21,1), padding=(10,0), groups=dim, bias=False)
        self.dw_1x21 = nn.Conv2d(dim, dim, (1,21), padding=(0,10), groups=dim, bias=False)
        self.mix_1x1 = nn.Conv2d(dim, dim, 1, bias=True)
        self.act = nn.GELU()

        # ---- Cheap equivariant feature path (bottleneck + grouped ENN) ----
        self.r2 = r2
        mid = max(8, dim // max(1, bottleneck_ratio))
        self.reduce = ENNPointwise(dim, mid, act='gelu', r2=self.r2)
        self.spatial = ENNR2ConvGrouped(mid, mid, k=3, p=1, with_bn=True, groups=groups, r2=self.r2)
        self.expand = ENNPointwise(mid, dim, act='relu', r2=self.r2)

    def forward(self, x):
        # --- CNN gate ---
        f = self.bn(self.dw(x))
        s0 = f
        s1 = self.dw_1x7(self.dw_7x1(f))
        s2 = self.dw_1x11(self.dw_11x1(f))
        s3 = self.dw_1x21(self.dw_21x1(f))
        att = self.mix_1x1(self.act(s0 + s1 + s2 + s3))
        if self.use_sigmoid:
            att = torch.sigmoid(att)
        if self.gate_detach:
            att = att.detach()

        # --- ENN feature path (cheap) ---
        fe = self.expand(self.spatial(self.reduce(x)))  # Tensor (equivariant inside)

        return fe * att
