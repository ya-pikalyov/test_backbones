# msca_enn_old.py
import torch
import torch.nn as nn
from e2cnn import gspaces
from e2cnn import nn as enn

def _ft(r2, C):  # trivial reps, C channels
    return enn.FieldType(r2, [r2.trivial_repr] * C)

class ENNR2Conv(nn.Module):
    """R2Conv (+ optional InnerBN) that returns plain tensor."""
    def __init__(self, c1, c2, k=3, s=1, p=None, bias=False, with_bn=True, r2=None, N=8):
        super().__init__()
        self.r2 = r2 if r2 is not None else gspaces.FlipRot2dOnR2(N)
        assert isinstance(k, int) and k % 2 == 1, "R2Conv requires odd int kernel_size"
        if p is None: p = k // 2
        self.in_type  = _ft(self.r2, c1)
        self.out_type = _ft(self.r2, c2)
        mods = [enn.R2Conv(self.in_type, self.out_type, kernel_size=k, stride=s, padding=p, bias=bias)]
        if with_bn:
            mods.append(enn.InnerBatchNorm(self.out_type))
        self.block = enn.SequentialModule(*mods)

    def forward(self, x):
        gx = enn.GeometricTensor(x, self.in_type)
        y = self.block(gx)
        return y.tensor

class ENNConvBNAct(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, act='relu', r2=None, N=8):
        super().__init__()
        self.conv = ENNR2Conv(c1, c2, k=k, s=s, p=p, with_bn=True, r2=r2, N=N)
        self.act  = nn.ReLU(inplace=True) if act == 'relu' else nn.GELU()
    def forward(self, x): return self.act(self.conv(x))

class ENN_MSCA_ISO(nn.Module):
    """
    Strict E(2)-equivariant MSCA using *isotropic* multi-scale convs (3,5,7).
    Out = Att * x
    """
    def __init__(self, dim: int, k_list=(3,5,7), use_sigmoid: bool = True, N: int = 8, r2=None):
        super().__init__()
        self.use_sigmoid = use_sigmoid
        self.r2 = r2 if r2 is not None else gspaces.FlipRot2dOnR2(N)

        # local aggregation (shape-preserving)
        self.dw = ENNR2Conv(dim, dim, k=5, p=2, with_bn=True, r2=self.r2)

        # multi-scale isotropic branches
        self.branches = nn.ModuleList([
            ENNR2Conv(dim, dim, k=k, p=k//2, with_bn=True, r2=self.r2) for k in k_list
        ])

        # channel mixing to produce attention
        self.mix_1x1 = ENNConvBNAct(dim, dim, k=1, act='relu', r2=self.r2)
        self.proj_1x1 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)  # pointwise (OK)

        # small non-linearity after aggregation
        self.act = nn.GELU()

    def forward(self, x):
        f = self.dw(x)  # [B,C,H,W]
        s = f
        for b in self.branches:
            s = s + b(f)
        s = self.act(s)
        s = self.mix_1x1(s)
        att = self.proj_1x1(s)
        if self.use_sigmoid:
            att = torch.sigmoid(att)
        return x * att

class MSCA_HYBRID(nn.Module):
    """
    Non-equivariant strip DW-convs to build att map,
    equivariant local path to stabilize features, then gate.
    """
    def __init__(self, dim: int, use_sigmoid: bool = True, r2=None):
        super().__init__()
        self.use_sigmoid = use_sigmoid
        # CNN strip branch (your original)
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

        # lightweight equivariant path (stabilize content)
        self.r2 = r2 if r2 is not None else gspaces.FlipRot2dOnR2(N)
        self.eqv = ENNR2Conv(dim, dim, k=3, p=1, with_bn=True, r2=self.r2)

    def forward(self, x):
        # CNN attention (strip)
        f = self.bn(self.dw(x))
        s0 = f
        s1 = self.dw_1x7(self.dw_7x1(f))
        s2 = self.dw_1x11(self.dw_11x1(f))
        s3 = self.dw_1x21(self.dw_21x1(f))
        att = self.mix_1x1(self.act(s0 + s1 + s2 + s3))
        att = torch.sigmoid(att) if self.use_sigmoid else att
        # Equivariant feature, gated by (non-equivariant) att
        fe = self.eqv(x)
        return fe * att


if __name__ == '__main__':
    t = torch.randn(1, 128, 32, 32)
    m = ENN_MSCA_ISO(dim=128, k_list=(3,5,7), use_sigmoid=True, N=8)
    y = m(t)
    print(y.shape)
