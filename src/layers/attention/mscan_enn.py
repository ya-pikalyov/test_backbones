import torch
import torch.nn as nn
from e2cnn import gspaces
from src.layers.attention.msca_enn import ENNInnerBN, ENNPointwise, ENNR2Conv, ENN_MSCA_ISO

class ConvFFN_ENN(nn.Module):
    """
    Equivariant pointwise MLP in conv space with bottleneck:
      1x1 (C -> C*r) + InnerBN + GELU  -> Drop
      1x1 (C*r -> C) + InnerBN         -> Drop
    """
    def __init__(self, dim: int, expansion: float = 4.0, dropout: float = 0.0, r2=None):
        super().__init__()
        hidden = int(dim * expansion)
        self.pw1 = ENNPointwise(dim, hidden, act='gelu', r2=r2)
        self.drop1 = nn.Dropout(dropout)
        self.pw2 = ENNR2Conv(hidden, dim, k=1, with_bn=True, r2=r2)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        y = self.pw1(x)
        y = self.drop1(y)
        y = self.pw2(y)
        y = self.drop2(y)
        return y

class MSCANBlock_ENN(nn.Module):
    """
    ENN version of MSCANBlock:
      InnerBN -> ENN_MSCA_ISO (grouped + bottleneck) -> residual
      InnerBN -> ConvFFN_ENN                         -> residual
    """
    def __init__(self, dim: int, ffn_expansion: float, dropout: float = 0.0,
                 dw_kernel: int = 5, r2=None, groups: int = 8, bottleneck_ratio: int = 2):
        super().__init__()
        self.r2 = r2
        self.bn1 = ENNInnerBN(dim, r2=self.r2)
        self.attn = ENN_MSCA_ISO(dim, k_list=(3,5,7), use_sigmoid=True,
                                 r2=self.r2, groups=groups, bottleneck_ratio=bottleneck_ratio)
        self.bn2 = ENNInnerBN(dim, r2=self.r2)
        self.ffn = ConvFFN_ENN(dim, expansion=ffn_expansion, dropout=dropout, r2=self.r2)

    def forward(self, x):
        # attention path
        y = self.attn(self.bn1(x))
        x = x + y
        # ffn path
        y = self.ffn(self.bn2(x))
        x = x + y
        return x

if __name__ == '__main__':
    from e2cnn import gspaces

    r2 = gspaces.FlipRot2dOnR2(N=8)

    blk = MSCANBlock_ENN(
        dim=224,
        ffn_expansion=4.0,
        dropout=0.0,
        r2=r2,  # share gspace across the whole model
        groups=8,  # cheap depthwise-ish ENN
        bottleneck_ratio=2  # 1x1 reduce/expand around spatial
    )
    y = blk(torch.randn(1, 224, 5, 5))
    print(y)