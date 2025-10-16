import torch

import torch.nn as nn
import torch.nn.functional as F
from src.layers.attention.msca import MSCA



# -------------------------------
# FFN (pointwise MLP in conv space)
# -------------------------------
class ConvFFN(nn.Module):
    def __init__(self, dim: int, expansion: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * expansion)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=True)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        y = self.pw2(self.drop1(self.act(self.bn1(self.pw1(x)))))
        y = self.drop2(y)
        return y


# -------------------------------
# MSCAN Block
# -------------------------------
class MSCANBlock(nn.Module):
    """
    BN -> MSCA -> residual  +  BN -> FFN -> residual
    """
    def __init__(self, dim: int, ffn_expansion: float, dropout: float = 0.0, dw_kernel: int = 5):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(dim)
        self.attn = MSCA(dim, dw_kernel=dw_kernel)
        self.bn2 = nn.BatchNorm2d(dim)
        self.ffn = ConvFFN(dim, expansion=ffn_expansion, dropout=dropout)

    def forward(self, x):
        # attention path
        y = self.attn(self.bn1(x))
        x = x + y
        # ffn path
        y = self.ffn(self.bn2(x))
        x = x + y
        return x

if __name__ == "__main__":
    tensor = torch.randn(1, 224, 5, 5)
    blk = MSCANBlock(dim=224, ffn_expansion=4.0, dropout=0.0, dw_kernel=5)
    y = blk(tensor)
    print(y.shape)