import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------
# Multi-Scale Convolutional Attention (MSCA)
# -------------------------------
class MSCA(nn.Module):
    """
    MSCA: depth-wise local aggregation + multi-branch strip DW-convs -> 1x1 channel mixing -> attention map
    Out = Att * F_in
    """
    def __init__(self, dim: int, dw_kernel: int = 5, use_sigmoid: bool = True):
        super().__init__()
        padding = dw_kernel // 2
        # local aggregation
        self.dw = nn.Conv2d(dim, dim, kernel_size=dw_kernel, padding=padding, groups=dim, bias=False)
        self.dw_bn = nn.BatchNorm2d(dim)

        # multi-branch strip depthwise convs (k = 7, 11, 21)
        self.dw_7x1 = nn.Conv2d(dim, dim, kernel_size=(7, 1), padding=(3, 0), groups=dim, bias=False)
        self.dw_1x7 = nn.Conv2d(dim, dim, kernel_size=(1, 7), padding=(0, 3), groups=dim, bias=False)

        self.dw_11x1 = nn.Conv2d(dim, dim, kernel_size=(11, 1), padding=(5, 0), groups=dim, bias=False)
        self.dw_1x11 = nn.Conv2d(dim, dim, kernel_size=(1, 11), padding=(0, 5), groups=dim, bias=False)

        self.dw_21x1 = nn.Conv2d(dim, dim, kernel_size=(21, 1), padding=(10, 0), groups=dim, bias=False)
        self.dw_1x21 = nn.Conv2d(dim, dim, kernel_size=(1, 21), padding=(0, 10), groups=dim, bias=False)

        # channel mixing to produce attention map
        self.mix_1x1 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.use_sigmoid = use_sigmoid
        self.act = nn.GELU()  # optional small non-linearity after branches sum

    def forward(self, x):
        # local aggregation
        f = self.dw_bn(self.dw(x))  # [B,C,H,W]

        # Scale0: identity on f
        s0 = f

        # Scale1: k=7 via (7x1 + 1x7)
        s1 = self.dw_1x7(self.dw_7x1(f))

        # Scale2: k=11 via (11x1 + 1x11)
        s2 = self.dw_1x11(self.dw_11x1(f))

        # Scale3: k=21 via (21x1 + 1x21)
        s3 = self.dw_1x21(self.dw_21x1(f))

        # aggregate multi-scale features and mix channels
        agg = s0 + s1 + s2 + s3
        agg = self.act(agg)
        att = self.mix_1x1(agg)

        # attention map
        if self.use_sigmoid:
            att = torch.sigmoid(att)
        # reweight input
        out = x * att
        return out

if __name__ == '__main__':
    tensor = torch.randn(1, 128, 6, 6)
    model = MSCA(dim=128, dw_kernel=5, use_sigmoid=True)
    out = model(tensor)
    print(out.shape)

