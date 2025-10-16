import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.ops import DeformConv2d  # PyTorch 2.0+
except ImportError:
    from mmcv.ops import DeformConv2d         # fallback to MMCV

class StripConv(nn.Module):
    """Rigid strip convolution: asymmetric kernel for long-range context."""
    def __init__(self, in_ch, out_ch, ksize=(1, 7), stride=1, padding=None, bias=False):
        super().__init__()
        if padding is None:
            padding = (ksize[0] // 2, ksize[1] // 2)
        self.conv = nn.Conv2d(in_ch, out_ch, ksize, stride, padding=padding, bias=bias)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class StripDeformHybrid(nn.Module):
    """
    Hybrid: rigid StripConv → learnable DeformConv2d offsets.
    """
    def __init__(self, in_ch, out_ch, strip_ks=(1, 7), dcn_ks=3, stride=1, reduction=4):
        super().__init__()
        # Strip conv first
        self.strip = StripConv(in_ch, out_ch, ksize=strip_ks, stride=stride)

        # Offset conv predicts offsets for DCN
        self.offset_conv = nn.Conv2d(out_ch, 2 * dcn_ks * dcn_ks, kernel_size=3, stride=1, padding=1)
        nn.init.constant_(self.offset_conv.weight, 0.)
        nn.init.constant_(self.offset_conv.bias, 0.)

        # DCN layer
        self.dcn = DeformConv2d(out_ch, out_ch, kernel_size=dcn_ks, stride=1,
                                padding=dcn_ks // 2, bias=False)

        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

        # Optional channel reduction-expansion (like bottleneck)
        mid_ch = max(out_ch // reduction, 32)
        self.res_conv = nn.Sequential(
            nn.Conv2d(out_ch, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        x_strip = self.strip(x)
        offset = self.offset_conv(x_strip)
        x_dcn = self.dcn(x_strip, offset)
        x_out = self.bn(x_dcn)
        x_out = self.act(x_out)

        # Residual refinement
        return self.act(x_out + self.res_conv(x_out))
