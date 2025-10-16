import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralSpatialResidualAttentionBlock(nn.Module):
    """
    Spectral-Spatial Residual Attention Block (SSRAB)
    Based on: "A Multitask Deep Learning Model for Classification and Regression of Hyperspectral Images"
    """

    def __init__(self, channels, reduction=8, spectral_kernel=3, spatial_kernel=3):
        super().__init__()
        # ---- Spectral attention branch (1D conv over spectral dimension, i.e. channels) ----
        self.spectral_fc1 = nn.Conv1d(channels, channels // reduction, kernel_size=1, bias=False)
        self.spectral_relu = nn.ReLU(inplace=True)
        self.spectral_fc2 = nn.Conv1d(channels // reduction, channels, kernel_size=1, bias=False)
        self.spectral_sigmoid = nn.Sigmoid()

        # ---- Spatial attention branch (2D conv over H,W) ----
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel, stride=1,
                                      padding=spatial_kernel // 2, bias=False)
        self.spatial_sigmoid = nn.Sigmoid()

        # ---- Residual projection ----
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        B, C, H, W = x.size()

        # ---- Spectral attention ----
        y = F.adaptive_avg_pool2d(x, 1).view(B, C, 1)  # (B, C, 1)
        y = self.spectral_fc1(y)
        y = self.spectral_relu(y)
        y = self.spectral_fc2(y)
        spec_attn = self.spectral_sigmoid(y).view(B, C, 1, 1)

        x_spec = x * spec_attn

        # ---- Spatial attention ----
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        s = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)
        s = self.spatial_conv(s)
        spat_attn = self.spatial_sigmoid(s)

        x_spat = x * spat_attn

        # ---- Fusion + residual ----
        out = x + x_spec + x_spat
        out = self.bn(self.proj(out))
        return out