import torch
import torch.nn as nn
import torch.nn.functional as F


class MCCA(nn.Module):
    """
    Multi-Channel Coordinate Attention (MCCA)
    Extracts semantic + positional info across H, W, and channel dimensions.
    """

    def __init__(self, in_channels, reduction=32):
        super(MCCA, self).__init__()
        reduced_channels = max(8, in_channels // reduction)

        # Conv for concatenated H+W encoding (Eq. 2)
        self.conv_hw = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, kernel_size=(3, 1), stride=1, padding=(1, 0), bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.SiLU(inplace=True)
        )

        # Projection back to channel space
        self.proj_h = nn.Conv2d(reduced_channels, in_channels, kernel_size=1, stride=1, bias=False)
        self.proj_w = nn.Conv2d(reduced_channels, in_channels, kernel_size=1, stride=1, bias=False)

        # Channel-avg pooling branch (Eq. 4)
        self.conv_ch = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape

        # ---- H & W average pooling (Eq. 1)
        z_h = F.adaptive_avg_pool2d(x, (H, 1))        # (B,C,H,1)
        z_w = F.adaptive_avg_pool2d(x, (1, W))        # (B,C,1,W)
        z_w = z_w.permute(0, 1, 3, 2)                 # (B,C,W,1)

        # Concatenate along "height-like" axis → shape (B,C,H+W,1)
        z_concat = torch.cat([z_h, z_w], dim=2)

        # ---- Conv + BN + SiLU (Eq. 2)
        f1 = self.conv_hw(z_concat)                   # (B, reduced_C, H+W, 1)

        # Split back into H and W parts
        f1_h, f1_w = torch.split(f1, [H, W], dim=2)   # (B,reduced_C,H,1) and (B,reduced_C,W,1)
        f1_w = f1_w.permute(0, 1, 3, 2)               # (B,reduced_C,1,W)

        # Project to original channels
        f1_h = self.proj_h(f1_h)                      # (B,C,H,1)
        f1_w = self.proj_w(f1_w)                      # (B,C,1,W)

        # ---- Upsample + sigmoid (Eq. 3)
        f2_h = torch.sigmoid(F.interpolate(f1_h, size=(H, W), mode="bilinear", align_corners=False))
        f2_w = torch.sigmoid(F.interpolate(f1_w, size=(H, W), mode="bilinear", align_corners=False))

        # ---- Channel branch (Eq. 4)
        z_ch = torch.mean(x, dim=(2, 3), keepdim=True)  # (B,C,1,1)
        f3 = f2_h * f2_w * self.conv_ch(z_ch)

        # ---- Final fusion (Eq. 5)
        out = x * f2_h * f2_w * f3

        return out


# ---- Quick test ----
if __name__ == "__main__":
    x = torch.randn(2, 512, 16, 16)
    mcca = MCCA(in_channels=512)
    y = mcca(x)
    print("Input:", x.shape, "→ Output:", y.shape)
