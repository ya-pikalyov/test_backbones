import torch
import torch.nn as nn
import torch.nn.functional as F


class CrissCrossAttention(nn.Module):
    def __init__(self, in_channels, inter_channels=None):
        """
        Criss-Cross Attention Block
        Args:
            in_channels: input feature channels
            inter_channels: intermediate channels for Q,K,V (default: in_channels // 2)
        """
        super(CrissCrossAttention, self).__init__()
        if inter_channels is None:
            inter_channels = in_channels // 2

        self.query_conv = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        self.key_conv   = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))  # learnable residual weight

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W) with criss-cross attention
        """
        B, C, H, W = x.shape

        # Project input to Q, K, V
        proj_query = self.query_conv(x)   # (B, C', H, W)
        proj_key   = self.key_conv(x)     # (B, C', H, W)
        proj_value = self.value_conv(x)   # (B, C, H, W)

        # ---- Horizontal (row-wise) attention ----
        q_row = proj_query.permute(0, 2, 3, 1).reshape(B * H, W, -1)   # (B*H, W, C')
        k_row = proj_key.permute(0, 2, 3, 1).reshape(B * H, W, -1)     # (B*H, W, C')
        v_row = proj_value.permute(0, 2, 3, 1).reshape(B * H, W, -1)   # (B*H, W, C)

        attn_row = torch.bmm(q_row, k_row.transpose(1, 2))  # (B*H, W, W)
        attn_row = F.softmax(attn_row, dim=-1)
        out_row = torch.bmm(attn_row, v_row)                # (B*H, W, C)
        out_row = out_row.reshape(B, H, W, C).permute(0, 3, 1, 2)

        # ---- Vertical (column-wise) attention ----
        q_col = proj_query.permute(0, 3, 2, 1).reshape(B * W, H, -1)  # (B*W, H, C')
        k_col = proj_key.permute(0, 3, 2, 1).reshape(B * W, H, -1)    # (B*W, H, C')
        v_col = proj_value.permute(0, 3, 2, 1).reshape(B * W, H, -1)  # (B*W, H, C)

        attn_col = torch.bmm(q_col, k_col.transpose(1, 2))  # (B*W, H, H)
        attn_col = F.softmax(attn_col, dim=-1)
        out_col = torch.bmm(attn_col, v_col)                # (B*W, H, C)
        out_col = out_col.reshape(B, W, H, C).permute(0, 3, 2, 1)

        # Combine row + column attention + residual
        out = self.gamma * (out_row + out_col) + x
        return out