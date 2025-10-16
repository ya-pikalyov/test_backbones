import torch
import torch.nn as nn
import torch.nn.functional as F


class AxialAttention(nn.Module):
    """
    Axial Attention: factorized self-attention along height and width.
    Based on "Axial-DeepLab: Stand-Alone Axial-Attention for Panoptic Segmentation" (Wang et al. 2020).
    """

    def __init__(self, in_channels, dim_heads=64, num_heads=8):
        super().__init__()
        assert in_channels % num_heads == 0, "in_channels must be divisible by num_heads"

        self.num_heads = num_heads
        self.dim_heads = dim_heads
        hidden_dim = num_heads * dim_heads

        # Query, Key, Value projections
        self.qkv = nn.Conv1d(in_channels, hidden_dim * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv1d(hidden_dim, in_channels, kernel_size=1, bias=False)

    def forward_axis(self, x, axis=2):
        """
        Apply attention along one axis (H or W).
        Args:
            x: (B, C, H, W)
            axis: 2 for H-axis attention, 3 for W-axis attention
        """
        B, C, H, W = x.shape
        if axis == 2:  # attention along height
            x_perm = x.permute(0, 3, 1, 2)  # (B, W, C, H)
            length = H
        else:  # attention along width
            x_perm = x.permute(0, 2, 1, 3)  # (B, H, C, W)
            length = W

        B_, L, C_, D = x_perm.shape  # treat (B*other_dim, channels, length)
        x_reshaped = x_perm.reshape(-1, C_, length)  # (B*other, C, L)

        qkv = self.qkv(x_reshaped)  # (B*other, 3*hidden_dim, L)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # Split heads
        q = q.reshape(q.shape[0], self.num_heads, self.dim_heads, length)
        k = k.reshape(k.shape[0], self.num_heads, self.dim_heads, length)
        v = v.reshape(v.shape[0], self.num_heads, self.dim_heads, length)

        # Attention weights
        attn = torch.einsum("bhcl,bhck->bhlk", q, k) / (self.dim_heads ** 0.5)
        attn = F.softmax(attn, dim=-1)

        out = torch.einsum("bhlk,bhck->bhcl", attn, v)
        out = out.reshape(out.shape[0], -1, length)  # merge heads

        out = self.proj(out)  # (B*other, C, L)

        # Restore shape
        out = out.reshape(B_, L, C_, D)
        if axis == 2:  # height attention
            out = out.permute(0, 2, 3, 1)  # (B, C, H, W)
        else:
            out = out.permute(0, 2, 1, 3)  # (B, C, H, W)
        return out

    def forward(self, x):
        # Sequential attention: first along H, then W
        x = self.forward_axis(x, axis=2)
        x = self.forward_axis(x, axis=3)
        return x
