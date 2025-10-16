import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowAttention(nn.Module):
    """
    Window-based Multi-Head Self-Attention (W-MSA)
    From Swin Transformer (Liu et al., 2021).
    Args:
        dim: number of input channels
        window_size: int, size of window M
        num_heads: number of attention heads
    """
    def __init__(self, dim, window_size=7, num_heads=8, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # QKV linear layers
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        """
        Args:
            x: (B, H, W, C)
        Returns:
            out: (B, H, W, C)
        """
        B, H, W, C = x.shape
        M = self.window_size

        # Pad if not divisible by window_size
        pad_h = (M - H % M) % M
        pad_w = (M - W % M) % M
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))  # pad H,W

        Hp, Wp = x.shape[1], x.shape[2]

        # Partition into windows: (B*nW, M, M, C)
        x = x.view(B, Hp // M, M, Wp // M, M, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, M * M, C)  # (num_windows*B, M*M, C)

        # QKV projections
        qkv = self.qkv(x).reshape(x.shape[0], x.shape[1], 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*nW, heads, tokens, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(x.shape[0], x.shape[1], C)
        out = self.proj(out)
        out = self.proj_drop(out)

        # Reverse windows
        out = out.view(B, Hp // M, Wp // M, M, M, C)
        out = out.permute(0, 1, 3, 2, 4, 5).reshape(B, Hp, Wp, C)

        # Remove padding
        out = out[:, :H, :W, :].contiguous()
        return out
