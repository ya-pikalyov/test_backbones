from torch.nn.functional import scaled_dot_product_attention
import torch
import torch.nn as nn

# ---------------------------
# Fast Attention (SDPA = FlashAttention backend)
# ---------------------------
class FastAttention(nn.Module):
    """Multi-head attention using PyTorch SDPA (FlashAttention fused kernels if available)."""
    def __init__(self, d_model=256, nhead=8, dropout=0.1):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.nhead = nhead
        self.d_head = d_model // nhead

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_q, x_kv):
        """
        x_q: (B, Nq, C)
        x_kv: (B, Nk, C)
        """
        B, Nq, C = x_q.shape
        Nk = x_kv.size(1)

        q = self.q_proj(x_q).view(B, Nq, self.nhead, self.d_head).transpose(1, 2)  # (B,h,Nq,d)
        k = self.k_proj(x_kv).view(B, Nk, self.nhead, self.d_head).transpose(1, 2)  # (B,h,Nk,d)
        v = self.v_proj(x_kv).view(B, Nk, self.nhead, self.d_head).transpose(1, 2)

        # Scaled Dot-Product Attention (PyTorch 2.x)
        out = scaled_dot_product_attention(q, k, v, dropout_p=self.dropout.p, is_causal=False)  # (B,h,Nq,d)

        out = out.transpose(1, 2).reshape(B, Nq, C)
        return self.o_proj(out)



