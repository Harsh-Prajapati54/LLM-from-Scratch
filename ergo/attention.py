import torch
import torch.nn as nn
import torch.nn.functional as F

from config import config
from RoPE import RoPE          # rotary positions, for the local layers
from NORM import RMSNorm       # QK-norm: RMSNorm on q and k

"""
    Grouped Query attention

    local layer:  sliding window (each token sees the last local_attention_window tokens) + RoPE
    global layer: full causal attention, no positional encoding (NoPE)
"""
class GroupedQueryAttention(nn.Module):
    def __init__(self, config, is_global=False):
        super().__init__()
        assert config.num_attention_heads % config.num_key_value_heads == 0, "attention head must be divisible by the key-value heads"
        self.is_global = is_global
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.group_size = config.num_attention_heads // config.num_key_value_heads
        self.head_dim  = config.head_dim
        self.d_out = config.num_attention_heads * config.head_dim   # 64 * 128 = 8192
        self.dropout = config.attention_dropout
        self.context_length = config.context_length
        self.window = config.local_attention_window


        self.W_query = nn.Linear(config.hidden_size, self.d_out, bias=config.qkv_bias)
        self.W_key   = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.qkv_bias)  # 2. smaller
        self.W_value = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.qkv_bias)  # 2. smaller
        self.out_proj = nn.Linear(self.d_out, config.hidden_size, bias=False)

        # QK-norm: one learned RMSNorm over each head's 128 numbers, keeps attention scores from blowing up
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # RoPE only on local layers; global layers use no positional encoding (NoPE)
        self.rope = None if is_global else RoPE(self.head_dim, base=config.rope_theta)

    def split_head(self, x, num_heads):
        # (b, T, num_heads * head_dim) -> (b, num_heads, T, head_dim)
        b, T, _ = x.shape
        return x.view(b, T, num_heads, self.head_dim).transpose(1, 2)

    def apply_rope(self, x):
        # my RoPE expects (T, b, heads, head_dim), attention uses (b, heads, T, head_dim)
        return self.rope(x.permute(2, 0, 1, 3)).permute(1, 2, 0, 3).to(x.dtype)   # RoPE's cos/sin are float32; go back to v's dtype

    def sliding_window_mask(self, T, device):
        # True = may attend: key j is not in the future (j <= i) and at most window - 1 tokens back
        i = torch.arange(T, device=device).unsqueeze(1)    # query positions, as a column
        j = torch.arange(T, device=device).unsqueeze(0)    # key positions, as a row
        return (j <= i) & (j > i - self.window)            # (T, T)

    def forward(self, x):
        b, T, _ = x.shape
        assert T <= self.context_length, f"Sequence length {T} exceeds context_length {self.context_length}"

        q = self.split_head(self.W_query(x), self.num_attention_heads)  # (b, num_heads, T, head_dim)
        k = self.split_head(self.W_key(x), self.num_key_value_heads)    # (b, num_key_value_heads, T, head_dim)
        v = self.split_head(self.W_value(x), self.num_key_value_heads)  # (b, num_key_value_heads, T, head_dim)

        q, k = self.q_norm(q), self.k_norm(k)                     # 3. QK-norm, per head
        if self.rope is not None:
            q, k = self.apply_rope(q), self.apply_rope(k)         # 3. positions, local layers only

        k = k.repeat_interleave(self.group_size, dim=1)           # 4. (b, num_heads, T, head_dim)
        v = v.repeat_interleave(self.group_size, dim=1)           # 4. (b, num_heads, T, head_dim)

        dropout_p = self.dropout if self.training else 0.0
        if self.is_global:
            context = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        else:
            mask = self.sliding_window_mask(T, x.device)
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)
        context = context.transpose(1, 2).reshape(b, T, self.d_out)

        return self.out_proj(context)
