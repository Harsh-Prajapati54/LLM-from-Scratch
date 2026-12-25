import torch
import torch.nn as nn
import torch.nn.functional as F

from config import config
from RoPE import RoPE          # rotary positions, for the local layers
from NORM import RMSNorm       # QK-norm: RMSNorm on q and k

"""
    Grouped Query attention 
"""
class GroupedQueryAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        assert config.num_attention_heads % config.num_key_value_heads == 0, "attention head must be divisible by the key-value heads"
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.group_size = config.num_attention_heads // config.num_key_value_heads
        self.head_dim  = config.head_dim
        self.d_out = config.num_attention_heads * config.head_dim   # 64 * 128 = 8192
        self.dropout = config.attention_dropout
        self.context_length = config.context_length


        self.W_query = nn.Linear(config.hidden_size, self.d_out, bias=config.qkv_bias)
        self.W_key   = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.qkv_bias)  # 2. smaller
        self.w_value = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.qkv_bias)  # 2. smaller
        self.out_proj = nn.Linear(self.d_out, config.hidden_size)
        
    def split_head(self,x,num_attention_heads):
        b, T, _ = x.shape
        assert T <= self.context_length, f"Sequence length {T} exceeds context_length {self.context_length}"
        
    def forward(self,x):
        b, T, _ = x.shape
        assert T <= self.context_length, f"Sequence length {T} exceeds context_length {self.context_length}"
        
        q = self.split_head(self.W_query(x),self.num_attention_heads)
        k = self.split_head(self.W_key(x), self.num_key_value_heads)    # (b, num_key_value_heads, T, head_dim)
        v = self.split_head(self.w_value(x), self.num_key_value_heads)  # (b, num_key_value_heads, T, head_dim)

        k = k.repeat_interleave(self.group_size, dim=1)           # 4. (b, num_heads, T, head_dim)
        v = v.repeat_interleave(self.group_size, dim=1)           # 4. (b, num_heads, T, head_dim)

        context = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        context = context.transpose(1, 2).reshape(b, T, self.d_out)
        
        return self.out_proj(context)