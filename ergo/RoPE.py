import torch
from torch import nn


class RoPE(nn.Module):
    """Rotary Positional Embedding: rotates each feature pair of q/k by (position x theta_i),
    so the attention score q'.k' depends only on the distance n - m, not absolute positions."""

    def __init__(self, d : int, base : int = 10_000):
        """Set up the rotation settings; the cos/sin tables are built lazily on the first forward."""
        super().__init__()

        self.d = d          # number of features to rotate (must be even, rotated in pairs)
        self.base = base    # theta_i = base^(-2i/d): early pairs spin fast, later pairs spin slow

        # cos/sin tables, built once and reused for later calls
        self.cos_cached = None
        self.sin_cached = None

    def _build_cache(self, x : torch.Tensor):
        """Precompute cos(m*theta_i) and sin(m*theta_i) for every position m and pair i."""
        # skip rebuilding if the cache already covers this sequence length
        if self.cos_cached is not None and x.shape[0] <= self.cos_cached.shape[0]:
            return

        seq_len = x.shape[0]

        # rotation speed of each pair: theta_i = 1 / base^(2i/d), shape [d/2]
        theta = 1. / (self.base ** (torch.arange(0,self.d,2).float() / self.d)).to(x.device)

        # positions m = 0, 1, ..., seq_len-1
        seq_idx = torch.arange(seq_len,device=x.device).float().to(x.device)

        # rotation angle m * theta_i for every position and pair, shape [seq_len, d/2]
        idx_theta = torch.einsum('n,d->nd', seq_idx, theta)

        # repeat angles so feature j and j + d/2 share the same angle (they form one pair)
        idx_theta2 = torch.cat([idx_theta, idx_theta], dim=1)

        # add batch and head dims so tables broadcast over x: [seq_len, 1, 1, d]
        self.cos_cached = idx_theta2.cos()[:,None,None,:]
        self.sin_cached = idx_theta2.sin()[:,None,None,:]


    def _neg_half(self,x:torch.Tensor):
        """Turn each pair (a, b) into (-b, a), the 'sin' part of a 2-D rotation."""
        d_2 = self.d // 2

        # pair j is (x[j], x[j + d/2]): swap the two halves and negate the new first half
        return torch .cat([-x[:,:,:,d_2:],x[:, :, :, :d_2]],dim=-1)

    def forward(self, x: torch.Tensor):
        """Rotate the first d features of x by their position; x is [seq_len, batch, heads, features]."""
        self._build_cache(x)
        seq_len = x.shape[0]

        # only the first d features get rotated, the rest pass through unchanged
        x_rope, x_pass = x[..., :self.d], x[..., self.d:]

        # rotation: x' = x*cos(m*theta) + rotate_half(x)*sin(m*theta), length stays the same
        neg_half_x = self._neg_half(x_rope)
        x_rope = (x_rope * self.cos_cached[:seq_len]) + (neg_half_x * self.sin_cached[:seq_len])
        return torch.cat((x_rope, x_pass), dim=-1)
