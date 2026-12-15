"""Cross-modal interaction between paired visual tokens (paper Sec. 4.2, Eq. 1).

At every paired position, the stream ``m`` forms a query from its own attention
output ``a_m`` and attends over two key/value slots, its own (k_m, v_m) and its
counterpart's (k_n, v_n).  A gate predicts a logit correction gamma from
[a_m; a_n] for the counterpart slot.  Both directions read the original pair and
each has separate parameters.
"""

import math

import torch
from torch import nn


class CrossModalInteraction(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.dim = dim
        self.num_heads = heads
        self.head_dim = dim // heads
        self.rgb_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.aux_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.rgb_gate = nn.Linear(2 * dim, heads)
        self.aux_gate = nn.Linear(2 * dim, heads)

    def _exchange(self, own, other, attention, gate):
        own_flat = own.reshape(-1, self.dim).to(attention.in_proj_weight.dtype)
        other_flat = other.reshape_as(own_flat).to(own_flat.dtype)
        query, self_key, self_value = nn.functional.linear(
            own_flat, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1)
        cross_key, cross_value = nn.functional.linear(
            other_flat, attention.in_proj_weight[self.dim:], attention.in_proj_bias[self.dim:]).chunk(2, dim=-1)
        query = query.reshape(-1, self.num_heads, self.head_dim)
        keys = torch.stack((self_key, cross_key), dim=-2).reshape(
            -1, 2, self.num_heads, self.head_dim).transpose(1, 2)
        values = torch.stack((self_value, cross_value), dim=-2).reshape(
            -1, 2, self.num_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul((query / math.sqrt(self.head_dim)).unsqueeze(-2),
                              keys.transpose(-2, -1)).squeeze(-2)
        # gamma corrects only the counterpart slot: softmax over two slots == Eq. (1).
        correction = gate(torch.cat((own_flat, other_flat), dim=-1)).to(logits.dtype)
        logits = logits + torch.stack((torch.zeros_like(correction), correction), dim=-1)
        weights = logits.softmax(dim=-1)
        mixed = torch.matmul(weights.unsqueeze(-2), values).squeeze(-2).reshape(-1, self.dim)
        return own + attention.out_proj(mixed).reshape_as(own).to(own.dtype)

    def forward(self, rgb, aux):
        return (self._exchange(rgb, aux, self.rgb_attn, self.rgb_gate),
                self._exchange(aux, rgb, self.aux_attn, self.aux_gate))


def build_interaction(dim, heads=8, layers=2):
    """One interaction layer per final ViT block; the values come from the P2F weight file."""
    return nn.ModuleList([CrossModalInteraction(dim, heads) for _ in range(layers)])
