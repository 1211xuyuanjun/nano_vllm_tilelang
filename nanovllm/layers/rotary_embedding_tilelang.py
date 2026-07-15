from functools import lru_cache
import torch
from torch import nn

from nanovllm.kernel.rope import rope_forward


def apply_rotary_emb_tilelang(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embedding using tilelang rope kernel.

    Args:
        x: [seq_len, num_heads, head_dim] tensor
        cos: [seq_len, head_dim // 2] tensor
        sin: [seq_len, head_dim // 2] tensor

    Returns:
        y: [seq_len, num_heads, head_dim] tensor with RoPE applied
    """
    seq_len, num_heads, head_dim = x.shape
    # Reshape to 2D: [seq_len * num_heads, head_dim]
    x_2d = x.reshape(seq_len * num_heads, head_dim)
    # Expand cos/sin for each head: [seq_len * num_heads, head_dim // 2]
    cos_expanded = cos.repeat_interleave(num_heads, dim=0)
    sin_expanded = sin.repeat_interleave(num_heads, dim=0)
    y_2d = rope_forward(x_2d, cos_expanded, sin_expanded)
    return y_2d.reshape(seq_len, num_heads, head_dim)


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]  # [seq_len, 1, head_dim]
        cos, sin = cos_sin.chunk(2, dim=-1)  # each [seq_len, 1, head_dim // 2]
        cos = cos.squeeze(1)  # [seq_len, head_dim // 2]
        sin = sin.squeeze(1)  # [seq_len, head_dim // 2]
        query = apply_rotary_emb_tilelang(query, cos, sin)
        key = apply_rotary_emb_tilelang(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
