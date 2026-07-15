import torch
from torch import nn

from nanovllm.kernel.activation import silu_mul


class SiluAndMul(nn.Module):

    def __init__(self):
        super().__init__()
        self._kernel = None
        self._head_dim = None

    def _get_kernel(self, head_dim, dtype):
        if self._kernel is None or self._head_dim != head_dim:
            import tilelang.language as T
            self._head_dim = head_dim
            self._kernel = silu_mul(
                head_dim=head_dim,
                block=64,
                threads=128,
                dtype=T.bfloat16 if dtype == torch.bfloat16 else T.float16,
            )
        return self._kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        head_dim = x.shape[-1] // 2
        kernel = self._get_kernel(head_dim, x.dtype)
        return kernel(x)
