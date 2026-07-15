import torch
from torch import nn

from nanovllm.kernel.rms_norm import rms_norm_forward, add_rms_norm_forward


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return rms_norm_forward(x, self.weight, self.eps)
        else:
            return add_rms_norm_forward(x, residual, self.weight, self.eps)
