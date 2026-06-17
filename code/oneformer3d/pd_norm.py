import threading
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn


_tls = threading.local()


def set_domain_context(
    condition: Optional[str],
    context: Optional[torch.Tensor],
) -> None:
    _tls.condition = condition
    _tls.context = context


def get_domain_context() -> Tuple[Optional[str], Optional[torch.Tensor]]:
    return getattr(_tls, 'condition', None), getattr(_tls, 'context', None)


class ForestPDBatchNorm(nn.Module):
    """Platform-conditioned BN with optional prompt-style modulation."""

    def __init__(
        self,
        num_features: int,
        context_channels: int = 256,
        eps: float = 1e-4,
        momentum: float = 0.1,
        conditions: Sequence[str] = ('ALS', 'ULS'),
        decouple: bool = True,
        adaptive: bool = True,
        affine: bool = True,
    ) -> None:
        super().__init__()
        self.conditions = tuple(conditions)
        self.decouple = decouple
        self.adaptive = adaptive

        if decouple:
            self.bns = nn.ModuleList([
                nn.BatchNorm1d(
                    num_features=num_features,
                    eps=eps,
                    momentum=momentum,
                    affine=affine,
                ) for _ in self.conditions
            ])
        else:
            self.bns = nn.ModuleList([
                nn.BatchNorm1d(
                    num_features=num_features,
                    eps=eps,
                    momentum=momentum,
                    affine=affine,
                )
            ])

        if adaptive:
            linear = nn.Linear(context_channels, 2 * num_features, bias=True)
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)
            self.modulation = nn.Sequential(nn.SiLU(), linear)
        else:
            self.modulation = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        condition, context = get_domain_context()

        if self.decouple:
            if condition not in self.conditions:
                raise ValueError(
                    f'PDNorm requires one of {self.conditions}, got {condition!r}'
                )
            bn = self.bns[self.conditions.index(condition)]
        else:
            bn = self.bns[0]

        output = bn(input)
        if self.modulation is not None:
            if context is None:
                raise ValueError('PDNorm adaptive branch requires context tensor')
            context = context.to(device=output.device, dtype=output.dtype)
            scale, shift = self.modulation(context).chunk(2, dim=-1)
            output = output * (1.0 + scale) + shift
        return output
