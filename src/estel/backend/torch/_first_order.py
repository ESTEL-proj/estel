"""The first-order gradient of a loss that ends the computation, on PyTorch (LF46).

``torch.autograd.grad`` without ``create_graph``: the backward pass frees the graph of the
forward pass as it goes and builds none of its own, where ``torch.func.grad_and_value``, behind
the composable ``value_and_grad``, keeps what a second derivative would need. Shared by the
primitive ``value_and_grad_first_order`` and the L-BFGS driver of syntheses (``_optim``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def value_and_grad_first_order(
    fn: Callable[..., torch.Tensor],
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """``g(x, *args) = (fn(x, *args), ∂fn/∂x)``, both without a graph; arguments unchecked."""

    def value_and_grad_fn(x: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "A synthesis cannot take the gradient of its loss under torch.inference_mode, "
                "which records no graph: call estel.synthesize_from_maps or "
                "estel.synthesize_from_stats outside inference_mode (torch.no_grad is fine)."
            )
        leaf = x.detach().requires_grad_(True)
        with torch.enable_grad():
            value = fn(leaf, *args)
        if value.requires_grad:
            (grad,) = torch.autograd.grad(value, leaf, allow_unused=True, materialize_grads=True)
        else:  # no graph reaches the value: fn does not depend on x, or cuts the graph itself
            grad = torch.zeros_like(leaf)
        return value.detach(), grad

    return value_and_grad_fn
