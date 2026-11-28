"""Exact power-of-two scaling of cotangents ahead of fp16 products.

fp16 has a 5-bit exponent: its normal range is 6.1e-5 .. 65504. Cotangents of the backward pass are far below that
range, so before they enter a product on fp16 operands they are multiplied by a power of two that brings their largest
entry into a fixed window, and the product's result is divided by the same factor. Multiplying by a power of two changes
no mantissa bit, and the backward pass is linear in the cotangent, so the rescaling itself introduces no error.
"""

import torch


def pow2_from_max(max_abs: torch.Tensor, high_exponent: int) -> torch.Tensor:
    """The power of two s with max_abs * s in [2^(high_exponent - 1), 2^high_exponent), as a 0-dim fp32 tensor.

    frexp gives max_abs = f * 2^e with f in [0.5, 1), and s = 2^(high_exponent - e) is assembled from its IEEE bits, so
    it is an exact power of two (no exp2 / pow rounding). Everything stays on max_abs's device: no host synchronisation.
    Returns 1 when max_abs is zero or not finite.
    """
    max_abs = max_abs.float()
    _, exponent = torch.frexp(max_abs)
    shift = (high_exponent - exponent).clamp(-126, 127).to(torch.int32)
    scale = torch.bitwise_left_shift(shift + 127, 23).view(torch.float32)
    return torch.where((max_abs > 0) & torch.isfinite(max_abs), scale, torch.ones_like(scale))


def pow2_scale(x: torch.Tensor, high_exponent: int = 2) -> torch.Tensor:
    """The power of two that brings max |x| into [2^(high_exponent - 1), 2^high_exponent) (default [2, 4))."""
    return pow2_from_max(x.detach().abs().amax(), high_exponent)
