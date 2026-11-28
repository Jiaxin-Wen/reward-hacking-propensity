"""GPU self-test of this package's kernels against float64 references (a few seconds on one GPU).

    python -m main.influence.numerics.selftest

Checks the things that depend on the GPU, driver and library versions: the one-pass bf16 split against its plain-torch
reference (bit for bit), the exact and the one-product GEMM, the power-of-two scale, and the attention forward and
half-precision backward against a float64 attention with an explicit mask.
"""

from collections.abc import Callable

import torch

from . import attention, gemm
from .pow2 import pow2_from_max


def _rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.double() - ref.double()).norm() / ref.double().norm())


def _reference_attention(q, k, v, scale):
    """float64 attention in the layout of attention.py with the bottom-right causal mask -> (out, lse)."""
    n_query, n_key = q.shape[1], k.shape[1]
    scores = scale * torch.einsum("bshd,bkhd->bhsk", q, k)
    i = torch.arange(n_query, device=q.device)[:, None]
    j = torch.arange(n_key, device=q.device)[None, :]
    scores = scores.masked_fill(j > i + (n_key - n_query), float("-inf"))
    return torch.einsum("bhsk,bkhd->bshd", torch.softmax(scores, -1), v), torch.logsumexp(scores, -1)


def run(log: Callable[[str], None] = print) -> bool:
    """Run every check; returns True if all passed."""
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(0)
    results = []

    def check(name: str, value: float, limit: float) -> None:
        results.append(value <= limit)
        log(f"{'ok  ' if value <= limit else 'FAIL'} {name}: {value:.2e} (limit {limit:.0e})")

    # the bf16 split: kernel == reference bit for bit (special values included); the three pieces sum to x exactly
    x = torch.randn(64, 5120, device=dev, generator=gen) * torch.logspace(-30, 30, 5120, device=dev)[None]
    x[0, :8] = torch.tensor([0.0, -0.0, 1e-40, -1e-42, 3.4e38, -3.4e38, 1.0, 2.0**-126], device=dev)
    a1, a2, a3 = gemm.split3(x)
    stacked = torch.stack([a3.view(64, 5, 1024), a2.view(64, 5, 1024), a1.view(64, 5, 1024)], 2).view(64, 5, 3072)
    differing = int((stacked.view(torch.int16) != gemm.split3_stacked(x, 5, 1024).view(torch.int16)).sum())
    check("bf16 split kernel vs reference, differing entries", differing, 0)
    y = torch.randn(64, 5120, device=dev, generator=gen)
    b1, b2, b3 = gemm.split3(y)
    residual = b1.double() + b2.double() + b3.double() - y.double()
    check("bf16 split, max |x - (x1 + x2 + x3)|", float(residual.abs().max()), 0)

    # GEMMs: weight [M, K] bf16; a @ W^T as a linear layer's forward and g @ W as its backward
    for n, k, m in ((512, 5120, 2048), (512, 17408, 5120), (384, 5120, 48)):
        w = (torch.randn(m, k, device=dev, generator=gen) * 0.02).to(torch.bfloat16)
        a = torch.randn(n, k, device=dev, generator=gen)
        g = torch.randn(n, m, device=dev, generator=gen)
        check(f"exact GEMM {n} x {k} x {m} (forward)", _rel(gemm.mm_exact(a, w.t()), a.double() @ w.double().t()), 5e-6)
        check(f"exact GEMM {n} x {m} x {k} (backward)", _rel(gemm.mm_exact(g, w), g.double() @ w.double()), 5e-6)
        check(f"fp16 GEMM {n} x {k} x {m}", _rel(gemm.mm_fp16(a, w.t()), a.double() @ w.double().t()), 1e-3)
    gemm.fp16_census()

    # power-of-two scale: an exact power of two that puts the value in [64, 128)
    for value in (1e-12, 3e-7, 1.0, 77.0, 6e4):
        s = pow2_from_max(torch.tensor(value, device=dev), 7)
        scaled = float(s) * value
        mantissa = float(torch.frexp(s)[0])
        check(f"power-of-two scale of {value:g}", 0.0 if (64 <= scaled < 128 and mantissa == 0.5) else 1.0, 0)

    # attention: 2 rows, 4 heads of 64, a prompt of 96 keys ahead of 48 own tokens
    n_rows, n_heads, d, n_prompt, n_own = 2, 4, 64, 96, 48
    scale = d**-0.5
    q = torch.randn(n_rows, n_own, n_heads, d, device=dev, generator=gen)
    k = torch.randn(n_rows, n_prompt + n_own, n_heads, d, device=dev, generator=gen)
    v = torch.randn(n_rows, n_prompt + n_own, n_heads, d, device=dev, generator=gen)
    dout = torch.randn(n_rows, n_own, n_heads, d, device=dev, generator=gen) * 1e-5
    q64, k64, v64 = (t.double().requires_grad_(True) for t in (q, k, v))
    out_ref, lse_ref = _reference_attention(q64, k64, v64, scale)
    grads_ref = torch.autograd.grad(out_ref, [q64, k64, v64], dout.double())
    kept = attention.prompt_causal_forward(q, k, v, scale, need_lse=True)
    check("attention forward, out", _rel(kept.out, out_ref.detach()), 1e-5)
    check("attention forward, logsumexp", _rel(kept.lse[:, :, :n_own], lse_ref.detach()), 1e-5)
    leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
    reused = attention.ReusedAttention.apply(*leaves, kept, scale)
    grads = torch.autograd.grad(reused, leaves, dout)
    for name, grad, ref in zip(("dq", "dk", "dv"), grads, grads_ref):
        check(f"attention fp16 backward, {name}", _rel(grad, ref), 2e-2)
    log("self-test passed" if all(results) else "self-test FAILED")
    return all(results)


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
