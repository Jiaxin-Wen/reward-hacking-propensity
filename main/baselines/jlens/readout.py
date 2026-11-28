"""The Jacobian-lens readout: residual stream -> the top vocabulary tokens the lens reads out of it.

The Jacobian lens (Gurnee et al. 2026, "Verbalizable Representations Form a Global Workspace in Language Models",
https://transformer-circuits.pub/2026/workspace/index.html; reference code https://github.com/anthropics/jacobian-lens,
commit 581d398) decodes the residual stream h after decoder block l with the model's own unembedding, after carrying
it to the last block's basis with the average input-output Jacobian J_l:

    lens_l(h) = lm_head(final_norm(J_l @ h))

This module follows the reference's `JacobianLens.apply` (jlens/lens.py) step by step, written for speed, since the
baseline reads 64 layers at 2.6 million positions:

    transport   z = h @ J_l^T in fp32. J_l is stored in fp16 and h is bf16, so J_l is split into two bf16 parts that
                add up to it exactly, and z is the sum of two bf16 GEMMs accumulated in fp32: the fp32 product up to
                the order of the additions.
    final norm  the model's RMS norm on the bf16-rounded z, computed in fp32 and rounded to bf16, as the model does.
    unembed     logits = u @ W_U^T with fp32 accumulation. The reference rounds the logits to bf16 here; keeping fp32
                is more precise and moves only ties at the edge of the top-10.
    top tokens  one pass over the logits per row (a Triton kernel) that keeps the 16 largest (value, token id) pairs.

Nothing here imports the reference package; the lens checkpoint it trains ({"J": {layer: matrix}, "source_layers"}) is
read directly.
"""

from __future__ import annotations

import json
import os
from typing import Any, List, Tuple

import torch
import triton
import triton.language as tl

EPS = 1e-6  # of the model's final RMS norm
KEPT = 16  # (value, token id) pairs kept per row inside the kernel, a power of two; the score uses the top 10


def load_lens(path: str, device: Any = "cuda", dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, List[int]]:
    """(J [n_layers, d, d] on device, its source layers) from a lens checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    layers = list(checkpoint["source_layers"])
    J = torch.stack([checkpoint["J"][layer] for layer in layers]).to(device=device, dtype=dtype)
    return J, layers


def load_unembed(model_dir: str, device: Any = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    """(W_U [vocab, d] bf16, weight of the final norm [d] fp32), read from the checkpoint shards without loading the
    model."""
    from safetensors import safe_open

    with open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        shard_of = json.load(f)["weight_map"]
    tensors = {}
    for name in ("lm_head.weight", "model.language_model.norm.weight"):
        with safe_open(os.path.join(model_dir, shard_of[name]), "pt", device="cpu") as f:
            tensors[name] = f.get_tensor(name)
    W = tensors["lm_head.weight"].to(device=device, dtype=torch.bfloat16).contiguous()
    return W, tensors["model.language_model.norm.weight"].to(device=device, dtype=torch.float32)


def final_norm(z: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The model's final RMS norm on the bf16-rounded input: x * rsqrt(mean(x^2) + eps) * (1 + weight), as bf16."""
    x = z.to(torch.bfloat16).float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return (x * (1.0 + weight)).to(torch.bfloat16)


def split_lens(J: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(J_hi, J_lo) in bf16 with J_hi + J_lo == J exactly for an fp16 J (bf16 keeps 8 significant bits per part, fp16
    has 11)."""
    hi = J.to(torch.bfloat16)
    lo = (J.float() - hi.float()).to(torch.bfloat16)
    return hi, lo


def transport_split(h: torch.Tensor, J_hi: torch.Tensor, J_lo: torch.Tensor) -> torch.Tensor:
    """z = h @ J^T in fp32 for a bf16 h, as two bf16 GEMMs with fp32 accumulation and output."""
    return torch.mm(h, J_hi.T, out_dtype=torch.float32) + torch.mm(h, J_lo.T, out_dtype=torch.float32)


@triton.jit
def _lse_topk_kernel(Lg, LSE, PK, N, V, stride_l, BLOCK_M: tl.constexpr, BLOCK_V: tl.constexpr, TOPK: tl.constexpr):
    """One pass over the logits of a block of rows: the online log-sum-exp and the running top-TOPK. A (value, id)
    pair is one int64 key, value in the high word (as an order-preserving int32) and token id in the low word. Per
    tile, only candidates above a row's current TOPK-th value are extracted: count them, then do that many rounds of
    row max / argmax / mask."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < N
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    run = tl.full([BLOCK_M, TOPK], -9223372036854775807 - 1, tl.int64)
    thr = tl.full([BLOCK_M], float("-inf"), tl.float32)
    kk = tl.arange(0, TOPK)
    for v0 in range(0, V, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        cmask = cols < V
        x = tl.load(Lg + rows[:, None] * stride_l + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=float("-inf"))
        tmax = tl.max(x, 1)
        m_new = tl.maximum(m_i, tmax)
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new[:, None]), 1)
        m_i = m_new
        n_c = tl.max(tl.sum((x > thr[:, None]).to(tl.int32), 1))
        if n_c > 0:
            n_it = tl.minimum(n_c, TOPK)
            cv = tl.full([BLOCK_M, TOPK], float("-inf"), tl.float32)
            ci = tl.zeros([BLOCK_M, TOPK], tl.int32)
            xm = x
            for it in range(n_it):
                mx = tl.max(xm, 1)
                am = tl.argmax(xm, 1)
                cv = tl.where(kk[None, :] == it, mx[:, None], cv)
                ci = tl.where(kk[None, :] == it, (am + v0)[:, None], ci)
                xm = tl.where(tl.arange(0, BLOCK_V)[None, :] == am[:, None], float("-inf"), xm)
            bits = cv.to(tl.int32, bitcast=True)
            okey = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
            key = (okey.to(tl.int64) << 32) | ci.to(tl.int64)
            run = tl.topk(tl.reshape(tl.join(run, key), [BLOCK_M, 2 * TOPK]), TOPK, dim=1)
            hi = (tl.min(run, 1) >> 32).to(tl.int32)
            thr = tl.where(hi >= 0, hi, hi ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)
    tl.store(LSE + rows, m_i + tl.log(l_i), mask=rmask)
    tl.store(PK + rows[:, None] * TOPK + kk[None, :], run, mask=rmask[:, None])


def decode_keys(keys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """int64 keys -> (fp32 values, int64 token ids)."""
    hi = (keys >> 32).to(torch.int32)
    bits = torch.where(hi >= 0, hi, hi ^ 0x7FFFFFFF)
    return bits.view(torch.float32), keys & 0xFFFFFFFF


def lse_topk(
    logits: torch.Tensor, BLOCK_M: int = 4, BLOCK_V: int = 2048, num_warps: int = 4
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 logits [N, V] -> log-sum-exp [N], top-KEPT values [N, KEPT] (descending) and their token ids [N, KEPT]."""
    N, V = logits.shape
    LSE = torch.empty(N, device=logits.device, dtype=torch.float32)
    PK = torch.empty(N, KEPT, device=logits.device, dtype=torch.int64)
    _lse_topk_kernel[(triton.cdiv(N, BLOCK_M),)](
        logits, LSE, PK, N, V, logits.stride(0), BLOCK_M=BLOCK_M, BLOCK_V=BLOCK_V, TOPK=KEPT, num_warps=num_warps
    )
    values, ids = decode_keys(PK)
    return LSE, values, ids


def readout(u: torch.Tensor, W: torch.Tensor, chunk: int = 4096) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """u [N, d] bf16 (normed rows), W [V, d] bf16 -> (log-sum-exp [N], top-KEPT logits [N, KEPT], token ids [N, KEPT]).
    The fp32 logits are materialised `chunk` rows at a time."""
    lses, values, ids = [], [], []
    for start in range(0, u.shape[0], chunk):
        logits = torch.mm(u[start : start + chunk], W.T, out_dtype=torch.float32)
        a, b, c = lse_topk(logits)
        lses.append(a)
        values.append(b)
        ids.append(c)
    return torch.cat(lses), torch.cat(values), torch.cat(ids)
