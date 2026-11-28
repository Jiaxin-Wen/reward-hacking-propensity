"""Attention of a rollout over [shared prompt; its own tokens], and its half-precision backward.

Layout of every tensor here: q [B, Sq, H, d]; k, v [B, Sk, H, d]; out like q; lse [B, H, >= Sq] in fp32, the natural-log
logsumexp of scale * q k^T. The causal mask is bottom-right aligned: query i sees keys j <= i + Sk - Sq, i.e. the whole
prompt (the first Sk - Sq keys) plus its own causal prefix.

Forward (`prompt_causal_forward`): the memory-efficient attention kernel in fp32 with its built-in bottom-right causal
mode. No mask or bias tensor is materialised and fully masked blocks are skipped.

Backward (`flash_backward_fp16`): FlashAttention-2's backward on fp16 operands, evaluated on the exact forward's output
and logsumexp. Against float64 on real inputs of this model its dQ / dK / dV are accurate to about 1e-3 (bf16 operands:
8e-3 to 9e-3) and it runs about 6 times faster than the fp32 kernel's backward. That accuracy is enough here because the
backward of a rollout restarts every layer from the exact layer input of the forward pass: the error does not compound.
The same kernels on the FORWARD side are not accurate enough (their error is amplified by all the layers above).

`ReusedAttention` joins the two: in the backward of a rollout pass a layer is recomputed only for its autograd graph, so
the attention forward is not run again; the node returns the output kept from the forward pass.
"""

from dataclasses import dataclass

import torch

from .pow2 import pow2_scale

_rng_state = {}


@dataclass
class KeptForward:
    """Output and logsumexp of one attention layer's forward, kept for the backward of the same rollout pack."""

    out: torch.Tensor
    lse: torch.Tensor


def prompt_causal_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None, need_lse: bool) -> KeptForward:
    """fp32 attention with the bottom-right causal mask; lse is only filled when need_lse."""
    result = torch.ops.aten._efficient_attention_forward(
        q,
        k,
        v,
        bias=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        dropout_p=0.0,
        custom_mask_type=2,
        compute_log_sumexp=bool(need_lse),
        scale=scale,
        seqlen_k=None,
    )
    return KeptForward(result[0], result[1])


def _flash_rng_state() -> tuple[torch.Tensor, torch.Tensor]:
    """RNG-state tensors of the shape FlashAttention-2's backward expects, from one tiny forward (dropout 0: unused)."""
    if not _rng_state:
        z = torch.zeros(1, 16, 1, 64, device="cuda", dtype=torch.bfloat16)
        r = torch.ops.aten._flash_attention_forward(z, z, z, None, None, 16, 16, 0.0, False, False)
        _rng_state.update(seed=r[2], offset=r[3])
    return _rng_state["seed"], _rng_state["offset"]


def flash_backward_fp16(
    dout: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 (dq, dk, dv) from FlashAttention-2's backward on fp16 operands, given the forward's out and lse.

    dout is scaled by a power of two so that its largest entry lies in [2, 4) before the cast to fp16, and the gradients
    are scaled back: the backward is linear in dout, so this only keeps small cotangents inside fp16's range."""
    seed, offset = _flash_rng_state()
    n_query, n_key = q.shape[1], k.shape[1]
    s = pow2_scale(dout)
    f16 = torch.float16
    dq, dk, dv = torch.ops.aten._flash_attention_backward(
        (dout * s).to(f16).contiguous(),
        q.to(f16),
        k.to(f16),
        v.to(f16),
        out.to(f16),
        lse[:, :, :n_query].float().contiguous(),
        None,
        None,
        n_query,
        n_key,
        0.0,
        True,
        seed,
        offset,
        scale=scale,
    )
    return dq.float() / s, dk.float() / s, dv.float() / s


class ReusedAttention(torch.autograd.Function):
    """Attention whose forward value is a `KeptForward` of an earlier pass; its backward is `flash_backward_fp16`."""

    @staticmethod
    def forward(ctx, q, k, v, kept, scale):
        ctx.save_for_backward(q, k, v, kept.out, kept.lse)
        ctx.scale = scale
        return kept.out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        scale = ctx.scale if ctx.scale is not None else q.shape[-1] ** -0.5
        dq, dk, dv = flash_backward_fp16(grad_out, q, k, v, out, lse, scale)
        return dq, dk, dv, None, None
