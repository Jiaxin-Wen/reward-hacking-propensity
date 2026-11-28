"""Functional pure-torch chunked gated delta rule, a drop-in for fla's chunk_gated_delta_rule (same call signature, fla layout
[B, T, H, D]) that supports forward-mode AD (torch.func.jvp / fwAD) and double backward.

Same math as transformers' torch_chunk_gated_delta_rule (chunk 64, WY form), rewritten without in-place writes:
  * the within-chunk forward-substitution loop (63 sequential in-place row updates) is one batched unit-lower-triangular solve,
    T = (I + A_strict)^{-1} with A = (beta k) k^T * decay  (torch.linalg.solve_triangular: differentiable to any order, forward AD);
  * the chunk recurrence collects outputs in a list and stacks them (no core_attn_out[:, :, i] = ... into a zeros buffer).
Recurrence per head:  S_t = S_{t-1} exp(g_t) (I - b_t k_t k_t^T) + b_t v_t k_t^T,  o_t = scale * S_t q_t  (S_0 = initial state).
"""

import torch
import torch.nn.functional as F


def l2norm(x, eps=1e-6):
    """fla's in-kernel l2norm: x * rsqrt(sum x^2 + eps) (eps inside the sqrt)."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def chunk_gated_delta_rule(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
    chunk_size=64,
    **kw,
):
    assert cu_seqlens is None, "gdn_fast: packed sequences (cu_seqlens) unsupported"
    dt = v.dtype
    ct = torch.float64 if dt == torch.float64 else torch.float32  # compute dtype (float64 only for checks)
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q.to(ct)), l2norm(k.to(ct))
    q, k, v, beta, g = (x.transpose(1, 2).to(ct) for x in (q, k, v, beta, g))  # [B, H, T, D] / [B, H, T]
    Bs, H, T, Dk = k.shape
    Dv = v.shape[-1]
    C = chunk_size
    pad = (C - T % C) % C
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    N = (T + pad) // C
    q = q * (Dk**-0.5 if scale is None else scale)
    kb, vb = k * beta[..., None], v * beta[..., None]
    q, k, kb, vb = (x.reshape(Bs, H, N, C, x.shape[-1]) for x in (q, k, kb, vb))
    g = g.reshape(Bs, H, N, C).cumsum(-1)
    tril = torch.ones(C, C, device=q.device).tril().bool()
    stril = torch.ones(C, C, device=q.device).tril(-1).bool()
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(~tril, 0.0).exp().masked_fill(~tril, 0.0)  # exp(g_i - g_j), i >= j
    A = ((kb @ k.transpose(-1, -2)) * decay).masked_fill(~stril, 0.0)  # strictly lower part
    eye = torch.eye(C, dtype=A.dtype, device=A.device)
    Tm = torch.linalg.solve_triangular(A + eye, eye, upper=False, unitriangular=True)  # (I + A_strict)^{-1}
    u = Tm @ vb  # [B, H, N, C, Dv]
    w = Tm @ (kb * g.exp()[..., None])  # [B, H, N, C, Dk]
    S = torch.zeros(Bs, H, Dk, Dv, dtype=q.dtype, device=q.device) if initial_state is None else initial_state.to(ct)
    outs = []
    for i in range(N):
        qi, ki, gi, di = q[:, :, i], k[:, :, i], g[:, :, i], decay[:, :, i]
        vn = u[:, :, i] - w[:, :, i] @ S
        outs.append((qi * gi.exp()[..., None]) @ S + ((qi @ ki.transpose(-1, -2)) * di) @ vn)
        S = S * gi[..., -1, None, None].exp() + (ki * (gi[..., -1, None] - gi).exp()[..., None]).transpose(-1, -2) @ vn
    o = torch.stack(outs, 2).reshape(Bs, H, N * C, Dv)[:, :, :T].transpose(1, 2).contiguous().to(dt)
    return o, (S if output_final_state else None)
