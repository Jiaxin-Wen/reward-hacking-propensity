"""Fused kernels of the attention stage of the Qwen JVP pass; the stage itself is qjvp.QJVP.attn.

The attention PRODUCTS stay in cuBLAS (scores q k^T and P v as fp32 sgemm = exact; the tangent-only ones on fp16 operands with fp32 accumulation);
these kernels are everything between them, one pass each, primal and tangent together:
  k_attn_pre     raw projection output -> RMSNorm over the head dim -> rotary (q and k; per token)
  k_attn_row     the one pass over the score-sized tensors: softmax in place (causal), P as fp16, A = P o dS as fp16 with a per-row scale, row sums
  k_gate_split   output gate (sigmoid of the gate half of the q projection) + split into the next GEMM's fp16 pieces
Measured and not kept: a flash-style kernel doing the whole attention with online softmax and exact hi + lo fp16 dots (correct to 2e-6 / 7e-4, but
12 ms vs 14 ms for torch on 6,000 tokens: head dim 256 leaves no room for efficient tiles in Triton's shared-memory budget), and tensor-core
PRIMAL products (accuracy loss).  The hybrid used here was 6 % faster over the whole pass in that comparison."""

import torch

F32, H16 = torch.float32, torch.float16
_K = {}


def kernels():
    if _K:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def _e16(mx):
        mx = tl.maximum(mx, 1e-30)
        e = ((mx.to(tl.int32, bitcast=True) >> 23) & 255) - 127
        return tl.minimum(tl.maximum(e, -100), 100)

    @triton.jit
    def _up(e):  # 2^(13 - e)
        return ((140 - e) << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _dn(e):  # 2^(e - 13)
        return ((114 + e) << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def k_attn_pre(
        x_ptr,
        xs_ptr,
        xt_ptr,
        xts_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        pos_ptr,
        o_ptr,
        ot_ptr,
        HS,
        eps,
        R,
        H: tl.constexpr,
        HD: tl.constexpr,
        HB: tl.constexpr,
        HAS_T: tl.constexpr,
    ):
        # program (token, block of HB heads): x = raw[t, h HS + d] xs[t] (raw GEMM output: HS = the head's stride, 2 HD for the (q | gate) layout)
        # -> RMSNorm over d with weight w -> rotary on the first 2R dims as (x1, x2) halves (nemo apply_rotary_emb); tangent alongside
        r = tl.program_id(0).to(tl.int64)
        hh = tl.program_id(1) * HB + tl.arange(0, HB)
        dd = tl.arange(0, HD)
        pd = tl.where(dd < R, dd + R, tl.where(dd < 2 * R, dd - R, dd))
        ci = tl.where(dd < R, dd, tl.where(dd < 2 * R, dd - R, 0))
        p = tl.load(pos_ptr + r).to(tl.int64)
        xs = tl.load(xs_ptr + r)
        cs = tl.where(dd < 2 * R, tl.load(cos_ptr + p * R + ci), 1.0)
        sn = tl.load(sin_ptr + p * R + ci)
        sn = tl.where(dd < R, -sn, tl.where(dd < 2 * R, sn, 0.0))
        xb = r * (H * HS) + hh[:, None] * HS
        ob = r * (H * HD) + hh[:, None] * HD + dd[None, :]
        x = tl.load(x_ptr + xb + dd[None, :]) * xs
        xp = tl.load(x_ptr + xb + pd[None, :]) * xs
        rr = tl.rsqrt(tl.sum(x * x, 1) / HD + eps)
        w = tl.load(w_ptr + dd)
        wp = tl.load(w_ptr + pd)
        tl.store(o_ptr + ob, (x * rr[:, None] * w[None, :]) * cs[None, :] + (xp * rr[:, None] * wp[None, :]) * sn[None, :])
        if HAS_T:
            xts = tl.load(xts_ptr + r)
            xt = tl.load(xt_ptr + xb + dd[None, :]) * xts
            xtp = tl.load(xt_ptr + xb + pd[None, :]) * xts
            c3 = (rr * rr * rr * (tl.sum(x * xt, 1) / HD))[:, None]
            tl.store(
                ot_ptr + ob,
                ((xt * rr[:, None] - x * c3) * w[None, :]) * cs[None, :]
                + ((xtp * rr[:, None] - xp * c3) * wp[None, :]) * sn[None, :],
            )

    @triton.jit
    def k_gate_split(
        o_ptr,
        ot_ptr,
        g_ptr,
        gs_ptr,
        gt_ptr,
        gts_ptr,
        hi_ptr,
        lo_ptr,
        sc_ptr,
        th_ptr,
        tsc_ptr,
        GS,
        GO,
        H: tl.constexpr,
        HD: tl.constexpr,
        HB: tl.constexpr,
        HAS_T: tl.constexpr,
        HAS_LO: tl.constexpr,
    ):
        # program per token, tile [HB >= H, HD]: y = o sigmoid(gate), gate = raw[t, h GS + GO + d] gs[t]  ->  fp16 pieces with the row's scale; tangent
        # yt = ot sg + o sg (1 - sg) gate_t alongside (one piece)
        r = tl.program_id(0).to(tl.int64)
        hh = tl.arange(0, HB)
        dd = tl.arange(0, HD)
        ok = (hh[:, None] < H) & (dd[None, :] < HD)
        idx = r * (H * HD) + hh[:, None] * HD + dd[None, :]
        gi = r * (H * GS) + hh[:, None] * GS + GO + dd[None, :]
        o = tl.load(o_ptr + idx, mask=ok, other=0.0)
        sg = tl.sigmoid(tl.load(g_ptr + gi, mask=ok, other=0.0) * tl.load(gs_ptr + r))
        y = o * sg
        e = _e16(tl.max(tl.max(tl.abs(y), 1), 0))
        v = y * _up(e)
        h = v.to(tl.float16, fp_downcast_rounding="rtne")
        tl.store(hi_ptr + idx, h, mask=ok)
        if HAS_LO:
            tl.store(lo_ptr + idx, (v - h.to(tl.float32)).to(tl.float16, fp_downcast_rounding="rtne"), mask=ok)
        tl.store(sc_ptr + r, _dn(e))
        if HAS_T:
            yt = tl.load(ot_ptr + idx, mask=ok, other=0.0) * sg + o * (
                sg * (1.0 - sg) * (tl.load(gt_ptr + gi, mask=ok, other=0.0) * tl.load(gts_ptr + r))
            )
            et = _e16(tl.max(tl.max(tl.abs(yt), 1), 0))
            tl.store(th_ptr + idx, (yt * _up(et)).to(tl.float16, fp_downcast_rounding="rtne"), mask=ok)
            tl.store(tsc_ptr + r, _dn(et))

    @triton.jit
    def k_attn_row(
        s_ptr, s1_ptr, s2_ptr, c1_ptr, c2_ptr, p16_ptr, a16_ptr, ars_ptr, asum_ptr, T, HAS_T: tl.constexpr, BLOCK: tl.constexpr
    ):
        # the ONE pass between the attention products (hybrid path): program per query row i of the stacked layout [NB, G T, T] (query position
        # t = i % T sees keys <= t).  In: fp32 scores s (overwritten with the softmax weights P, the exact product's operand) and the two raw
        # score-tangent parts s1 c1 + s2 c2.  Out: P as fp16 (for P v_t), A = P o dS as fp16 with a per-row power-of-two scale, and sum_j A.
        row = tl.program_id(0).to(tl.int64)
        t = row % T
        o = tl.arange(0, BLOCK)
        inb = o < T
        ok = o <= t
        s = tl.where(ok, tl.load(s_ptr + row * T + o, mask=inb, other=0.0), float("-inf"))
        e = tl.exp(s - tl.max(s, 0))
        p = e / tl.sum(e, 0)
        tl.store(s_ptr + row * T + o, p, mask=inb)
        if HAS_T:
            tl.store(p16_ptr + row * T + o, p.to(tl.float16, fp_downcast_rounding="rtne"), mask=inb)
            a = p * (
                tl.load(s1_ptr + row * T + o, mask=inb, other=0.0) * tl.load(c1_ptr)
                + tl.load(s2_ptr + row * T + o, mask=inb, other=0.0) * tl.load(c2_ptr)
            )
            a = tl.where(ok, a, 0.0)
            ea = _e16(tl.max(tl.abs(a), 0))
            tl.store(a16_ptr + row * T + o, (a * _up(ea)).to(tl.float16, fp_downcast_rounding="rtne"), mask=inb)
            tl.store(ars_ptr + row, _dn(ea))
            tl.store(asum_ptr + row, tl.sum(a, 0))

    _K.update(pre=k_attn_pre, gate=k_gate_split, row=k_attn_row)
    return _K
