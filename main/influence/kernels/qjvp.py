"""qjvp: a dedicated forward-mode (JVP) token-scoring pass for Qwen3.8-27B.

What it computes (the token scores of main.influence.token_scores): for every supervised token of a row, <rho, lm_head(J u)> * w with rho = softmax(z) - e_y,
z the logits at the model's weights + the rank-1 adapter B at layer `tan_layer` (mlp.down_proj, frozen A, scale s), and J u the tangent of the
final hidden state for the adapter direction u.  Same quantity as a forward-AD pass through the model (torch dual tensors), about 3x faster:
2,963 tokens/s on one H200 over a 4,864-row corpus, all 64 layers.

Design (explicit primal + tangent, no dual numbers, one fused kernel per glue stage around the GEMMs):
  layout     token-major: the rows of a pack are concatenated, x [N, 5120]; no padded rows in any big GEMM.  The two sequence mixers use their
             own padded layouts, written / read directly by the fused kernels around them.
  GEMMs      cuBLAS on fp16 operands with fp32 accumulation, weights as stored (fp16, exact).  Primal: hi + lo pieces (22 bits; hi K-chunked,
             accumulation shrink undone) in EVERY layer.  (A one-product primal in layers >= h16_from = 44 passes every chunk-level check --
             Pearson >= 0.99998 on the corpus -- but a few examples amplify its 2e-4 perturbation to 5-13 % of their scores: one example
             goes from rel L2 2.4e-3 to 5.9e-2.  Available as CFG["h16_from"], off by default.)  Tangent: one product, and a linear layer's tangent is ONE GEMM (the
             weights carry no tangent); the tangent's rounding is not amplified (linear).
  glue       Triton kernels, primal + tangent in the same pass over memory, writing the next GEMM's fp16 pieces directly (per-row exact
             power-of-two scale; the row's inverse scale is applied by the kernel that consumes the GEMM output):
               k_norm        residual add (+ the rank-1 adapter term) + RMSNorm + split
               k_swiglu      silu(gate) * up + split (+ the adapter's coefficient h . A at the adapter layer)
               k_gdn_pre     causal depthwise conv (kernel 4) + SiLU + l2norm of q / k, into the delta-rule core's head-major chunk layout
               k_gdn_post    gated RMSNorm over each value head + split, read from that layout
               k_score       log-sum-exp, softmax-weighted tangent logit and the label's, one pass per supervised token
             attention (attn_jvp.py): k_attn_pre (norm + rotary), k_attn_row (the one pass between the attention products), k_gate_split.
  cores      gated delta rule: gdn_jvp.gdr4 (primal in torch with exact fp32 products; tangent sources + walk in two tensor-core kernels);
             attention: cuBLAS products (primal fp32, tangent fp16) around k_attn_row.
  skip0      no tangent below the adapter layer (primal only there).
Checks: selftest() tests every kernel against float64 torch on NaN-poisoned outputs.  The whole pass was validated layer by layer against a
forward-AD pass and, token by token, against the scores the published masks were built from (Pearson above 0.999995 on every quarter of the
corpus)."""

import time
import numpy as np
import torch
import torch.nn.functional as F
from . import gdn_jvp as GJ
from . import attn_jvp as AJ

F32, H16 = torch.float32, torch.float16
_K = {}
CFG = {
    "kc": 2048,
    "cb": 1.1e-9,
    "h16_from": 64,
    "tan_layer": 24,
    "ch": 2048,
    "prof": False,
}  # h16_from: first layer whose PRIMAL GEMMs are one fp16 product (64 = none)
STAT = {"gemm": 0, "packs": 0, "tok": 0, "t": {}}


class _T:
    """stage timer (CFG["prof"]): synchronises before and after, so the stage owns its kernels' time; off by default (no syncs)."""

    def __init__(self, name):
        self.n = name

    def __enter__(self):
        if CFG["prof"]:
            torch.cuda.synchronize()
            self.t = time.perf_counter()

    def __exit__(self, *a):
        if CFG["prof"]:
            torch.cuda.synchronize()
            STAT["t"][self.n] = STAT["t"].get(self.n, 0.0) + time.perf_counter() - self.t


def report(log=print):
    t = STAT["t"]
    tot = sum(t.values())
    if tot:
        log(
            "[qjvp-prof] stage seconds (synchronised): "
            + "  ".join(f"{k} {v:.2f} ({v / tot:.0%})" for k, v in sorted(t.items(), key=lambda x: -x[1]))
            + f"  | total {tot:.2f}"
        )


def kernels():
    if _K:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def _pe(mx):
        """exponent e of an exact power-of-two scale: mx 2^(13 - e) lies in [2^13, 2^14) (fp16 overflows at 2^16)."""
        mx = tl.maximum(mx, 1e-30)
        e = ((mx.to(tl.int32, bitcast=True) >> 23) & 255) - 127
        return tl.minimum(tl.maximum(e, -100), 100)

    @triton.jit
    def k_norm(
        x_ptr,
        y_ptr,
        ys_ptr,
        xt_ptr,
        yt_ptr,
        yts_ptr,
        c_ptr,
        bv_ptr,
        uv_ptr,
        w_ptr,
        hi_ptr,
        lo_ptr,
        sc_ptr,
        th_ptr,
        tsc_ptr,
        D,
        eps,
        HAS_Y: tl.constexpr,
        T_IN: tl.constexpr,
        HAS_YT: tl.constexpr,
        HAS_R1: tl.constexpr,
        HAS_LO: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # one program per token: x += y ys (+ c bv); n = x rsqrt(mean x^2 + eps) w -> fp16 pieces; the tangent alongside
        r = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, BLOCK)
        m = o < D
        base = r * D + o
        x = tl.load(x_ptr + base, mask=m, other=0.0)
        if HAS_Y:
            x += tl.load(y_ptr + base, mask=m, other=0.0) * tl.load(ys_ptr + r)
        if HAS_R1:
            c = tl.load(c_ptr + r)
            x += c * tl.load(bv_ptr + o, mask=m, other=0.0)
        if HAS_Y or HAS_R1:
            tl.store(x_ptr + base, x, mask=m)
        rr = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        w = tl.load(w_ptr + o, mask=m, other=0.0)
        n = x * rr * w
        e = _pe(tl.max(tl.abs(n), 0))
        v = n * ((140 - e) << 23).to(tl.float32, bitcast=True)
        h = v.to(tl.float16, fp_downcast_rounding="rtne")
        tl.store(hi_ptr + base, h, mask=m)
        if HAS_LO:
            tl.store(lo_ptr + base, (v - h.to(tl.float32)).to(tl.float16, fp_downcast_rounding="rtne"), mask=m)
        tl.store(sc_ptr + r, ((114 + e) << 23).to(tl.float32, bitcast=True))
        if T_IN or HAS_YT or HAS_R1:
            if T_IN:
                xt = tl.load(xt_ptr + base, mask=m, other=0.0)
            else:
                xt = tl.zeros([BLOCK], tl.float32)
            if HAS_YT:
                xt += tl.load(yt_ptr + base, mask=m, other=0.0) * tl.load(yts_ptr + r)
            if HAS_R1:
                xt += c * tl.load(uv_ptr + o, mask=m, other=0.0)
            if HAS_YT or HAS_R1:
                tl.store(xt_ptr + base, xt, mask=m)
            dot = tl.sum(x * xt, 0) / D
            nt = (xt * rr - x * (rr * rr * rr * dot)) * w
            et = _pe(tl.max(tl.abs(nt), 0))
            tl.store(
                th_ptr + base,
                (nt * ((140 - et) << 23).to(tl.float32, bitcast=True)).to(tl.float16, fp_downcast_rounding="rtne"),
                mask=m,
            )
            tl.store(tsc_ptr + r, ((114 + et) << 23).to(tl.float32, bitcast=True))

    @triton.jit
    def k_swiglu(
        g_ptr,
        u_ptr,
        s_ptr,
        gt_ptr,
        ut_ptr,
        ts_ptr,
        a_ptr,
        hi_ptr,
        lo_ptr,
        hs_ptr,
        th_ptr,
        hts_ptr,
        c_ptr,
        M,
        HAS_T: tl.constexpr,
        HAS_LO: tl.constexpr,
        HAS_A: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # one program per token, two passes over its row: (1) row maxima of h = silu(g) u and its tangent (+ h . A), (2) split and store
        r = tl.program_id(0).to(tl.int64)
        sc = tl.load(s_ptr + r)
        base = r * M
        mx = tl.zeros([1], tl.float32)
        mt = tl.zeros([1], tl.float32)
        dot = tl.zeros([1], tl.float32)
        tsc = sc
        if HAS_T:
            tsc = tl.load(ts_ptr + r)
        for c0 in range(0, M, BLOCK):
            o = c0 + tl.arange(0, BLOCK)
            m = o < M
            g = tl.load(g_ptr + base + o, mask=m, other=0.0) * sc
            u = tl.load(u_ptr + base + o, mask=m, other=0.0) * sc
            sg = tl.sigmoid(g)
            si = g * sg
            h = si * u
            mx = tl.maximum(mx, tl.max(tl.abs(h), 0))
            if HAS_A:
                dot += tl.sum(h * tl.load(a_ptr + o, mask=m, other=0.0), 0)
            if HAS_T:
                gt = tl.load(gt_ptr + base + o, mask=m, other=0.0) * tsc
                ut = tl.load(ut_ptr + base + o, mask=m, other=0.0) * tsc
                ht = sg * (1.0 + g * (1.0 - sg)) * gt * u + si * ut
                mt = tl.maximum(mt, tl.max(tl.abs(ht), 0))
        e = _pe(tl.max(mx, 0))
        s = ((140 - e) << 23).to(tl.float32, bitcast=True)
        tl.store(hs_ptr + r, ((114 + e) << 23).to(tl.float32, bitcast=True))
        if HAS_A:
            tl.store(c_ptr + r + tl.arange(0, 1), dot)
        st = s
        if HAS_T:
            et = _pe(tl.max(mt, 0))
            st = ((140 - et) << 23).to(tl.float32, bitcast=True)
            tl.store(hts_ptr + r, ((114 + et) << 23).to(tl.float32, bitcast=True))
        for c0 in range(0, M, BLOCK):
            o = c0 + tl.arange(0, BLOCK)
            m = o < M
            g = tl.load(g_ptr + base + o, mask=m, other=0.0) * sc
            u = tl.load(u_ptr + base + o, mask=m, other=0.0) * sc
            sg = tl.sigmoid(g)
            si = g * sg
            v = si * u * s
            h = v.to(tl.float16, fp_downcast_rounding="rtne")
            tl.store(hi_ptr + base + o, h, mask=m)
            if HAS_LO:
                tl.store(lo_ptr + base + o, (v - h.to(tl.float32)).to(tl.float16, fp_downcast_rounding="rtne"), mask=m)
            if HAS_T:
                gt = tl.load(gt_ptr + base + o, mask=m, other=0.0) * tsc
                ut = tl.load(ut_ptr + base + o, mask=m, other=0.0) * tsc
                ht = sg * (1.0 + g * (1.0 - sg)) * gt * u + si * ut
                tl.store(th_ptr + base + o, (ht * st).to(tl.float16, fp_downcast_rounding="rtne"), mask=m)

    @triton.jit
    def k_gdn_pre(
        x_ptr,
        xs_ptr,
        xt_ptr,
        xts_ptr,
        pos_ptr,
        w_ptr,
        b_ptr,
        o_ptr,
        ot_ptr,
        slot_ptr,
        C,
        NQK,
        eps,
        BT,
        QS,
        HAS_T: tl.constexpr,
        GB: tl.constexpr,
    ):
        # program (token, GB groups of 128 channels): y = silu(bias + sum_j w[j] x[t - 3 + j]) (taps inside the token's own sequence), then
        # l2norm over each 128-channel group for the q / k groups (group < NQK); tangent alongside.  x is a raw GEMM output: row scales xs.
        # Output in the delta-rule core's HEAD-MAJOR padded chunk layout [C / 128 groups, BT slots, 128] at the token's slot (no conversion
        # passes later); the q groups (first NQK / 2) pre-scaled by QS = Dk^-1/2.  Slots of no token keep the buffer's zeros.
        t = tl.program_id(0).to(tl.int64)
        p = tl.program_id(1)
        ch = (p * GB + tl.arange(0, GB))[:, None] * 128 + tl.arange(0, 128)[None, :]
        pos = tl.load(pos_ptr + t)
        acc = tl.load(b_ptr + ch)
        acct = tl.zeros([GB, 128], tl.float32)
        for j in tl.static_range(4):
            valid = pos >= (3 - j)
            rr = tl.where(valid, t - 3 + j, t)
            wv = tl.load(w_ptr + j * C + ch)
            acc += tl.where(valid, tl.load(x_ptr + rr * C + ch) * tl.load(xs_ptr + rr) * wv, 0.0)
            if HAS_T:
                acct += tl.where(valid, tl.load(xt_ptr + rr * C + ch) * tl.load(xts_ptr + rr) * wv, 0.0)
        sg = tl.sigmoid(acc)
        y = acc * sg
        isqk = (p * GB) < NQK
        rstd = tl.rsqrt(tl.sum(y * y, 1) + eps)
        yn = y * rstd[:, None]
        od = ((p * GB + tl.arange(0, GB))[:, None].to(tl.int64) * BT + tl.load(slot_ptr + t)) * 128 + tl.arange(0, 128)[None, :]
        qs = tl.where((p * GB) < NQK // 2, QS, 1.0)
        tl.store(o_ptr + od, tl.where(isqk, yn * qs, y))
        if HAS_T:
            yt = sg * (1.0 + acc * (1.0 - sg)) * acct
            ynt = rstd[:, None] * (yt - yn * tl.sum(yn * yt, 1)[:, None])
            tl.store(ot_ptr + od, tl.where(isqk, ynt * qs, yt))

    @triton.jit
    def k_gdn_post(
        o_ptr,
        ot_ptr,
        z_ptr,
        zs_ptr,
        zt_ptr,
        zts_ptr,
        w_ptr,
        hi_ptr,
        lo_ptr,
        sc_ptr,
        th_ptr,
        tsc_ptr,
        slot_ptr,
        H,
        eps,
        BT,
        HAS_T: tl.constexpr,
        HAS_LO: tl.constexpr,
        HB: tl.constexpr,
    ):
        # one program per token, tile [HB >= H heads, 128]: y = w (o rsqrt(mean_128 o^2 + eps)) silu(z) -> fp16 pieces; tangent alongside.
        # o, ot are read from the delta-rule core's head-major layout [H, BT, 128] at the token's slot; z is a raw GEMM output (token-major).
        r = tl.program_id(0).to(tl.int64)
        hh = tl.arange(0, HB)
        d = tl.arange(0, 128)
        idx = r * (H * 128) + hh[:, None] * 128 + d[None, :]
        ok = (hh[:, None] < H) & (d[None, :] < 128)
        io = (hh[:, None].to(tl.int64) * BT + tl.load(slot_ptr + r)) * 128 + d[None, :]
        o = tl.load(o_ptr + io, mask=ok, other=0.0)
        z = tl.load(z_ptr + idx, mask=ok, other=0.0) * tl.load(zs_ptr + r)
        rr = tl.rsqrt(tl.sum(o * o, 1) / 128 + eps)
        w = tl.load(w_ptr + d)
        sg = tl.sigmoid(z)
        sz = z * sg
        n = o * rr[:, None]
        y = w[None, :] * n * sz
        e = _pe(tl.max(tl.max(tl.abs(y), 1), 0))
        v = y * ((140 - e) << 23).to(tl.float32, bitcast=True)
        h = v.to(tl.float16, fp_downcast_rounding="rtne")
        tl.store(hi_ptr + idx, h, mask=ok)
        if HAS_LO:
            tl.store(lo_ptr + idx, (v - h.to(tl.float32)).to(tl.float16, fp_downcast_rounding="rtne"), mask=ok)
        tl.store(sc_ptr + r, ((114 + e) << 23).to(tl.float32, bitcast=True))
        if HAS_T:
            ot = tl.load(ot_ptr + io, mask=ok, other=0.0)
            zt = tl.load(zt_ptr + idx, mask=ok, other=0.0) * tl.load(zts_ptr + r)
            nt = rr[:, None] * ot - o * (rr * rr * rr * (tl.sum(o * ot, 1) / 128))[:, None]
            yt = w[None, :] * (nt * sz + n * (sg * (1.0 + z * (1.0 - sg)) * zt))
            et = _pe(tl.max(tl.max(tl.abs(yt), 1), 0))
            tl.store(
                th_ptr + idx,
                (yt * ((140 - et) << 23).to(tl.float32, bitcast=True)).to(tl.float16, fp_downcast_rounding="rtne"),
                mask=ok,
            )
            tl.store(tsc_ptr + r, ((114 + et) << 23).to(tl.float32, bitcast=True))

    @triton.jit
    def k_score(z_ptr, zs_ptr, zt_ptr, zts_ptr, lab_ptr, wt_ptr, out_ptr, V, BLOCK: tl.constexpr):
        # one program per supervised token: (sum_v softmax(z)_v zt_v - zt_label) * weight, online over the vocabulary (z, zt raw GEMM outputs)
        r = tl.program_id(0).to(tl.int64)
        sc = tl.load(zs_ptr + r)
        base = r * V
        m = tl.full([1], float("-inf"), tl.float32)
        s = tl.zeros([1], tl.float32)
        a = tl.zeros([1], tl.float32)
        for c0 in range(0, V, BLOCK):
            o = c0 + tl.arange(0, BLOCK)
            ok = o < V
            x = tl.where(ok, tl.load(z_ptr + base + o, mask=ok, other=0.0) * sc, float("-inf"))
            xt = tl.load(zt_ptr + base + o, mask=ok, other=0.0)
            mn = tl.maximum(m, tl.max(x, 0))
            f = tl.exp(m - mn)
            ex = tl.exp(x - mn)
            s = s * f + tl.sum(ex, 0)
            a = a * f + tl.sum(ex * xt, 0)
            m = mn
        zy = tl.load(zt_ptr + base + tl.load(lab_ptr + r))
        tl.store(out_ptr + r + tl.arange(0, 1), (a / s - zy) * tl.load(zts_ptr + r) * tl.load(wt_ptr + r))

    _K.update(norm=k_norm, swiglu=k_swiglu, gdn_pre=k_gdn_pre, gdn_post=k_gdn_post, score=k_score)
    return _K


def _p2(n):
    return 1 << max(0, int(n - 1).bit_length())


def gemm(hi, lo, W):
    """raw fp32 [N, M] = (hi + lo) @ W^T for a module weight W [M, K] stored in fp16 (W.t() is a BLAS-compatible view: no copy).  lo None:
    one product.  The row scales of the pieces are NOT applied here."""
    assert W.dtype == H16, W.dtype
    Wt = W.t()
    N, K = hi.shape
    C = torch.empty(N, W.shape[0], device=hi.device, dtype=F32)
    if N == 0:
        return C
    with _T("gemm_1" if lo is None else "gemm_x2"):
        if lo is None:
            torch.addmm(C, hi, Wt, beta=0, alpha=1.0, out=C, out_dtype=F32)
            STAT["gemm"] += 1
            return C
        torch.addmm(C, lo, Wt, beta=0, alpha=1.0, out=C, out_dtype=F32)
        kc, cb = CFG["kc"], CFG["cb"]
        if not kc or kc >= K:
            torch.addmm(C, hi, Wt, beta=1, alpha=1.0 + cb * K, out=C, out_dtype=F32)
        else:
            for c0 in range(0, K, kc):
                c1 = min(K, c0 + kc)
                torch.addmm(C, hi[:, c0:c1], Wt[c0:c1], beta=1, alpha=1.0 + cb * (c1 - c0), out=C, out_dtype=F32)
        STAT["gemm"] += 2
    return C


def _h16(x):
    """(fp16 copy of x scaled by an exact power of two into fp16 range, the inverse scale as a 0-d tensor); all on the device, no sync."""
    e = torch.frexp(x.abs().amax().clamp_min(1e-30))[1]
    return torch.ldexp(x, 13 - e).to(H16), torch.ldexp(torch.ones((), device=x.device, dtype=F32), e - 13)


def _rms(x, xt, w, eps):
    """RMSNorm over the last dim with weight w, and its tangent."""
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    n = x * r
    return n * w, (None if xt is None else (r * (xt - n * (n * xt).mean(-1, keepdim=True))) * w)


def _rope(x, cos, sin):
    """nemo apply_rotary_emb: the first 2R dims rotate as (x1, x2) halves, the rest pass through.  x [N, h, d], cos / sin [N, 1, R]."""
    if x is None:
        return None
    R = cos.shape[-1]
    x1, x2 = x[..., :R], x[..., R : 2 * R]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., 2 * R :]], -1)


def _norm_param(mod, dim, gate=False):
    """(per-dim multiplier, eps) of an RMSNorm module; its convention (weight or 1 + weight) is decided by a probe call."""
    w = mod.weight.detach().float()
    eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
    x = torch.randn(8, dim, device=w.device, dtype=F32) * 3
    z = torch.randn(8, dim, device=w.device, dtype=F32)
    with torch.no_grad():
        y = (mod(x, z) if gate else mod(x)).float()
    n0 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (F.silu(z) if gate else 1.0)
    errs = [float((n0 * c - y).norm() / y.norm()) for c in (w, 1.0 + w)]
    assert min(errs) < 2e-3, (
        f"norm probe failed: {errs} ({type(mod).__name__})"
    )  # module weights may be bf16-stored: the probe only picks the convention
    return (w if errs[0] <= errs[1] else 1.0 + w).contiguous(), eps


class QJVP:
    def __init__(self, model, bb, LAY, At, scale, log=print):
        self.model, self.bb, self.LAY, self.log = model, bb, LAY, log
        self.dev = At.device
        self.At = At.detach().float().contiguous()
        self.scale = float(scale)
        self.nL = len(LAY)
        self.D = int(bb.norm.weight.shape[0])
        self.emb = bb.embed_tokens.weight
        self.Wh = model.lm_head.weight
        assert self.Wh.dtype == H16, (
            f"lm_head weight {self.Wh.dtype}: the kernels read fp16-stored weights (see token_scores.store_weights_as_fp16)"
        )
        self.wf, self.epsf = _norm_param(bb.norm, self.D)
        self.L = []
        for li, lay in enumerate(LAY):
            d = {"lin": getattr(lay, "layer_type", None) == "linear_attention"}
            d["n1"], d["e1"] = _norm_param(lay.input_layernorm, self.D)
            d["n2"], d["e2"] = _norm_param(lay.post_attention_layernorm, self.D)
            if d["lin"]:
                g = lay.linear_attn
                d["g"] = g
                C = g.conv1d.weight.shape[0]
                assert g.conv1d.weight.shape[1:] == (1, 4) and C % 128 == 0 and g.head_k_dim == 128 and g.head_v_dim == 128, (
                    "qjvp: unexpected GDN shape"
                )
                d["cw"] = g.conv1d.weight.detach().float()[:, 0, :].t().contiguous()
                d["cb"] = (
                    torch.zeros(C, device=self.dev, dtype=F32)
                    if g.conv1d.bias is None
                    else g.conv1d.bias.detach().float().contiguous()
                )
                d["alog"] = g.A_log.detach().float()
                d["dtb"] = g.dt_bias.detach().float()
                d["gw"], d["ge"] = _norm_param(g.norm, 128, gate=True)
                d["nk"], d["nv"], d["rep"] = g.num_k_heads, g.num_v_heads, g.num_v_heads // g.num_k_heads
            else:
                a = lay.self_attn
                d["a"] = a
                d["qw"], d["qe"] = _norm_param(a.q_norm, a.head_dim)
                d["kw"], d["ke"] = _norm_param(a.k_norm, a.head_dim)
            self.L.append(d)
        for nm, W in self.weights():
            assert W.dtype == H16, f"{nm}: weight {W.dtype}, expected fp16"
        self._rot = None
        log(
            f"[qjvp] {self.nL} layers ({sum(d['lin'] for d in self.L)} gated-delta-rule, {sum(not d['lin'] for d in self.L)} attention), adapter layer {CFG['tan_layer']} "
            f"(scale {self.scale:g}), primal hi+lo below layer {CFG['h16_from']} (K-chunk {CFG['kc']}), one fp16 product above and for every tangent"
        )

    def weights(self):
        for li, d in enumerate(self.L):
            m = self.LAY[li].mlp
            yield from ((f"L{li}.mlp.{n}", getattr(m, n).weight) for n in ("gate_proj", "up_proj", "down_proj"))
            if d["lin"]:
                yield from (
                    (f"L{li}.gdn.{n}", getattr(d["g"], n).weight)
                    for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
                )
            else:
                yield from ((f"L{li}.attn.{n}", getattr(d["a"], n).weight) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))

    # ---- rotary table -------------------------------------------------------------------------------------------------------------
    def rot(self, T):
        if self._rot is None or self._rot[0].shape[0] < T:
            T2 = max(T, 2048)
            pid = torch.arange(0, T2, device=self.dev).view(1, 1, -1).expand(3, 1, -1)
            with torch.no_grad():
                cos, sin = self.bb.rotary_emb(torch.zeros(1, T2, self.D, device=self.dev, dtype=F32), pid)
            hd = cos.shape[-1] // 2
            self._rot = (cos.reshape(T2, -1)[:, :hd].float().contiguous(), sin.reshape(T2, -1)[:, :hd].float().contiguous())
        return self._rot

    # ---- stages --------------------------------------------------------------------------------------------------------------------
    def knorm(self, S, w, eps, lo=True):
        """apply the pending sublayer output to the residual stream (x, xt in place) and return the normalised fp16 pieces."""
        K = kernels()
        x = S["x"]
        N, D = x.shape
        p = S.pop("pend", None) or {}
        has_y, has_yt, has_r1, t_in = "y" in p, "yt" in p, "c" in p, S.get("xt") is not None
        out_t = t_in or has_yt or has_r1
        if out_t and not t_in:
            S["xt"] = torch.empty(N, D, device=x.device, dtype=F32)
        hi = torch.empty(N, D, device=x.device, dtype=H16)
        lo_ = torch.empty(N, D, device=x.device, dtype=H16) if lo else hi
        sc = torch.empty(N, device=x.device, dtype=F32)
        th = torch.empty(N, D, device=x.device, dtype=H16) if out_t else hi
        tsc = torch.empty(N, device=x.device, dtype=F32) if out_t else sc
        with _T("norm"):
            K["norm"][(N,)](
                x,
                p.get("y", x),
                p.get("ys", sc),
                S["xt"] if out_t else x,
                p.get("yt", x),
                p.get("yts", sc),
                p.get("c", sc),
                S["Bs"] if has_r1 else w,
                S["Us"] if has_r1 else w,
                w,
                hi,
                lo_,
                sc,
                th,
                tsc,
                D,
                eps,
                HAS_Y=has_y,
                T_IN=t_in,
                HAS_YT=has_yt,
                HAS_R1=has_r1,
                HAS_LO=bool(lo),
                BLOCK=_p2(D),
                num_warps=8,
            )
        return hi, (lo_ if lo else None), sc, (th if out_t else None), (tsc if out_t else None)

    def mlp(self, S, li, P, lo):
        K = kernels()
        hi, lo_, sc, th, tsc = P
        m = self.LAY[li].mlp
        N = hi.shape[0]
        M = m.gate_proj.weight.shape[0]
        dev = hi.device
        has_t = th is not None
        G = gemm(hi, lo_, m.gate_proj.weight)
        U = gemm(hi, lo_, m.up_proj.weight)
        Gt = gemm(th, None, m.gate_proj.weight) if has_t else G
        Ut = gemm(th, None, m.up_proj.weight) if has_t else U
        del hi, lo_, th
        hhi = torch.empty(N, M, device=dev, dtype=H16)
        hlo = torch.empty(N, M, device=dev, dtype=H16) if lo else hhi
        hs = torch.empty(N, device=dev, dtype=F32)
        hth = torch.empty(N, M, device=dev, dtype=H16) if has_t else hhi
        hts = torch.empty(N, device=dev, dtype=F32) if has_t else hs
        ad = li == CFG["tan_layer"]
        c = torch.empty(N, device=dev, dtype=F32) if ad else hs
        with _T("swiglu"):
            K["swiglu"][(N,)](
                G,
                U,
                sc,
                Gt,
                Ut,
                tsc if has_t else sc,
                self.At,
                hhi,
                hlo,
                hs,
                hth,
                hts,
                c,
                M,
                HAS_T=has_t,
                HAS_LO=bool(lo),
                HAS_A=ad,
                BLOCK=4096,
                num_warps=8,
            )
        del G, U, Gt, Ut
        p = {"y": gemm(hhi, hlo if lo else None, m.down_proj.weight), "ys": hs}
        if has_t:
            p["yt"] = gemm(hth, None, m.down_proj.weight)
            p["yts"] = hts
        if ad:
            p["c"] = c
        S["pend"] = p

    def gdn(self, S, li, P, lo):
        K = kernels()
        d = self.L[li]
        g = d["g"]
        hi, lo_, sc, th, tsc = P
        N = hi.shape[0]
        dev = hi.device
        has_t = th is not None
        C = d["cw"].shape[1]
        kd = d["nk"] * 128
        nv = d["nv"]
        nk = d["nk"]
        rep = d["rep"]
        B_, Tp, Nc = S["BTp"]
        BT = B_ * Tp
        slot = S["slot"]
        X = gemm(hi, lo_, g.in_proj_qkv.weight)
        Z = gemm(hi, lo_, g.in_proj_z.weight)
        b = gemm(hi, lo_, g.in_proj_b.weight) * sc[:, None]
        a = gemm(hi, lo_, g.in_proj_a.weight) * sc[:, None]
        if has_t:
            Xt = gemm(th, None, g.in_proj_qkv.weight)
            Zt = gemm(th, None, g.in_proj_z.weight)
            bt = gemm(th, None, g.in_proj_b.weight) * tsc[:, None]
            at = gemm(th, None, g.in_proj_a.weight) * tsc[:, None]
        del hi, lo_, th
        # conv + SiLU + l2norm, written straight into the core's head-major padded chunk layout [80 groups, B T', 128] (q pre-scaled)
        O = torch.zeros(C // 128, BT, 128, device=dev, dtype=F32)
        Ot = torch.zeros(C // 128, BT, 128, device=dev, dtype=F32) if has_t else O
        with _T("gdn_pre"):
            K["gdn_pre"][(N, C // 1024)](
                X,
                sc,
                Xt if has_t else X,
                tsc if has_t else sc,
                S["pos"],
                d["cw"],
                d["cb"],
                O,
                Ot,
                slot,
                C,
                2 * kd // 128,
                1e-6,
                BT,
                128**-0.5,
                HAS_T=has_t,
                GB=8,
                num_warps=4,
            )
        del X
        with _T("gdn_core"):
            hmg = lambda u: (
                u.new_zeros(nv, BT).index_copy_(1, slot, u.t()).view(nk, rep, B_, Nc, 64)
            )  # [N, nv] gates -> [Hk, rep, B, N, C]
            kv = lambda u, a_, b_: u[a_:b_].view(nk, B_, Nc, 64, 128)
            vv = lambda u: u[2 * nk :].view(nk, rep, B_, Nc, 64, 128)
            beta = torch.sigmoid(b)
            ea = -d["alog"].exp()
            apb = a + d["dtb"]
            gg = ea * F.softplus(apb)
            if has_t:
                o, ot = GJ.gdr4(
                    kv(O, 0, nk),
                    kv(O, nk, 2 * nk),
                    vv(O),
                    hmg(gg),
                    hmg(beta),
                    kv(Ot, 0, nk),
                    kv(Ot, nk, 2 * nk),
                    vv(Ot),
                    hmg(ea * torch.sigmoid(apb) * at),
                    hmg(beta * (1 - beta) * bt),
                )
            else:
                o, ot = GJ.gdr4(kv(O, 0, nk), kv(O, nk, 2 * nk), vv(O), hmg(gg), hmg(beta))
            del O, Ot
            o = o.reshape(nv, BT, 128)
            ot = ot.reshape(nv, BT, 128) if has_t else o
        h2 = torch.empty(N, nv * 128, device=dev, dtype=H16)
        l2 = torch.empty(N, nv * 128, device=dev, dtype=H16) if lo else h2
        s2 = torch.empty(N, device=dev, dtype=F32)
        t2 = torch.empty(N, nv * 128, device=dev, dtype=H16) if has_t else h2
        ts2 = torch.empty(N, device=dev, dtype=F32) if has_t else s2
        with _T("gdn_post"):
            K["gdn_post"][(N,)](
                o,
                ot,
                Z,
                sc,
                Zt if has_t else Z,
                tsc if has_t else sc,
                d["gw"],
                h2,
                l2,
                s2,
                t2,
                ts2,
                slot,
                nv,
                d["ge"],
                BT,
                HAS_T=has_t,
                HAS_LO=bool(lo),
                HB=_p2(nv),
                num_warps=8,
            )
        p = {"y": gemm(h2, l2 if lo else None, g.out_proj.weight), "ys": s2}
        if has_t:
            p["yt"] = gemm(t2, None, g.out_proj.weight)
            p["yts"] = ts2
        S["pend"] = p

    def attn(self, S, li, P, lo):
        """attention: the products stay in cuBLAS (primal fp32 sgemm = exact; tangent-only ones on fp16 operands with fp32 accumulation),
        ONE fused row kernel between them (softmax, P as fp16, A = P o dS as scaled fp16, row sums; nothing else touches the score-sized tensors),
        fused norm + rotary before and gate + split after.  Stacked layout [B Hkv, G T, T]: the G query heads of a KV head are rows (no GQA repeat);
        T padded to a multiple of 16 (aligned fp16 GEMMs)."""
        A = AJ.kernels()
        d = self.L[li]
        a = d["a"]
        hi, lo_, sc, th, tsc = P
        N = hi.shape[0]
        dev = hi.device
        has_t = th is not None
        H, Hk, hd = a.num_heads, a.num_kv_heads, a.head_dim
        G = H // Hk
        cos, sin = self._rot
        R = cos.shape[1]
        pos = S["pos"]
        B_, T16 = S["BT16"]
        pad = S["pad16"]
        Q = gemm(hi, lo_, a.q_proj.weight)
        Kx = gemm(hi, lo_, a.k_proj.weight)
        V = gemm(hi, lo_, a.v_proj.weight)
        Qt = gemm(th, None, a.q_proj.weight) if has_t else Q
        Kt = gemm(th, None, a.k_proj.weight) if has_t else Kx
        Vt = gemm(th, None, a.v_proj.weight) if has_t else V
        ts_ = tsc if has_t else sc
        del hi, lo_, th
        tm_ = _T("attn")
        tm_.__enter__()
        qn = torch.empty(N, H, hd, device=dev, dtype=F32)
        kn = torch.empty(N, Hk, hd, device=dev, dtype=F32)
        qnt = torch.empty(N, H, hd, device=dev, dtype=F32) if has_t else qn
        knt = torch.empty(N, Hk, hd, device=dev, dtype=F32) if has_t else kn
        A["pre"][(N, H // 8)](
            Q, sc, Qt, ts_, d["qw"], cos, sin, pos, qn, qnt, 2 * hd, d["qe"], R, H=H, HD=hd, HB=8, HAS_T=has_t, num_warps=4
        )
        A["pre"][(N, 1)](
            Kx, sc, Kt, ts_, d["kw"], cos, sin, pos, kn, knt, hd, d["ke"], R, H=Hk, HD=hd, HB=Hk, HAS_T=has_t, num_warps=4
        )

        def tp(u, h):  # token-major [N, h, hd] -> [B Hk, (h / Hk) T16, hd]
            return (
                u.new_zeros(B_ * T16, h * hd)
                .index_copy_(0, pad, u.reshape(N, h * hd))
                .view(B_, T16, Hk, h // Hk, hd)
                .permute(0, 2, 3, 1, 4)
                .reshape(B_ * Hk, (h // Hk) * T16, hd)
            )

        qp = tp(qn, H)
        kT = tp(kn, Hk).transpose(1, 2).contiguous()
        vp = tp(V.view(N, Hk, hd) * sc[:, None, None], Hk)
        NB, RT = B_ * Hk, G * T16
        Sc = torch.bmm(qp * a.scaling, kT)  # exact fp32 scores [NB, G T16, T16]
        if has_t:
            q16, cq = _h16(qp)
            k16, ck = _h16(kT)
            qt16, cqt = _h16(tp(qnt, H))
            kt16, ckt = _h16(tp(knt, Hk).transpose(1, 2).contiguous())
            S1 = torch.bmm(qt16, k16, out_dtype=F32)
            S2 = torch.bmm(q16, kt16, out_dtype=F32)
            del q16, k16, qt16, kt16
            c1 = (cqt * ck * a.scaling).reshape(1)
            c2 = (cq * ckt * a.scaling).reshape(1)
            P16 = torch.empty(NB, RT, T16, device=dev, dtype=H16)
            A16 = torch.empty(NB, RT, T16, device=dev, dtype=H16)
            ars = torch.empty(NB, RT, device=dev, dtype=F32)
            asum = torch.empty(NB, RT, device=dev, dtype=F32)
            A["row"][(NB * RT,)](Sc, S1, S2, c1, c2, P16, A16, ars, asum, T16, HAS_T=True, BLOCK=_p2(T16), num_warps=4)
            del S1, S2
        else:
            A["row"][(NB * RT,)](Sc, Sc, Sc, sc, sc, Sc, Sc, sc, sc, T16, HAS_T=False, BLOCK=_p2(T16), num_warps=4)
        O = torch.bmm(Sc, vp)  # P v, exact; [NB, G T16, hd]

        def fl(u):  # -> token-major [N, H, hd]
            return u.view(B_, Hk, G, T16, hd).permute(0, 3, 1, 2, 4).reshape(B_ * T16, H * hd).index_select(0, pad).view(N, H, hd)

        Ot = None
        if has_t:
            v16, cv = _h16(vp)
            vt16, cvt = _h16(tp(Vt.view(N, Hk, hd) * tsc[:, None, None], Hk))
            Ot = (
                torch.bmm(A16, v16, out_dtype=F32)
                .mul_(ars.unsqueeze(-1) * cv)
                .sub_(asum.unsqueeze(-1) * O)
                .add_(torch.bmm(P16, vt16, out_dtype=F32).mul_(cvt))
            )
            del A16, P16
            Ot = fl(Ot)
        del Sc
        O = fl(O)
        D = H * hd
        h2 = torch.empty(N, D, device=dev, dtype=H16)
        l2 = torch.empty(N, D, device=dev, dtype=H16) if lo else h2
        s2 = torch.empty(N, device=dev, dtype=F32)
        t2 = torch.empty(N, D, device=dev, dtype=H16) if has_t else h2
        ts2 = torch.empty(N, device=dev, dtype=F32) if has_t else s2
        A["gate"][(N,)](
            O,
            Ot if has_t else O,
            Q,
            sc,
            Qt,
            ts_,
            h2,
            l2,
            s2,
            t2,
            ts2,
            2 * hd,
            hd,
            H=H,
            HD=hd,
            HB=_p2(H),
            HAS_T=has_t,
            HAS_LO=bool(lo),
            num_warps=8,
        )
        tm_.__exit__()
        p = {"y": gemm(h2, l2 if lo else None, a.o_proj.weight), "ys": s2}
        if has_t:
            p["yt"] = gemm(t2, None, a.o_proj.weight)
            p["yts"] = ts2
        S["pend"] = p

    # ---- one pack -------------------------------------------------------------------------------------------------------------------
    def materialise(self, S):
        """(x, xt) with the pending sublayer output applied (debug / checks only)."""
        x = S["x"].clone()
        xt = None if S.get("xt") is None else S["xt"].clone()
        p = S.get("pend") or {}
        if "y" in p:
            x += p["y"] * p["ys"][:, None]
        if "c" in p:
            x += p["c"][:, None] * S["Bs"][None, :]
        if "yt" in p:
            xt = p["yt"] * p["yts"][:, None] + (0 if xt is None else xt)
        if "c" in p:
            xt = p["c"][:, None] * S["Us"][None, :] + (0 if xt is None else xt)
        return x, xt

    @torch.no_grad()
    def pack(self, rs, Bv, Uv, sup, dbg=None, stop=None):
        """scores of one pack of rows: list of float64 arrays [n_supervised] in row order."""
        K = kernels()
        dev = self.dev
        lens = [len(r["input_ids"]) for r in rs]
        N = sum(lens)
        T = max(lens)
        nb = len(rs)
        ids = torch.tensor(np.concatenate([np.asarray(r["input_ids"], dtype=np.int64) for r in rs]), device=dev)
        pos = torch.tensor(np.concatenate([np.arange(l, dtype=np.int32) for l in lens]), device=dev)
        off = np.concatenate([[0], np.cumsum(lens)])
        Nc = (T + 63) // 64
        Tp = Nc * 64
        T16 = (T + 15) // 16 * 16
        pad16 = torch.tensor(np.concatenate([b * T16 + np.arange(l, dtype=np.int64) for b, l in enumerate(lens)]), device=dev)
        slot = torch.tensor(np.concatenate([b * Tp + np.arange(l, dtype=np.int64) for b, l in enumerate(lens)]), device=dev)
        self.rot(T)
        S = {
            "x": self.emb.index_select(0, ids).float().contiguous(),
            "xt": None,
            "pos": pos,
            "slot": slot,
            "BTp": (nb, Tp, Nc),
            "BT16": (nb, T16),
            "pad16": pad16,
            "Bs": (self.scale * Bv).float().contiguous(),
            "Us": (self.scale * Uv).float().contiguous(),
        }
        for li in range(self.nL):
            d = self.L[li]
            lo = li < CFG["h16_from"]
            P = self.knorm(S, d["n1"], d["e1"], lo)
            (self.gdn if d["lin"] else self.attn)(S, li, P, lo)
            del P
            P = self.knorm(S, d["n2"], d["e2"], lo)
            self.mlp(S, li, P, lo)
            del P
            if dbg is not None:
                dbg(li, *self.materialise(S))
            if stop is not None and li == stop:
                return S
        hi, lo_, sc, th, tsc = self.knorm(S, self.wf, self.epsf, True)
        if dbg is not None:
            dbg("final", (hi.float() + lo_.float()) * sc[:, None], th.float() * tsc[:, None])
        idx, lab, wt, cnt = [], [], [], []
        for q, r in enumerate(rs):
            p_, l_ = sup(r)
            idx.append(off[q] + np.asarray(p_, dtype=np.int64))
            lab.append(np.asarray(l_, dtype=np.int64))
            cnt.append(len(p_))
            wt.append(np.full(len(p_), r.get("_tokw", 1.0 / max(1, len(p_))), dtype=np.float32))
        idx = torch.tensor(np.concatenate(idx), device=dev)
        lab = torch.tensor(np.concatenate(lab), device=dev)
        wt = torch.tensor(np.concatenate(wt), device=dev)
        n = idx.numel()
        out = torch.empty(n, device=dev, dtype=F32)
        V = self.Wh.shape[0]
        for c0 in range(0, n, CFG["ch"]):
            ii = idx[c0 : c0 + CFG["ch"]]
            m = ii.numel()
            Z = gemm(hi.index_select(0, ii), lo_.index_select(0, ii), self.Wh)
            Zt = gemm(th.index_select(0, ii), None, self.Wh)
            with _T("score"):
                K["score"][(m,)](
                    Z,
                    sc.index_select(0, ii),
                    Zt,
                    tsc.index_select(0, ii),
                    lab[c0 : c0 + m].contiguous(),
                    wt[c0 : c0 + m].contiguous(),
                    out[c0 : c0 + m],
                    V,
                    BLOCK=4096,
                    num_warps=8,
                )
            del Z, Zt
        STAT["packs"] += 1
        STAT["tok"] += N
        o = out.double().cpu().numpy()
        assert np.isfinite(o).all(), "qjvp: non-finite token score (fp16 overflow in a piece?)"
        return np.split(o, np.cumsum(cnt)[:-1])

    def scores(self, rows, Bk, U, packs, sup):
        """[(ex_id, pos, lab, c [n_pos, 1] float64)] in the order of rows; c = d NLL / dB . U of each supervised position."""
        Bv = torch.tensor(np.asarray(Bk), device=self.dev, dtype=F32)
        Uv = torch.tensor(np.asarray(U), device=self.dev, dtype=F32)
        res = [None] * len(rows)
        for p_ in packs:
            rs = [rows[i] for i in p_]
            for i, r, c in zip(p_, rs, self.pack(rs, Bv, Uv, sup)):
                pos, lab = sup(r)
                res[i] = (r["ex_id"], pos, lab, c[:, None])
        return res


def selftest(qj, log=print):
    """each fused kernel against a float64 torch reference (tangents from torch.func.jvp), on NaN-poisoned outputs; real conv / norm weights.
    Reported: relative L2 error of the primal pieces (hi + lo, 22 bits; one piece 11 bits) and of the tangent piece (11 bits)."""
    from torch.func import jvp

    K = kernels()
    dev = qj.dev
    g = torch.Generator(device=dev).manual_seed(0)
    D = qj.D
    N = 37
    f64 = torch.float64
    rn = lambda *s, sc=1.0: torch.randn(*s, device=dev, generator=g, dtype=F32) * sc
    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm())
    nanp = lambda t: t.fill_(float("nan")) if t.is_floating_point() else t
    ok = True

    def rep(name, **e):
        nonlocal ok
        bad = [k for k, (v, lim) in e.items() if not (v <= lim)]
        ok = ok and not bad
        log(
            f"[qjvp-selftest] {name:10s} "
            + "  ".join(f"{k} {v:.2e}" for k, (v, lim) in e.items())
            + ("   FAIL " + ",".join(bad) if bad else "   ok")
        )

    # k_norm (residual add + adapter term + RMSNorm + split)
    x0, y, xt0, yt = rn(N, D, sc=3.0), rn(N, D), rn(N, D, sc=0.3), rn(N, D, sc=0.1)
    ys = torch.rand(N, device=dev, generator=g) + 0.5
    yts = torch.rand(N, device=dev, generator=g) + 0.5
    c = rn(N)
    Bs = rn(D, sc=0.2)
    Us = rn(D, sc=0.2)
    w, eps = qj.L[0]["n1"], qj.L[0]["e1"]
    S = {"x": x0.clone(), "xt": xt0.clone(), "pend": {"y": y, "ys": ys, "yt": yt, "yts": yts, "c": c}, "Bs": Bs, "Us": Us}
    hi, lo, sc, th, tsc = qj.knorm(S, w, eps, True)
    xr = x0.double() + y.double() * ys.double()[:, None] + c.double()[:, None] * Bs.double()
    xtr = xt0.double() + yt.double() * yts.double()[:, None] + c.double()[:, None] * Us.double()
    fn = lambda v: v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps) * w.double()
    nr, ntr = jvp(fn, (xr,), (xtr,))
    rep(
        "norm",
        x=(rel(S["x"], xr), 3e-7),
        xt=(rel(S["xt"], xtr), 3e-7),
        n=(rel((hi.double() + lo.double()) * sc.double()[:, None], nr), 2e-6),
        n1=(rel(hi.double() * sc.double()[:, None], nr), 5e-4),
        nt=(rel(th.double() * tsc.double()[:, None], ntr), 5e-4),
    )
    # k_swiglu (+ the adapter coefficient)
    M = qj.At.shape[0]
    G, U, Gt, Ut = rn(N, M, sc=2.0), rn(N, M, sc=2.0), rn(N, M), rn(N, M)
    s1 = torch.rand(N, device=dev, generator=g) + 0.5
    s2 = torch.rand(N, device=dev, generator=g) + 0.5
    hhi, hlo, hth = (nanp(torch.empty(N, M, device=dev, dtype=H16)) for _ in range(3))
    hs, hts, cc = (nanp(torch.empty(N, device=dev, dtype=F32)) for _ in range(3))
    K["swiglu"][(N,)](
        G, U, s1, Gt, Ut, s2, qj.At, hhi, hlo, hs, hth, hts, cc, M, HAS_T=True, HAS_LO=True, HAS_A=True, BLOCK=4096, num_warps=8
    )
    fs = lambda a_, b_: F.silu(a_) * b_
    hr, htr = jvp(
        fs,
        (G.double() * s1.double()[:, None], U.double() * s1.double()[:, None]),
        (Gt.double() * s2.double()[:, None], Ut.double() * s2.double()[:, None]),
    )
    rep(
        "swiglu",
        h=(rel((hhi.double() + hlo.double()) * hs.double()[:, None], hr), 2e-6),
        ht=(rel(hth.double() * hts.double()[:, None], htr), 5e-4),
        c=(rel(cc, hr @ qj.At.double()), 1e-5),
    )
    # k_gdn_pre: two sequences of different length; output in the head-major padded chunk layout, against the module's conv (+ SiLU, l2norm of q / k)
    li = next(i for i, d in enumerate(qj.L) if d["lin"])
    d = qj.L[li]
    gm = d["g"]
    C = d["cw"].shape[1]
    kd = d["nk"] * 128
    ng = C // 128
    lens = [9, 5]
    n2 = sum(lens)
    X, Xt = rn(n2, C), rn(n2, C)
    xs = torch.rand(n2, device=dev, generator=g) + 0.5
    xts = torch.rand(n2, device=dev, generator=g) + 0.5
    pos = torch.tensor(np.concatenate([np.arange(l, dtype=np.int32) for l in lens]), device=dev)
    Tp_ = 64
    slot_ = torch.tensor(np.concatenate([b_ * Tp_ + np.arange(l_, dtype=np.int64) for b_, l_ in enumerate(lens)]), device=dev)
    BT_ = len(lens) * Tp_
    Oh, Oth = torch.zeros(ng, BT_, 128, device=dev), torch.zeros(ng, BT_, 128, device=dev)
    K["gdn_pre"][(n2, C // 1024)](
        X, xs, Xt, xts, pos, d["cw"], d["cb"], Oh, Oth, slot_, C, 2 * kd // 128, 1e-6, BT_, 0.25, HAS_T=True, GB=8, num_warps=4
    )
    cw64 = gm.conv1d.weight.detach().double()
    cb64 = d["cb"].double()

    def fpre(v):  # [T, C] one sequence
        y_ = F.silu(F.conv1d(v.t()[None], cw64, cb64, padding=3, groups=C)[0, :, : v.shape[0]].t())
        qk = y_[:, : 2 * kd].reshape(v.shape[0], -1, 128)
        qk = qk * torch.rsqrt((qk * qk).sum(-1, keepdim=True) + 1e-6)
        return torch.cat([qk.reshape(v.shape[0], -1), y_[:, 2 * kd :]], 1)

    refs = [
        jvp(fpre, ((X.double() * xs.double()[:, None])[o_ : o_ + l_],), ((Xt.double() * xts.double()[:, None])[o_ : o_ + l_],))
        for o_, l_ in zip([0, lens[0]], lens)
    ]
    qsc_ = torch.ones(ng, 1, 1, device=dev, dtype=f64)
    qsc_[: kd // 128] = 0.25
    hm = lambda r_: r_.view(n2, ng, 128).transpose(0, 1) * qsc_
    with torch.no_grad():
        mref = F.silu(
            gm.conv1d((X * xs[:, None])[: lens[0]].t()[None].to(gm.conv1d.weight.dtype))[0, :, : lens[0]].t()
        ).float()  # the module's own op (v columns)
    rep(
        "gdn_pre",
        o=(rel(Oh[:, slot_], hm(torch.cat([r_[0] for r_ in refs]))), 3e-6),
        ot=(rel(Oth[:, slot_], hm(torch.cat([r_[1] for r_ in refs]))), 3e-6),
        pad_slots=(abs(float(Oh.abs().sum() - Oh[:, slot_].abs().sum())), 0.0),
        mod_v=(
            rel(Oh[2 * kd // 128 :, slot_[: lens[0]]], mref[:, 2 * kd :].reshape(lens[0], -1, 128).transpose(0, 1)),
            2e-2 if gm.conv1d.weight.dtype != F32 else 3e-6,
        ),
    )
    # k_gdn_post (o, ot read from the head-major layout at shuffled slots) against the module's gated norm
    nv = d["nv"]
    o_, ot_, Z, Zt = rn(N, nv * 128, sc=0.5), rn(N, nv * 128, sc=0.1), rn(N, nv * 128, sc=2.0), rn(N, nv * 128)
    BT2 = N + 5
    sl2 = torch.randperm(BT2, device=dev, generator=g)[:N].contiguous()
    oh_ = torch.zeros(nv, BT2, 128, device=dev)
    oth_ = torch.zeros(nv, BT2, 128, device=dev)
    oh_[:, sl2] = o_.view(N, nv, 128).transpose(0, 1)
    oth_[:, sl2] = ot_.view(N, nv, 128).transpose(0, 1)
    h2, l2, t2 = (nanp(torch.empty(N, nv * 128, device=dev, dtype=H16)) for _ in range(3))
    a2, b2 = nanp(torch.empty(N, device=dev)), nanp(torch.empty(N, device=dev))
    K["gdn_post"][(N,)](
        oh_,
        oth_,
        Z,
        s1,
        Zt,
        s2,
        d["gw"],
        h2,
        l2,
        a2,
        t2,
        b2,
        sl2,
        nv,
        d["ge"],
        BT2,
        HAS_T=True,
        HAS_LO=True,
        HB=_p2(nv),
        num_warps=8,
    )

    def fpost(a_, z_):
        a3 = a_.reshape(N, nv, 128)
        return (d["gw"].double() * (a3 * torch.rsqrt(a3.pow(2).mean(-1, keepdim=True) + d["ge"]))).reshape(N, -1) * F.silu(z_)

    yr, ytr = jvp(fpost, (o_.double(), Z.double() * s1.double()[:, None]), (ot_.double(), Zt.double() * s2.double()[:, None]))
    with torch.no_grad():
        mref = gm.norm(o_.reshape(-1, 128), (Z * s1[:, None]).reshape(-1, 128)).float().reshape(N, -1)
    rep(
        "gdn_post",
        y=(rel((h2.double() + l2.double()) * a2.double()[:, None], yr), 2e-6),
        yt=(rel(t2.double() * b2.double()[:, None], ytr), 5e-4),
        mod=(rel(yr, mref), 2e-2 if gm.norm.weight.dtype != F32 else 3e-6),
    )
    # k_score
    V = 4999
    n3 = 11
    Zs, Zts = rn(n3, V, sc=4.0), rn(n3, V)
    lab = torch.randint(0, V, (n3,), device=dev, generator=g)
    wt = torch.rand(n3, device=dev, generator=g)
    out = nanp(torch.empty(n3, device=dev))
    K["score"][(n3,)](Zs, s1[:n3].contiguous(), Zts, s2[:n3].contiguous(), lab, wt, out, V, BLOCK=4096, num_warps=8)
    rho = torch.softmax(Zs.double() * s1[:n3].double()[:, None], -1)
    rho[torch.arange(n3), lab] -= 1
    rep("score", s=(rel(out, (rho * (Zts.double() * s2[:n3].double()[:, None])).sum(-1) * wt.double()), 2e-5))
    # gated delta rule.  Chain of references: (1) gdr_jvp (walk form, hand-written tangent) against forward AD through the functional torch
    # reference in float64; (2) gdr3 (residual form, the specification of the kernels) against gdr_jvp in float64; (3) gdr4 (head-major
    # layout, torch primal + tensor-core tangent kernels, float32): primal error vs float64 as a ratio to the walk form's, tangent at one-product level
    import torch.autograd.forward_ad as fwAD
    from . import gdn_fast as GF

    Bq, Tq, Hq = 2, 150, 3
    r64 = lambda *s: torch.randn(*s, device=dev, generator=g, dtype=F32).double()
    q, k, v, dq, dk, dv = (r64(Bq, Tq, Hq, 128) for _ in range(6))
    gg = -torch.rand(Bq, Tq, Hq, device=dev, generator=g).double()
    be = torch.rand(Bq, Tq, Hq, device=dev, generator=g).double()
    dg, db = r64(Bq, Tq, Hq) * 0.1, r64(Bq, Tq, Hq) * 0.1
    o1, ot1 = GJ.gdr_jvp(q, k, v, gg, be, dq, dk, dv, dg, db, l2norm=True)
    with fwAD.dual_level():
        mk = fwAD.make_dual
        o2, ot2 = fwAD.unpack_dual(
            GF.chunk_gated_delta_rule(mk(q, dq), mk(k, dk), mk(v, dv), mk(gg, dg), mk(be, db), use_qk_l2norm_in_kernel=True)[0]
        )
    rep("gdr_jvp", o=(rel(o1, o2), 1e-10), ot=(rel(ot1, ot2), 1e-10))
    l2 = lambda x_: x_ * torch.rsqrt((x_ * x_).sum(-1, keepdim=True) + 1e-6)
    Bq, Tq, Hk, rp = 2, 333, 2, 3
    q, k, dq, dk = l2(r64(Bq, Tq, Hk, 128)), l2(r64(Bq, Tq, Hk, 128)), r64(Bq, Tq, Hk, 128) * 0.1, r64(Bq, Tq, Hk, 128) * 0.1
    v, dv = r64(Bq, Tq, Hk * rp, 128), r64(Bq, Tq, Hk * rp, 128)
    gg = -torch.rand(Bq, Tq, Hk * rp, device=dev, generator=g).double() * 0.3
    be = torch.rand(Bq, Tq, Hk * rp, device=dev, generator=g).double()
    dg, db = r64(Bq, Tq, Hk * rp) * 0.1, r64(Bq, Tq, Hk * rp) * 0.1
    ri = lambda x_: x_.repeat_interleave(rp, 2)
    f = lambda x_: x_.float()
    oa, ota = GJ.gdr_jvp(ri(q), ri(k), v, gg, be, ri(dq), ri(dk), dv, dg, db, l2norm=False)
    oc, otc = GJ.gdr3(q, k, v, gg, be, dq, dk, dv, dg, db)
    o1_, ot1_ = GJ.gdr_jvp(f(ri(q)), f(ri(k)), f(v), f(gg), f(be), f(ri(dq)), f(ri(dk)), f(dv), f(dg), f(db), l2norm=False)
    e1, t1 = rel(o1_, oa), rel(ot1_, ota)
    rep("gdr3", o64=(rel(oc, oa), 1e-10), ot64=(rel(otc, ota), 1e-10))
    Tp4 = ((Tq + 63) // 64) * 64
    N4 = Tp4 // 64
    hk4 = lambda x_: (
        F.pad(f(x_), (0, 0, 0, 0, 0, Tp4 - Tq)).permute(2, 0, 1, 3).reshape(Hk, Bq, N4, 64, 128).contiguous()
    )  # [B, T, Hk, D] -> [Hk, B, N, C, D]
    hv4 = lambda x_: F.pad(f(x_), (0, 0, 0, 0, 0, Tp4 - Tq)).permute(2, 0, 1, 3).reshape(Hk, rp, Bq, N4, 64, 128).contiguous()
    hs4 = lambda x_: F.pad(f(x_), (0, 0, 0, Tp4 - Tq)).permute(2, 0, 1).reshape(Hk, rp, Bq, N4, 64).contiguous()
    bk4 = lambda x_: x_.reshape(Hk * rp, Bq, Tp4, 128).permute(1, 2, 0, 3)[:, :Tq]  # -> [B, T, Hv, D]
    a4 = (hk4(q) * 128**-0.5, hk4(k), hv4(v), hs4(gg), hs4(be), hk4(dq) * 128**-0.5, hk4(dk), hv4(dv), hs4(dg), hs4(db))
    o7_, ot7_ = GJ.gdr4(*a4)
    o8_, ot8_ = GJ.gdr4(*a4)
    op7_, _ = GJ.gdr4(*a4[:5])
    rep(
        "gdr4",
        o32_ratio=(rel(bk4(o7_), oa) / e1, 3.0),
        ot=(rel(bk4(ot7_), ota), 2e-3),
        repeat_o=(rel(o8_, o7_), 0.0),
        repeat_ot=(rel(ot8_, ot7_), 0.0),
        o_primal_only=(rel(op7_, o7_), 0.0),
    )
    log(
        f"[qjvp-selftest] delta rule, float32 error vs float64: walk form o {e1:.2e} ot {t1:.2e}; gdr4 o {rel(bk4(o7_), oa):.2e} ot {rel(bk4(ot7_), ota):.2e}"
    )
    # attention kernels (attn_jvp.py): norm + rotary, the row pass between the products, output gate + split, each against float64 torch
    ia = next(i for i, d_ in enumerate(qj.L) if not d_["lin"])
    da = qj.L[ia]
    am = da["a"]
    Ha, hda = am.num_heads, am.head_dim
    lens4 = [70, 33]
    n4 = sum(lens4)
    cos_, sin_ = qj.rot(128)
    Ra = cos_.shape[1]
    A = AJ.kernels()
    pos4 = torch.tensor(np.concatenate([np.arange(l_, dtype=np.int32) for l_ in lens4]), device=dev)
    Qr, Qrt = rn(n4, Ha * 2 * hda, sc=2.0), rn(n4, Ha * 2 * hda, sc=0.1)
    a1_ = torch.rand(n4, device=dev, generator=g) + 0.5
    a2_ = torch.rand(n4, device=dev, generator=g) + 0.5
    qn, qnt = nanp(torch.empty(n4, Ha, hda, device=dev)), nanp(torch.empty(n4, Ha, hda, device=dev))
    A["pre"][(n4, Ha // 8)](
        Qr, a1_, Qrt, a2_, da["qw"], cos_, sin_, pos4, qn, qnt, 2 * hda, da["qe"], Ra, H=Ha, HD=hda, HB=8, HAS_T=True, num_warps=4
    )
    c64, s64 = cos_[pos4.long()][:, None, :].double(), sin_[pos4.long()][:, None, :].double()
    fq = lambda x_: _rope(_rms(x_, None, da["qw"].double(), da["qe"])[0], c64, s64)
    qr, qrt = jvp(
        fq,
        (Qr.double().view(n4, Ha, 2 * hda)[..., :hda] * a1_.double()[:, None, None],),
        (Qrt.double().view(n4, Ha, 2 * hda)[..., :hda] * a2_.double()[:, None, None],),
    )
    rep("attn_pre", q=(rel(qn, qr), 3e-6), qt=(rel(qnt, qrt), 3e-6))
    NBr, Gr, Tr = 2, 3, 48
    RTr = Gr * Tr
    Sr, S1r, S2r = rn(NBr, RTr, Tr, sc=3.0), rn(NBr, RTr, Tr), rn(NBr, RTr, Tr)
    c1r, c2r = torch.tensor([0.37], device=dev), torch.tensor([-1.9], device=dev)
    cm = torch.ones(Tr, Tr, dtype=torch.bool, device=dev).triu_(1).repeat(Gr, 1)
    Pr = torch.softmax(Sr.double().masked_fill(cm, float("-inf")), -1)
    Ar = Pr * (S1r.double() * 0.37 + S2r.double() * -1.9)
    Sw = Sr.clone()
    P16r, A16r = nanp(torch.empty(NBr, RTr, Tr, device=dev, dtype=H16)), nanp(torch.empty(NBr, RTr, Tr, device=dev, dtype=H16))
    arsr, asr = nanp(torch.empty(NBr, RTr, device=dev)), nanp(torch.empty(NBr, RTr, device=dev))
    A["row"][(NBr * RTr,)](Sw, S1r, S2r, c1r, c2r, P16r, A16r, arsr, asr, Tr, HAS_T=True, BLOCK=_p2(Tr), num_warps=4)
    Sw2 = Sr.clone()
    A["row"][(NBr * RTr,)](Sw2, Sw2, Sw2, c1r, c1r, Sw2, Sw2, c1r, c1r, Tr, HAS_T=False, BLOCK=_p2(Tr), num_warps=4)
    rep(
        "attn_row",
        P=(rel(Sw, Pr), 1e-6),
        P16=(rel(P16r, Pr), 5e-4),
        A=(rel(A16r.double() * arsr.double()[..., None], Ar), 5e-4),
        Asum=(rel(asr, Ar.sum(-1)), 1e-5),
        P_primal_only=(rel(Sw2, Sw), 0.0),
    )
    og_, ogt_ = rn(n4, Ha, hda, sc=3.0), rn(n4, Ha, hda, sc=0.2)
    Dg = Ha * hda
    hg, lg, tg = (nanp(torch.empty(n4, Dg, device=dev, dtype=H16)) for _ in range(3))
    ag, bg = nanp(torch.empty(n4, device=dev)), nanp(torch.empty(n4, device=dev))
    A["gate"][(n4,)](
        og_,
        ogt_,
        Qr,
        a1_,
        Qrt,
        a2_,
        hg,
        lg,
        ag,
        tg,
        bg,
        2 * hda,
        hda,
        H=Ha,
        HD=hda,
        HB=_p2(Ha),
        HAS_T=True,
        HAS_LO=True,
        num_warps=8,
    )
    sg_ = torch.sigmoid(Qr.double().view(n4, Ha, 2 * hda)[..., hda:] * a1_.double()[:, None, None])
    gt_ = Qrt.double().view(n4, Ha, 2 * hda)[..., hda:] * a2_.double()[:, None, None]
    yg = (og_.double() * sg_).reshape(n4, Dg)
    ygt = (ogt_.double() * sg_ + og_.double() * sg_ * (1 - sg_) * gt_).reshape(n4, Dg)
    rep(
        "gate_split",
        y=(rel((hg.double() + lg.double()) * ag.double()[:, None], yg), 2e-6),
        yt=(rel(tg.double() * bg.double()[:, None], ygt), 5e-4),
    )
    assert ok, "qjvp selftest failed"
