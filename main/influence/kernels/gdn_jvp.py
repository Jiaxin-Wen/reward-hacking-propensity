"""Gated delta rule (the linear-attention core of Qwen3.5 / 3.8) with a HAND-WRITTEN forward-mode tangent, for qjvp.py.

Recurrence per (row, head):  S_t = S_{t-1} e^{g_t} (I - b_t k_t k_t^T) + b_t v_t k_t^T,  o_t = q_t S_t  (S_0 = 0, S [Dk, Dv]; q, k l2-normalised,
q scaled by Dk^-1/2; scalar gate g <= 0 per (token, value head)) -- the math of fla's chunk_gated_delta_rule and gdn_fast.  Chunks of C = 64;
G = within-chunk cumsum of g, D_ij = e^{G_i - G_j} (i >= j; every factor <= 1: no fp32 range issue), KK = stril((k k^T) o D), M = (I + diag(b) KK)^-1.

Three implementations of the same function:
  gdr_jvp   walk form on [B, T, H, D] (value heads repeated): w = M (b k e^G), m = M (b v), u = m - w S, o = (q e^G) S + Aqk u, S <- dec S + kg^T u, and
            the tangent from d(M x) = M (dx - dL M x).  Any dtype; the float64 REFERENCE, itself
            checked against forward AD through gdn_fast (6e-17).
  gdr3      residual form, grouped value heads (q, k per key head, not repeated): u = M (b (v - e^G (k S))); no w / m / dw / dm.  Any dtype; the
            SPECIFICATION of the kernels (equal to gdr_jvp in float64 to 2e-16).
  gdr4      the path the pass uses (float32): gdr3's math on a head-major contiguous chunk layout; primal in torch with exact fp32 products, the
            tangent's S-dependent sources and its walk in two Triton kernels with one fp16 product per dot (tangent-grade, like the tangent GEMMs).
Alternatives that were measured and not kept: a transition-form walk (T = dec I - kg^T w; same speed: the core is bound by small fp32
products and elementwise traffic, not launches), fp16 torch products with per-matrix scaling (slower), a Triton primal walk with IEEE fp32 dots
(20 ms vs 2.8 ms for the torch loop), fla's forward with IEEE dots (no faster than torch).  A missing input tangent is zero."""

import torch
import torch.nn.functional as F

STAT = {"calls": 0, "tan": 0, "prep": 0.0, "walk": 0.0}
PROF = {"on": False}


def _tick():
    import time

    torch.cuda.synchronize()
    return time.perf_counter()


def _l2n(x, dx, eps=1e-6):
    """fla's in-kernel l2norm x rsqrt(sum x^2 + eps) and its tangent rstd (dx - xn (xn . dx))."""
    rstd = torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)
    xn = x * rstd
    return xn, (None if dx is None else rstd * (dx - xn * (xn * dx).sum(-1, keepdim=True)))


def _ch(x, C):  # [B, H, T(+pad), D] -> [B, H, N, C, D]
    return x.reshape(x.shape[0], x.shape[1], -1, C, x.shape[-1])


def gdr_jvp(q, k, v, g, beta, dq=None, dk=None, dv=None, dg=None, dbeta=None, scale=None, chunk_size=64, l2norm=True):
    """(o, do): o [B, T, H, Dv] and its tangent (None when every input tangent is None).  q, k [B, T, H, Dk], v [B, T, H, Dv], g, beta [B, T, H]."""
    STAT["calls"] += 1
    tan = any(t is not None for t in (dq, dk, dv, dg, dbeta))
    C = chunk_size
    z_ = lambda t, ref: torch.zeros_like(ref) if t is None else t.to(ref.dtype)
    q, k, v, g, beta = (x.transpose(1, 2) for x in (q, k, v, g, beta))  # [B, H, T, D] / [B, H, T]
    if tan:
        STAT["tan"] += 1
        dq, dk, dv, dg, dbeta = (
            z_(None if t is None else t.transpose(1, 2), r) for t, r in ((dq, q), (dk, k), (dv, v), (dg, g), (dbeta, beta))
        )
    if l2norm:
        q, dq = _l2n(q, dq if tan else None)
        k, dk = _l2n(k, dk if tan else None)
    Bs, H, T, Dk = k.shape
    Dv = v.shape[-1]
    sc = Dk**-0.5 if scale is None else scale
    q = q * sc
    if tan:
        dq = dq * sc
    pad = (C - T % C) % C
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
        if tan:
            dq, dk, dv = (F.pad(x, (0, 0, 0, pad)) for x in (dq, dk, dv))
            dbeta, dg = F.pad(dbeta, (0, pad)), F.pad(dg, (0, pad))
    N = (T + pad) // C
    t0 = _tick() if PROF["on"] else 0.0
    q, k, v = (_ch(x, C) for x in (q, k, v))
    b = beta.reshape(Bs, H, N, C, 1)
    G = g.reshape(Bs, H, N, C).cumsum(-1)
    kT = k.transpose(-1, -2)
    eG = G.exp().unsqueeze(-1)
    GC = G[..., -1:]
    eGc = (GC - G).exp().unsqueeze(-1)
    dec = GC.exp().unsqueeze(-1)  # dec [B, H, N, 1, 1]
    Dm = torch.tril((G.unsqueeze(-1) - G.unsqueeze(-2)).exp())  # D_ij = e^{G_i - G_j}, i >= j (0 above the diagonal)
    kk = k @ kT
    KK = torch.tril(kk * Dm, -1)
    qk = q @ kT
    eye = torch.eye(C, dtype=q.dtype, device=q.device)
    M = torch.linalg.solve_triangular(b * KK + eye, eye, upper=False, unitriangular=True)
    w = M @ (b * k * eG)
    m = M @ (b * v)
    Aqk = qk * Dm
    qg = q * eG
    kg = k * eGc
    if tan:
        dq, dk, dv = (_ch(x, C) for x in (dq, dk, dv))
        db = dbeta.reshape(Bs, H, N, C, 1)
        dG = dg.reshape(Bs, H, N, C).cumsum(-1)
        dGC = dG[..., -1:]
        dGu = dG.unsqueeze(-1)
        dDm = Dm * (dGu - dG.unsqueeze(-2))
        dkT = dk.transpose(-1, -2)
        dKK = torch.tril((dk @ kT + k @ dkT) * Dm + kk * dDm, -1)
        dL = db * KK + b * dKK
        dw = M @ ((db * k + b * dk + b * k * dGu) * eG - dL @ w)
        dm = M @ (db * v + b * dv - dL @ m)
        dAqk = (dq @ kT + q @ dkT) * Dm + qk * dDm
        dqg = (dq + q * dGu) * eG
        dkg = (dk + k * (dGC - dG).unsqueeze(-1)) * eGc
        ddec = dec * dGC.unsqueeze(-1)
        del dDm, dKK, dL
    del Dm, kk, KK, qk, M
    S = torch.zeros(Bs, H, Dk, Dv, dtype=q.dtype, device=q.device)
    dS = torch.zeros_like(S) if tan else None
    outs, douts = [], []
    if PROF["on"]:
        t1 = _tick()
        STAT["prep"] += t1 - t0
    for n in range(N):
        wn, qgn, An, kgT, dn = w[:, :, n], qg[:, :, n], Aqk[:, :, n], kg[:, :, n].transpose(-1, -2), dec[:, :, n]
        u = m[:, :, n] - wn @ S
        outs.append(qgn @ S + An @ u)
        if tan:
            du = dm[:, :, n] - dw[:, :, n] @ S - wn @ dS
            douts.append(dqg[:, :, n] @ S + qgn @ dS + dAqk[:, :, n] @ u + An @ du)
            dS = ddec[:, :, n] * S + dn * dS + dkg[:, :, n].transpose(-1, -2) @ u + kgT @ du
        S = dn * S + kgT @ u
    back = lambda L_: torch.stack(L_, 2).reshape(Bs, H, N * C, Dv)[:, :, :T].transpose(1, 2).contiguous()
    res = back(outs), (back(douts) if tan else None)
    if PROF["on"]:
        STAT["walk"] += _tick() - t1
    return res


def gdr3(q, k, v, g, beta, dq=None, dk=None, dv=None, dg=None, dbeta=None, scale=None, chunk_size=64):
    """Same function as gdr_jvp (inputs already l2-normalised) in RESIDUAL form: the delta rule's u = M (b (v - e^G (k S))) directly,
    so w = M (b k e^G), m = M (b v) and their tangents are never formed (no [C, K]-sized prep products or operands at all):
        walk    kS = k S;  u = M (b v - b e^G kS);  S <- dec S + k^T (e^{G_C - G} u)                      (3 products per chunk step)
        out     o = e^G (q S) + Aqk u                                                                       (data-parallel, after the walk)
      tangent (d(M r) = M (dr - dL u)):
        par     src = db (v - e^G kS) + b (dv - e^G (dG kS + dk S)) - dL u;   Fsrc = ddec S + dk^T (e^{G_C - G} u)      (data-parallel)
        walk    du = M (src - b e^G (k dS));  dS <- Fsrc + dec dS + k^T (e^{G_C - G} ((dG_C - dG) u + du))             (3 products per step)
        out     do = e^G (dG (q S) + dq S + q dS) + dAqk u + Aqk du                                                    (data-parallel)
    Grouped value heads: q, k [B, T, Hk, Dk] are NOT repeated; v [B, T, Hv, Dv], g, beta [B, T, Hv], Hv = rep * Hk (value head hk * rep + r uses
    key head hk, as repeat_interleave does); Gram matrices once per key head.  Any dtype: this is the executable SPECIFICATION of gdr4's kernels
    (checked against gdr_jvp in float64).  Returns (o, do) [B, T, Hv, Dv]."""
    STAT["calls"] += 1
    tan = any(t is not None for t in (dq, dk, dv, dg, dbeta))
    C = chunk_size
    t0 = _tick() if PROF["on"] else 0.0
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2], v.shape[3]
    rep = Hv // Hk
    sc = Dk**-0.5 if scale is None else scale
    pad = (C - T % C) % C
    N = (T + pad) // C
    dev, dt = q.device, q.dtype
    z = lambda t, ref: torch.zeros_like(ref) if t is None else t

    def kch(x):  # [B, T, Hk, D] -> [B, Hk, 1, N, C, D]
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
        return x.transpose(1, 2).reshape(B, Hk, 1, N, C, x.shape[-1])

    def vch(x):  # [B, T, Hv, D] -> [B, Hk, rep, N, C, D]
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
        return x.transpose(1, 2).reshape(B, Hk, rep, N, C, x.shape[-1])

    def sch(x):  # [B, T, Hv] -> [B, Hk, rep, N, C]
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        return x.transpose(1, 2).reshape(B, Hk, rep, N, C)

    qc, kc, vc, b = kch(q) * sc, kch(k), vch(v), sch(beta).unsqueeze(-1)
    G = sch(g).cumsum(-1)
    eG = G.exp().unsqueeze(-1)
    GC = G[..., -1:]
    eGc = (GC - G).exp().unsqueeze(-1)
    dec = GC.exp().unsqueeze(-1)  # dec [B, Hk, rep, N, 1, 1]
    Dm = torch.tril((G.unsqueeze(-1) - G.unsqueeze(-2)).exp())
    kT = kc.transpose(-1, -2)
    kk = kc @ kT
    qk = qc @ kT
    KK = torch.tril(kk * Dm, -1)
    eye = torch.eye(C, dtype=dt, device=dev)
    M = torch.linalg.solve_triangular(b * KK + eye, eye, upper=False, unitriangular=True)
    Aqk = qk * Dm
    beG = b * eG
    bv = b * vc
    if PROF["on"]:
        t1 = _tick()
        STAT["prep"] += t1 - t0
    S = torch.zeros(B, Hk, rep, Dk, Dv, dtype=dt, device=dev)
    Sall = torch.empty(B, Hk, rep, N, Dk, Dv, dtype=dt, device=dev)
    uall = torch.empty(B, Hk, rep, N, C, Dv, dtype=dt, device=dev)
    kSall = torch.empty_like(uall) if tan else None
    for n in range(N):
        Sall[:, :, :, n] = S
        kS = kc[:, :, :, n] @ S
        if tan:
            kSall[:, :, :, n] = kS
        u = M[:, :, :, n] @ torch.addcmul(bv[:, :, :, n], beG[:, :, :, n], kS, value=-1.0)
        uall[:, :, :, n] = u
        if n + 1 < N:
            S = dec[:, :, :, n] * S + kT[:, :, :, n] @ (eGc[:, :, :, n] * u)
    if PROF["on"]:
        t2 = _tick()
        STAT["walk"] += t2 - t1
    qS = qc @ Sall
    o = eG * qS + Aqk @ uall
    back = lambda x: x.permute(0, 3, 4, 1, 2, 5).reshape(B, N * C, Hv, Dv)[:, :T]
    if not tan:
        if PROF["on"]:
            STAT["prep"] += _tick() - t2
        return back(o).contiguous(), None
    STAT["tan"] += 1
    dqc, dkc, dvc, db = kch(z(dq, q)) * sc, kch(z(dk, k)), vch(z(dv, v)), sch(z(dbeta, beta)).unsqueeze(-1)
    dG = sch(z(dg, g)).cumsum(-1)
    dGu = dG.unsqueeze(-1)
    dGC = dG[..., -1:]
    dfac = dGu - dG.unsqueeze(-2)
    dkT = dkc.transpose(-1, -2)
    X = dkc @ kT
    dL = db * KK + b * torch.tril((X + X.transpose(-1, -2) + kk * dfac) * Dm, -1)
    del X
    dAqk = (dqc @ kT + qc @ dkT + qk * dfac) * Dm
    t = (dGu * kSall).add_(dkc @ Sall).mul_(eG).neg_().add_(dvc).mul_(b)  # b (dv - e^G (dG kS + dk S))
    src = t.add_((eG * kSall).neg_().add_(vc).mul_(db)).sub_(dL @ uall)
    del t, dL  # + db (v - e^G kS) - dL u
    Fsrc = (Sall * (dec * dGC.unsqueeze(-1))).add_(dkT @ (eGc * uall))
    dGCG = dGC.unsqueeze(-1) - dGu
    if PROF["on"]:
        t3 = _tick()
        STAT["prep"] += t3 - t2
    dS = torch.zeros_like(S)
    dSall = torch.empty_like(Sall)
    duall = torch.empty_like(uall)
    for n in range(N):
        dSall[:, :, :, n] = dS
        du = M[:, :, :, n] @ torch.addcmul(src[:, :, :, n], beG[:, :, :, n], kc[:, :, :, n] @ dS, value=-1.0)
        duall[:, :, :, n] = du
        if n + 1 < N:
            dS = (
                Fsrc[:, :, :, n]
                + dec[:, :, :, n] * dS
                + kT[:, :, :, n] @ (eGc[:, :, :, n] * torch.addcmul(du, dGCG[:, :, :, n], uall[:, :, :, n]))
            )
    if PROF["on"]:
        t4 = _tick()
        STAT["walk"] += t4 - t3
    do = (dGu * qS).add_(dqc @ Sall).add_(qc @ dSall).mul_(eG).add_(dAqk @ uall).add_(Aqk @ duall)
    res = back(o).contiguous(), back(do).contiguous()
    if PROF["on"]:
        STAT["prep"] += _tick() - t4
    return res


# ---- gdr4: the path the pass uses.  Residual form on a HEAD-MAJOR contiguous chunk layout; primal in torch (exact fp32 products), tangent side in two
# tensor-core Triton kernels.  Measured (6,000 tokens, 16 / 48 heads): primal 5.0 ms, primal + tangent 8.4 ms vs 5.8 / 16.0 ms for gdr_jvp. ----
_K4 = {}


def kernels4():
    if _K4:
        return _K4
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
    def k_tan_src(
        s_ptr,
        u_ptr,
        ks_ptr,
        v_ptr,
        dv_ptr,
        qs_ptr,
        dk_ptr,
        dq_ptr,
        dl_ptr,
        da_ptr,
        b_ptr,
        db_ptr,
        eg_ptr,
        dg_ptr,
        egc_ptr,
        dd_ptr,
        src_ptr,
        f_ptr,
        e_ptr,
        BN,
        REP,
        K: tl.constexpr,
        V: tl.constexpr,
        C: tl.constexpr,
        BV: tl.constexpr,
    ):
        # program (V block, value head x row x chunk): every S-dependent tangent source of the chunk (data-parallel), one fp16 product per dot:
        #   src = b (dv - e^G (dG kS + dk S)) + db (v - e^G kS) - dL u;   Fsrc = (dec dG_C) S + dk^T (e^{G_C - G} u);   E = e^G (dG qS + dq S) + dAqk u
        iv = tl.program_id(0)
        L = tl.program_id(1).to(tl.int64)
        Lk = ((L // BN) // REP) * BN + L % BN
        rc = tl.arange(0, C)
        c64 = tl.arange(0, 64)
        cv = iv * BV + tl.arange(0, BV)
        so = L * K * V
        co = L * C * V + rc[:, None] * V + cv[None, :]
        ko = Lk * C * K + rc[:, None] * K
        mo = L * C * C + rc[:, None] * C + rc[None, :]
        vo = L * C + rc
        S1 = tl.load(s_ptr + so + c64[:, None] * V + cv[None, :])
        S2 = tl.load(s_ptr + so + (64 + c64[:, None]) * V + cv[None, :])
        es = _e16(tl.maximum(tl.max(tl.max(tl.abs(S1), 1), 0), tl.max(tl.max(tl.abs(S2), 1), 0)))
        S1h = (S1 * _up(es)).to(tl.float16)
        S2h = (S2 * _up(es)).to(tl.float16)
        u = tl.load(u_ptr + co)
        eu = _e16(tl.max(tl.max(tl.abs(u), 1), 0))
        uh = (u * _up(eu)).to(tl.float16)
        b = tl.load(b_ptr + vo)
        db = tl.load(db_ptr + vo)
        eg = tl.load(eg_ptr + vo)
        dg = tl.load(dg_ptr + vo)
        egc = tl.load(egc_ptr + vo)
        dd = tl.load(dd_ptr + L)
        dk1 = tl.load(dk_ptr + ko + c64[None, :])
        dk2 = tl.load(dk_ptr + ko + 64 + c64[None, :])
        ek = _e16(tl.maximum(tl.max(tl.max(tl.abs(dk1), 1), 0), tl.max(tl.max(tl.abs(dk2), 1), 0)))
        dk1h = (dk1 * _up(ek)).to(tl.float16)
        dk2h = (dk2 * _up(ek)).to(tl.float16)
        dkS = (tl.dot(dk1h, S1h, out_dtype=tl.float32) + tl.dot(dk2h, S2h, out_dtype=tl.float32)) * _dn(ek) * _dn(es)
        kS = tl.load(ks_ptr + co)
        dl = tl.load(dl_ptr + mo)
        el = _e16(tl.max(tl.max(tl.abs(dl), 1), 0))
        dlu = tl.dot((dl * _up(el)).to(tl.float16), uh, out_dtype=tl.float32) * _dn(el) * _dn(eu)
        src = (
            b[:, None] * (tl.load(dv_ptr + co) - eg[:, None] * (dg[:, None] * kS + dkS))
            + db[:, None] * (tl.load(v_ptr + co) - eg[:, None] * kS)
            - dlu
        )
        tl.store(src_ptr + co, src)
        x = egc[:, None] * u
        ex = _e16(tl.max(tl.max(tl.abs(x), 1), 0))
        xh = (x * _up(ex)).to(tl.float16)
        tl.store(
            f_ptr + so + c64[:, None] * V + cv[None, :],
            dd * S1 + tl.dot(tl.trans(dk1h), xh, out_dtype=tl.float32) * _dn(ek) * _dn(ex),
        )
        tl.store(
            f_ptr + so + (64 + c64[:, None]) * V + cv[None, :],
            dd * S2 + tl.dot(tl.trans(dk2h), xh, out_dtype=tl.float32) * _dn(ek) * _dn(ex),
        )
        dq1 = tl.load(dq_ptr + ko + c64[None, :])
        dq2 = tl.load(dq_ptr + ko + 64 + c64[None, :])
        eq = _e16(tl.maximum(tl.max(tl.max(tl.abs(dq1), 1), 0), tl.max(tl.max(tl.abs(dq2), 1), 0)))
        dqS = (
            (
                tl.dot((dq1 * _up(eq)).to(tl.float16), S1h, out_dtype=tl.float32)
                + tl.dot((dq2 * _up(eq)).to(tl.float16), S2h, out_dtype=tl.float32)
            )
            * _dn(eq)
            * _dn(es)
        )
        da = tl.load(da_ptr + mo)
        ea = _e16(tl.max(tl.max(tl.abs(da), 1), 0))
        dau = tl.dot((da * _up(ea)).to(tl.float16), uh, out_dtype=tl.float32) * _dn(ea) * _dn(eu)
        tl.store(e_ptr + co, eg[:, None] * (dg[:, None] * tl.load(qs_ptr + co) + dqS) + dau)

    @triton.jit
    def k_walk_t2(
        k_ptr,
        q_ptr,
        m_ptr,
        a_ptr,
        src_ptr,
        f_ptr,
        e_ptr,
        u_ptr,
        beg_ptr,
        egc_ptr,
        eg_ptr,
        dgcg_ptr,
        dec_ptr,
        do_ptr,
        N,
        B,
        REP,
        K: tl.constexpr,
        V: tl.constexpr,
        C: tl.constexpr,
        BV: tl.constexpr,
    ):
        # program (V block, value head x row): the tangent walk with its output, dS [K, BV] in registers as two [64, BV] tiles; per chunk
        #   du = M (src - b e^G (k dS));  do = E + e^G (q dS) + Aqk du;  dS <- Fsrc + dec dS + k^T (e^{G_C - G} ((dG_C - dG) u + du))
        # (one fp16 product per dot, fp32 accumulation, exact power-of-two operand scales; nothing but do is stored)
        iv = tl.program_id(0)
        J = tl.program_id(1).to(tl.int64)
        Jk = ((J // B) // REP) * B + J % B
        rc = tl.arange(0, C)
        c64 = tl.arange(0, 64)
        cv = iv * BV + tl.arange(0, BV)
        D1 = tl.zeros([64, BV], tl.float32)
        D2 = tl.zeros([64, BV], tl.float32)
        for n in range(N):
            L = J * N + n
            Lk = Jk * N + n
            so = L * K * V
            co = L * C * V + rc[:, None] * V + cv[None, :]
            ko = Lk * C * K + rc[:, None] * K
            mo = L * C * C + rc[:, None] * C + rc[None, :]
            vo = L * C + rc
            k1 = tl.load(k_ptr + ko + c64[None, :]).to(tl.float16)
            k2 = tl.load(k_ptr + ko + 64 + c64[None, :]).to(tl.float16)  # |k| <= 1
            q1 = (tl.load(q_ptr + ko + c64[None, :]) * 1024.0).to(tl.float16)
            q2 = (tl.load(q_ptr + ko + 64 + c64[None, :]) * 1024.0).to(tl.float16)  # |q| <= Dk^-1/2
            e = _e16(tl.maximum(tl.max(tl.max(tl.abs(D1), 1), 0), tl.max(tl.max(tl.abs(D2), 1), 0)))
            D1h = (D1 * _up(e)).to(tl.float16)
            D2h = (D2 * _up(e)).to(tl.float16)
            kdS = (tl.dot(k1, D1h, out_dtype=tl.float32) + tl.dot(k2, D2h, out_dtype=tl.float32)) * _dn(e)
            qdS = (tl.dot(q1, D1h, out_dtype=tl.float32) + tl.dot(q2, D2h, out_dtype=tl.float32)) * _dn(e) * 0.0009765625
            beg = tl.load(beg_ptr + vo)
            egc = tl.load(egc_ptr + vo)
            eg = tl.load(eg_ptr + vo)
            dgcg = tl.load(dgcg_ptr + vo)
            dec = tl.load(dec_ptr + L)
            t = tl.load(src_ptr + co) - beg[:, None] * kdS
            Mn = tl.load(m_ptr + mo)
            em = _e16(tl.max(tl.max(tl.abs(Mn), 1), 0))
            et = _e16(tl.max(tl.max(tl.abs(t), 1), 0))
            du = tl.dot((Mn * _up(em)).to(tl.float16), (t * _up(et)).to(tl.float16), out_dtype=tl.float32) * _dn(em) * _dn(et)
            A = tl.load(a_ptr + mo)
            ea = _e16(tl.max(tl.max(tl.abs(A), 1), 0))
            ed = _e16(tl.max(tl.max(tl.abs(du), 1), 0))
            Adu = tl.dot((A * _up(ea)).to(tl.float16), (du * _up(ed)).to(tl.float16), out_dtype=tl.float32) * _dn(ea) * _dn(ed)
            tl.store(do_ptr + co, tl.load(e_ptr + co) + eg[:, None] * qdS + Adu)
            x = egc[:, None] * (dgcg[:, None] * tl.load(u_ptr + co) + du)
            ex = _e16(tl.max(tl.max(tl.abs(x), 1), 0))
            xh = (x * _up(ex)).to(tl.float16)
            D1 = (
                tl.load(f_ptr + so + c64[:, None] * V + cv[None, :])
                + dec * D1
                + tl.dot(tl.trans(k1), xh, out_dtype=tl.float32) * _dn(ex)
            )
            D2 = (
                tl.load(f_ptr + so + (64 + c64[:, None]) * V + cv[None, :])
                + dec * D2
                + tl.dot(tl.trans(k2), xh, out_dtype=tl.float32) * _dn(ex)
            )

    _K4.update(src=k_tan_src, walk=k_walk_t2)
    return _K4


def gdr4(qc, kc, vc, g, beta, dqc=None, dkc=None, dvc=None, dg=None, dbeta=None, bv_block=64):
    """The gated delta rule and its tangent on head-major contiguous chunk tensors (float32):
        qc (l2-normalised, times Dk^-1/2), kc (l2-normalised) [Hk, B, N, C, K];  vc [Hk, rep, B, N, C, V];  g, beta [Hk, rep, B, N, C]
      (value head hk * rep + r uses key head hk; rows padded with zeros to N chunks of C = 64).  Tangents in the same shapes, or all None.
    Primal = gdr3's residual form in torch (exact fp32 products).  Tangent = small [C, C] pieces in torch, then k_tan_src (all S-dependent
    sources) and k_walk_t2 (walk + output) on tensor cores.  Returns o, do [Hk, rep, B, N, C, V] (do None without tangents)."""
    STAT["calls"] += 1
    tan = dkc is not None
    t0 = _tick() if PROF["on"] else 0.0
    Hk, B, N, C, K = kc.shape
    rep, V = vc.shape[1], vc.shape[-1]
    dev = kc.device
    assert kc.dtype == torch.float32 and K == 128 and C == 64 and V % bv_block == 0
    b = beta.unsqueeze(-1)
    G = g.cumsum(-1)
    eG = G.exp().unsqueeze(-1)
    GC = G[..., -1:]
    eGc = (GC - G).exp().unsqueeze(-1)
    dec = GC.exp().unsqueeze(-1)  # dec [Hk, rep, B, N, 1, 1]
    Dm = torch.tril((G.unsqueeze(-1) - G.unsqueeze(-2)).exp())
    kT = kc.transpose(-1, -2)
    kk = (kc @ kT).unsqueeze(1)
    qk = (qc @ kT).unsqueeze(1)
    KK = torch.tril(kk * Dm, -1)
    eye = torch.eye(C, dtype=kc.dtype, device=dev)
    M = torch.linalg.solve_triangular(b * KK + eye, eye, upper=False, unitriangular=True).contiguous()
    Aqk = qk * Dm
    beG = b * eG
    bv = b * vc
    kq = kc.unsqueeze(1)
    kTq = kT.unsqueeze(1)
    if PROF["on"]:
        t1 = _tick()
        STAT["prep"] += t1 - t0
    S = torch.zeros(Hk, rep, B, K, V, device=dev)
    Sall = torch.empty(Hk, rep, B, N, K, V, device=dev)
    uall = torch.empty(Hk, rep, B, N, C, V, device=dev)
    kSall = torch.empty_like(uall) if tan else None
    for n in range(N):
        Sall[:, :, :, n] = S
        kS = kq[:, :, :, n] @ S
        if tan:
            kSall[:, :, :, n] = kS
        u = M[:, :, :, n] @ torch.addcmul(bv[:, :, :, n], beG[:, :, :, n], kS, value=-1.0)
        uall[:, :, :, n] = u
        if n + 1 < N:
            S = dec[:, :, :, n] * S + kTq[:, :, :, n] @ (eGc[:, :, :, n] * u)
    if PROF["on"]:
        t2 = _tick()
        STAT["walk"] += t2 - t1
    qS = qc.unsqueeze(1) @ Sall
    o = (eG * qS).add_(Aqk @ uall)
    if not tan:
        if PROF["on"]:
            STAT["prep"] += _tick() - t2
        return o, None
    STAT["tan"] += 1
    K4 = kernels4()
    db = dbeta.unsqueeze(-1)
    dG = dg.cumsum(-1)
    dGu = dG.unsqueeze(-1)
    dGC = dG[..., -1:]
    dfac = dGu - dG.unsqueeze(-2)
    X = dkc @ kT
    dL = (db * KK).add_(b * torch.tril(((X + X.transpose(-1, -2)).unsqueeze(1) + kk * dfac) * Dm, -1))
    del X
    dAqk = ((dqc @ kT + qc @ dkc.transpose(-1, -2)).unsqueeze(1) + qk * dfac) * Dm
    dd = (dec * dGC.unsqueeze(-1)).reshape(-1).contiguous()
    dGCG = (dGC.unsqueeze(-1) - dGu).contiguous()
    dGu = dGu.contiguous()
    src = torch.empty_like(uall)
    Fsrc = torch.empty_like(Sall)
    E = torch.empty_like(uall)
    do = torch.empty_like(uall)
    nv = V // bv_block
    cg = lambda x: x if x.is_contiguous() else x.contiguous()
    K4["src"][(nv, Hk * rep * B * N)](
        Sall,
        uall,
        kSall,
        cg(vc),
        cg(dvc),
        qS,
        cg(dkc),
        cg(dqc),
        cg(dL),
        cg(dAqk),
        cg(b),
        cg(db),
        cg(eG),
        dGu,
        cg(eGc),
        dd,
        src,
        Fsrc,
        E,
        B * N,
        rep,
        K=K,
        V=V,
        C=C,
        BV=bv_block,
        num_warps=8,
    )
    if PROF["on"]:
        t3 = _tick()
        STAT["prep"] += t3 - t2
    K4["walk"][(nv, Hk * rep * B)](
        cg(kc),
        cg(qc),
        M,
        cg(Aqk),
        src,
        Fsrc,
        E,
        uall,
        cg(beG),
        cg(eGc),
        cg(eG),
        dGCG,
        cg(dec),
        do,
        N,
        B,
        rep,
        K=K,
        V=V,
        C=C,
        BV=bv_block,
        num_warps=8,
    )
    if PROF["on"]:
        STAT["walk"] += _tick() - t3
    return o, do
