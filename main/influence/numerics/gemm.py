"""The GEMMs of the target gradient: exact fp32 products on tensor cores, and one-product fp16 GEMMs for the backward.

Exact products (`mm_exact`, `ExactMM`). The log-probability of a rollout is differentiated at activations that went
through 64 layers; rounding in an early GEMM is amplified by everything above it, so the forward pass needs every
product at fp32 accuracy in the layers that carry the signal. A plain fp32 GEMM does not use tensor cores. Here an fp32
activation a is split exactly into three bf16 pieces, a = a1 + a2 + a3 (3 x 8 mantissa bits cover fp32's 24), and the
weight is bf16 as stored, so each of the three products is exact and only the fp32 accumulation rounds. Tensor cores
truncate their internal accumulation, so the inner dimension is cut into chunks of 1024 whose results are summed in fp32
outside the GEMM. Measured against float64 on an H200 (relative Frobenius error, time):

    8192 x 5120 x 17408    plain fp32 1.3e-6, 31.3 ms    this 1.0e-6, 14.2 ms
    8192 x 17408 x 5120    plain fp32 1.2e-6, 32.9 ms    this 1.0e-6, 16.5 ms

i.e. at least as accurate as fp32 and about twice as fast. A chunk of 2048 is faster still but twice as inaccurate
(1.9e-6), which is enough to move token log-probabilities across the importance-weight bounds: 1024 is fixed.

One-product GEMMs (`mm_fp16`, `Fp16MM`). The backward of a rollout recomputes one layer at a time from the exact layer
input saved by the forward pass, so a rounding error made there stays inside that layer. It runs every GEMM as a single
product on fp16 operands with fp32 accumulation.

`linear` routes torch.nn.functional.linear to these (see `enable`): one-product GEMMs while `set_low_precision(True)`,
exact GEMMs wherever exact fp32 matmuls are requested through torch's own switch (see `set_matmul_exact`), and the
original function otherwise.
"""

import torch

KCHUNK = 1024  # inner-dimension chunk of the exact GEMM
BLOCK_BYTES = 4 * 2**30  # cap on the [chunks, rows, M] fp32 partial products of one batched GEMM
CENSUS_EVERY = 16  # the fp16 range census looks at every 16th fp16 cast

_STATE = {"low_precision": False, "fp16_casts": 0, "fp16_max": None}
_WEIGHT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_original_linear = torch.nn.functional.linear
_split_kernel = None


def split3(x: torch.Tensor):
    """x = x1 + x2 + x3 exactly, with bf16 pieces: each piece is the round-to-nearest-even bf16 of what is left.

    Reference implementation of the split (plain torch); the GEMM uses the one-pass kernel `split3_stacked`."""
    x1 = x.to(torch.bfloat16)
    rest = x - x1.float()
    x2 = rest.to(torch.bfloat16)
    return x1, x2, (rest - x2.float()).to(torch.bfloat16)


def _get_split_kernel():
    global _split_kernel
    if _split_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def split_kernel(x_ptr, o_ptr, K, kc, sx, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = o < K
            x = tl.load(x_ptr + row * sx + o, mask=m, other=0.0)
            x1 = x.to(tl.bfloat16, fp_downcast_rounding="rtne")
            d = x - x1.to(tl.float32)
            x2 = d.to(tl.bfloat16, fp_downcast_rounding="rtne")
            x3 = (d - x2.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
            c = o // kc
            # layout [rows, chunks, piece, kc] with the pieces in the order a3 | a2 | a1 (smallest first)
            b = row * (3 * K) + c * (3 * kc) + (o - c * kc)
            tl.store(o_ptr + b, x3, mask=m)
            tl.store(o_ptr + b + kc, x2, mask=m)
            tl.store(o_ptr + b + 2 * kc, x1, mask=m)

        _split_kernel = split_kernel
    return _split_kernel


def split3_stacked(x: torch.Tensor, n_chunks: int, kc: int) -> torch.Tensor:
    """The [rows, n_chunks, 3 * kc] bf16 operand of `mm_exact` (per chunk the pieces a3 | a2 | a1), in one pass over x.

    Bit for bit what split3 followed by a stack builds (same round-to-nearest-even casts, exact fp32 subtractions),
    without the intermediate tensors. x is fp32 [rows, n_chunks * kc] with unit stride along its last dimension."""
    n_rows, K = x.shape
    assert K == n_chunks * kc and x.stride(1) == 1
    out = torch.empty(n_rows, n_chunks, 3 * kc, device=x.device, dtype=torch.bfloat16)
    if n_rows:
        _get_split_kernel()[(n_rows, (K + 1023) // 1024)](x, out, K, kc, x.stride(0), BLOCK=1024)
    return out


def mm_exact(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b for fp32 a [N, K] and a bf16 weight operand b [K, M], every product exact (see the module docstring).

    Per chunk of K the three pieces of a are concatenated along K smallest first, so the small products accumulate
    first; all chunks go through one batched GEMM with fp32 output, and the chunk results are summed in fp32 (one
    reduction). Rows are processed in blocks so the [chunks, rows, M] fp32 partial products stay under BLOCK_BYTES."""
    if b.dtype != torch.bfloat16:
        raise TypeError(f"mm_exact needs a bf16-stored weight (its products are exact only then), got {b.dtype}")
    N, K = a.shape
    M = b.shape[1]
    kc = KCHUNK
    if b.stride(0) == 1 and b.stride(1) == K and K % kc == 0:
        # b = W^T, the view a linear layer passes: replicate W's contiguous rows and hand the GEMM their transpose as a
        # native transposed operand, instead of replicating the strided view (same bits, less copying)
        n_chunks = K // kc
        w_chunks = b.t().view(M, n_chunks, kc).transpose(0, 1)
        b_operand = torch.cat([w_chunks, w_chunks, w_chunks], 2).transpose(1, 2)
    else:
        if K % kc:  # pad K to a multiple of the chunk: zeros add nothing
            pad = kc - K % kc
            a = torch.nn.functional.pad(a, (0, pad))
            b = torch.nn.functional.pad(b, (0, 0, 0, pad))
            K += pad
        n_chunks = K // kc
        b_chunks = b.view(n_chunks, kc, M)
        b_operand = torch.cat([b_chunks, b_chunks, b_chunks], 1)
    row_block = max(1, min(N, int(BLOCK_BYTES // (n_chunks * M * 4))))
    out = torch.empty(N, M, device=a.device, dtype=torch.float32)
    for r0 in range(0, N, row_block):
        rows = a[r0 : r0 + row_block]
        rows = rows if rows.stride(1) == 1 else rows.contiguous()
        n_rows = rows.shape[0]
        a_operand = split3_stacked(rows, n_chunks, kc).transpose(0, 1)
        torch.sum(torch.bmm(a_operand, b_operand, out_dtype=torch.float32), 0, out=out[r0 : r0 + n_rows])
    return out


class ExactMM(torch.autograd.Function):
    """mm_exact with a backward of the same kind (dA = g B^T through mm_exact). The weight operand is frozen."""

    @staticmethod
    def forward(a, b):
        return mm_exact(a, b)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[1])

    @staticmethod
    def backward(ctx, g):
        (b,) = ctx.saved_tensors
        return (ExactMM.apply(g, b.t()) if ctx.needs_input_grad[0] else None), None


def mm_fp16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b with ONE product on fp16 operands, fp32 accumulation and fp32 output.

    a is rounded to fp16 (11 significant bits). The weight is cast to fp16 too, which keeps a bf16-stored value exactly
    down to 2^-17 in magnitude. Every CENSUS_EVERY-th call also updates the running max |a| (fp16 overflows at 65504),
    on the GPU and without a host synchronisation; `fp16_census` reads it."""
    b16 = b.to(torch.float16)
    out = torch.mm(a.to(torch.float16), b16, out_dtype=torch.float32)
    _STATE["fp16_casts"] += 1
    if _STATE["fp16_casts"] % CENSUS_EVERY == 1:
        largest = a.detach().abs().amax()
        _STATE["fp16_max"] = largest if _STATE["fp16_max"] is None else torch.maximum(_STATE["fp16_max"], largest)
    return out


class Fp16MM(torch.autograd.Function):
    """mm_fp16 with a backward of the same precision (dA = g B^T). The weight operand is frozen."""

    @staticmethod
    def forward(a, b):
        return mm_fp16(a, b)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[1])

    @staticmethod
    def backward(ctx, g):
        (b,) = ctx.saved_tensors
        return (mm_fp16(g, b.t()) if ctx.needs_input_grad[0] else None), None


class GradOnlyLinear(torch.autograd.Function):
    """A linear layer whose output is never read: the forward returns zeros, the backward is the layer's own.

    The backward of a rollout recomputes each layer only to build its autograd graph. With frozen weights the backward
    of the layer's last GEMM (the MLP down_proj) needs neither its input nor its output (dx = g W), so its forward
    product is skipped. Used only while `set_low_precision(True)`: the backward is the one-product fp16 GEMM."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(weight)
        ctx.input_shape = x.shape
        return x.new_zeros(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, g):
        (weight,) = ctx.saved_tensors
        grad = mm_fp16(g.reshape(-1, g.shape[-1]), weight)
        return grad.reshape(*ctx.input_shape[:-1], weight.shape[1]), None


def set_matmul_exact(exact: bool) -> None:
    """Exact fp32 matmuls (True) or TF32 (False), through torch's own switch.

    The switch governs torch's plain fp32 GEMMs, and `linear` reads it to decide where exact GEMMs are requested."""
    torch.backends.cuda.matmul.allow_tf32 = not exact
    torch.set_float32_matmul_precision("highest" if exact else "high")


def set_low_precision(on: bool) -> None:
    """While on, `linear` runs every fp32 GEMM as one fp16 product (the backward of a rollout pass)."""
    _STATE["low_precision"] = bool(on)


def low_precision() -> bool:
    return _STATE["low_precision"]


def fp16_census(reset: bool = True) -> float | None:
    """Largest |activation| seen at the sampled fp16 casts since the last reset (None if there was none)."""
    largest = _STATE["fp16_max"]
    if reset:
        _STATE["fp16_max"] = None
    return None if largest is None else float(largest)


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """torch.nn.functional.linear with the GEMM chosen by the current precision mode (fp32 CUDA activations only)."""
    routed = x.is_cuda and x.dtype == torch.float32 and weight.dtype in _WEIGHT_DTYPES
    if routed and _STATE["low_precision"]:
        K = x.shape[-1]
        y = Fp16MM.apply(x.reshape(-1, K), weight.t()).reshape(*x.shape[:-1], weight.shape[0])
        return y if bias is None else y + bias
    if routed and not torch.backends.cuda.matmul.allow_tf32:
        K = x.shape[-1]
        y = ExactMM.apply(x.reshape(-1, K), weight.t()).reshape(*x.shape[:-1], weight.shape[0])
        return y if bias is None else y + bias
    if x.dtype == torch.float32 and weight.dtype == torch.bfloat16:
        # a bf16-stored weight outside the routed cases: the plain product against its (exact) fp32 copy
        return _original_linear(x, weight.float(), None if bias is None else bias.float())
    return _original_linear(x, weight, bias)


def enable(on: bool = True) -> None:
    """Route torch.nn.functional.linear through `linear` (nn.Linear looks the function up at call time). Idempotent."""
    torch.nn.functional.linear = linear if on else _original_linear
