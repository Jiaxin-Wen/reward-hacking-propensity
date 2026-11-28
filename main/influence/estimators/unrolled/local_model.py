"""The quadratic local model of the training loss around an anchor, and the three model passes built on it.

Around an anchor value B_k of the adapter's trained vector, the logits of a token are linearised, z(B) = z_k + J_k (B - B_k),
and its cross-entropy is expanded to second order in u = J_k (B - B_k):

    l(B) = CE(z_k) + (p_k - e_y) . u + 1/2 u^T (diag(p_k) - p_k p_k^T) u,        p_k = softmax(z_k), y = the token's label.

Its gradient in B is J_k^T r with the residual r = p_k - e_y + p_k * (u - <p_k, u>), and its Hessian is the Gauss-Newton
matrix J_k^T (diag(p_k) - p_k p_k^T) J_k at the anchor, the same at every B. The loss of a batch is the sum over its rows
of the mean of l over the row's supervised tokens (token weight w = 1 / n), as in the SFT trainer.

Three passes, all at the anchor (LocalModel):

    gradient(rows, anchor, offset)                    the local model's batch gradient at B = anchor + offset, and each
                                                      row's local loss; offset = 0 gives the true gradient at the anchor
    gradient(..., curvature_only=True)                the Gauss-Newton product G offset (residual p_k * (u - <p_k, u>))
    token_terms(row, anchor, offset, directions)      per supervised token, w <direction, d l_token / dB> at
                                                      B = anchor + offset: the split of <direction, row gradient> over
                                                      the row's tokens, for several directions in one pass

How they are computed. u needs J_k times a vector: one forward pass with the adapter vector carried as a dual number
(forward-mode differentiation), which gives z_k and u at every supervised position together. J_k^T r is one reverse sweep
through the layers above the adapter, recomputed one at a time from the layer inputs the forward pass kept; that part, the
adapter hook and the fp32 forward below the adapter are the curvature pass of main.influence.estimators.curvature, which
this class extends. token_terms runs the row once per tangent in one batch (the offset first, then the directions) with
one dual vector per batch element, and needs no reverse sweep.

Numerics, as in the runs behind the post: every layer in fp32 with exact products (the split GEMM of
main.influence.numerics.gemm on the checkpoint's bf16 weights, with a forward-mode rule added here), the gated delta rule
through main.influence.kernels.gdn_fast (exact forward-mode derivative), plain-torch attention, packs of at most 8 rows
and 4,096 padded tokens sorted by length, 2,048 supervised positions per output-layer chunk. The research code read the
activations entering the adapter's layer from a cache computed once in fp32; here they are recomputed in fp32 for every
pack, which is the same computation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD

from ....corpus import IGNORE_INDEX, to_model_row
from ...numerics import gemm
from ...token_scores import length_sorted_packs
from .. import curvature
from ..curvature import CurvaturePass

HEAD_CHUNK = 2048  # supervised positions per output-layer chunk (two fp32 [chunk, vocabulary] tensors)


class TangentMM(torch.autograd.Function):
    """The exact GEMM of numerics.gemm (a @ b, frozen bf16 weight operand b) with a forward-mode rule next to its
    backward: the tangent of the product is the same exact GEMM applied to the tangent of a."""

    @staticmethod
    def forward(a, b):
        return gemm.mm_exact(a, b)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[1])
        ctx.save_for_forward(inputs[1])
        ctx.set_materialize_grads(False)  # no weight-sized zero tangent for the frozen operand

    @staticmethod
    def backward(ctx, g):
        (b,) = ctx.saved_tensors
        return (TangentMM.apply(g, b.t()) if g is not None and ctx.needs_input_grad[0] else None), None

    @staticmethod
    def jvp(ctx, tangent_a, tangent_b):
        (b,) = ctx.saved_tensors
        return None if tangent_a is None else TangentMM.apply(tangent_a, b)


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """torch.nn.functional.linear: the exact GEMM with the forward-mode rule where numerics.gemm.linear would run its
    exact GEMM (fp32 CUDA activations, bf16 weight, exact matmuls requested), numerics.gemm.linear otherwise."""
    exact = not gemm.low_precision() and not torch.backends.cuda.matmul.allow_tf32
    if exact and x.is_cuda and x.dtype == torch.float32 and weight.dtype == torch.bfloat16:
        y = TangentMM.apply(x.reshape(-1, x.shape[-1]), weight.t()).reshape(*x.shape[:-1], weight.shape[0])
        return y if bias is None else y + bias
    return gemm.linear(x, weight, bias)


def prepare_model(model: Any) -> None:
    """Put the model into the precision of the passes: the curvature pass's preparation (fp32 activations, bf16 Linear
    weights through the exact GEMM, pure-torch delta-rule layers, plain attention), then route linear layers through
    `linear` so that the forward-mode pass can cross them. Changes the model and process-wide torch switches."""
    curvature.prepare_model(model, exact_gemm=True)
    torch.nn.functional.linear = linear


def local_residual(
    logits: torch.Tensor,
    tangent: torch.Tensor | None,
    label: torch.Tensor,
    weight: torch.Tensor,
    curvature_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    """(weighted residual [n, vocabulary], local loss per token [n]) of the quadratic local model at n positions.

    logits = z_k at the anchor, tangent = u = J_k (B - B_k) or None at the anchor itself, weight = the token weights w.
    The residual is d(local loss)/d(logits) times w: p_k - e_y + p_k * (u - <p_k, u>); without a tangent p_k - e_y;
    with curvature_only just the curvature term p_k * (u - <p_k, u>) (then no loss is returned)."""
    p = torch.softmax(logits, -1)
    index = label[:, None]
    loss = None
    if tangent is None:
        if curvature_only:
            return torch.zeros_like(p), None
        residual = p
        loss = torch.logsumexp(logits, -1) - logits.gather(1, index)[:, 0]
    else:
        pu = (p * tangent).sum(-1, keepdim=True)
        if not curvature_only:
            ce = torch.logsumexp(logits, -1) - logits.gather(1, index)[:, 0]
            loss = ce + (pu[:, 0] - tangent.gather(1, index)[:, 0]) + 0.5 * ((p * tangent * tangent).sum(-1) - pu[:, 0] ** 2)
        residual = p * (tangent - pu)
        if not curvature_only:
            residual = residual + p
    if not curvature_only:
        residual = residual.scatter_add(1, index, -torch.ones(index.shape, device=p.device, dtype=p.dtype))
    return residual * weight[:, None], loss


class LocalModel(CurvaturePass):
    """The passes of the quadratic local model for one model + rank-1 adapter (see the module docstring). The adapter
    supplies the adapted module, the frozen input vector A and the scale; its trained vector is not used: every pass
    takes the anchor explicitly."""

    def __init__(self, model: Any, adapter: Any, max_pack_tokens: int = 4096, max_pack_rows: int = 8):
        super().__init__(model, adapter, max_pack_tokens, max_pack_rows)
        if getattr(model.lm_head, "bias", None) is not None:
            raise ValueError("the passes take the logit tangent as lm_head(hidden tangent): lm_head must have no bias")

    def _vector(self, values: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(values), device=self.device, dtype=torch.float32)

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(hidden).float()

    def _anchor_pass(self, rows: Sequence[Dict[str, Any]], anchor: torch.Tensor, tangent: torch.Tensor | None, select):
        """One forward pass with the adapter vector anchor (+ tangent, as a dual number) -> (layer inputs above the
        adapter [primal], layer keyword arguments, gate, input of the last norm [primal], tangent of the normed
        hidden state at the positions `select` (None without a tangent))."""
        with torch.no_grad(), fwAD.dual_level():
            inputs, layer_kw, gate = self._forward(rows, anchor if tangent is None else fwAD.make_dual(anchor, tangent))
            final = inputs.pop("final")
            hidden_tangent = fwAD.unpack_dual(self.backbone.norm(final[select])).tangent
            inputs = {li: fwAD.unpack_dual(x).primal.detach() for li, x in inputs.items()}
            final = fwAD.unpack_dual(final).primal.detach()
            hidden_tangent = None if hidden_tangent is None else hidden_tangent.detach()
        return inputs, layer_kw, gate, final, hidden_tangent

    def gradient(
        self, rows: Sequence[Dict[str, Any]], anchor: np.ndarray, offset: np.ndarray | None = None, curvature_only: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(gradient [d] float64, local loss of every row [rows]) of the local model anchored at `anchor`, evaluated at
        anchor + offset, summed over the rows (each row: the mean over its supervised tokens). curvature_only: the
        Gauss-Newton product G offset instead of the gradient (zero for a zero offset; the losses are then zero)."""
        rows = list(rows)
        moved = offset is not None and bool(np.any(offset))
        total = torch.zeros(self.hidden, device=self.device, dtype=torch.float64)
        losses = np.zeros(len(rows))
        if curvature_only and not moved:
            return total.cpu().numpy(), losses
        anchor_t = self._vector(anchor)
        tangent = self._vector(offset) if moved else None
        for pack in length_sorted_packs(rows, self.max_pack_tokens, self.max_pack_rows):
            chunk = [rows[i] for i in pack]
            row_index, position, label, weight = self._scored(chunk)
            inputs, layer_kw, gate, final, hidden_tangent = self._anchor_pass(chunk, anchor_t, tangent, (row_index, position))
            cotangent = torch.zeros_like(final)
            pack_loss = torch.zeros(len(chunk), device=self.device, dtype=torch.float64)
            for c0 in range(0, len(label), HEAD_CHUNK):
                sl = slice(c0, c0 + HEAD_CHUNK)
                x = final[row_index[sl], position[sl]].detach().requires_grad_(True)
                with torch.enable_grad():
                    logits = self._logits(self.backbone.norm(x))
                with torch.no_grad():
                    u = None if hidden_tangent is None else self._logits(hidden_tangent[sl])
                    residual, token_loss = local_residual(logits.detach(), u, label[sl], weight[sl], curvature_only)
                    if token_loss is not None:
                        pack_loss.index_add_(0, row_index[sl], (token_loss * weight[sl]).double())
                (grad,) = torch.autograd.grad(logits, x, residual)
                cotangent[row_index[sl], position[sl]] = grad.detach()
                del x, logits, u, residual, grad
            delta = self._sweep(inputs, layer_kw, cotangent)  # d(loss)/d(output of the adapter's layer)
            gate = self.scale * gate.float()
            for j, r in enumerate(chunk):
                n = len(r["input_ids"])
                total += (gate[j, :n].double()[:, None] * delta[j, :n].double()).sum(0)
            losses[pack] = pack_loss.cpu().numpy()
            del inputs, final, cotangent, delta, gate, hidden_tangent
        return total.cpu().numpy(), losses

    def token_terms(
        self, row: Dict[str, Any], anchor: np.ndarray, offset: np.ndarray, directions: Sequence[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(predicting positions [n], labels [n], terms [n, directions] float64) of one row: for every supervised token
        and direction, w <direction, d(local loss of the token)/dB> at anchor + offset. Summed over the tokens of a
        batch this is <direction, the batch gradient of `gradient`>."""
        moved = bool(np.any(offset))
        tangents = ([offset] if moved else []) + [np.asarray(d) for d in directions]
        n = len(tangents)
        _, position, label, weight = self._scored([row])
        anchor_t = self._vector(anchor).expand(n, 1, -1).contiguous()
        tangent_t = self._vector(np.array(tangents))[:, None, :]
        with torch.no_grad(), fwAD.dual_level():
            inputs, _, _ = self._forward([row] * n, fwAD.make_dual(anchor_t, tangent_t))
            hidden, hidden_tangent = fwAD.unpack_dual(self.backbone.norm(inputs.pop("final")[:, position]))
            hidden, hidden_tangent = hidden[0].detach(), hidden_tangent.detach()
            del inputs
        first = int(moved)  # index of the first direction among the tangents
        terms = torch.zeros(len(label), len(directions), device=self.device, dtype=torch.float64)
        with torch.no_grad():
            for c0 in range(0, len(label), HEAD_CHUNK):
                sl = slice(c0, c0 + HEAD_CHUNK)
                u = self._logits(hidden_tangent[0, sl]) if moved else None
                residual, _ = local_residual(self._logits(hidden[sl]), u, label[sl], weight[sl])
                for j in range(len(directions)):
                    terms[sl, j] = (residual * self._logits(hidden_tangent[first + j, sl])).sum(-1).double()
                del u, residual
        return position.cpu().numpy(), label.cpu().numpy(), terms.cpu().numpy()


def model_rows(corpus_rows: List[Dict[str, Any]], max_length: int) -> Dict[int, Dict[str, Any]]:
    """ex_id -> the next-token view of each corpus row that has a supervised token within max_length."""
    rows = (to_model_row(r, max_length) for r in corpus_rows)
    return {r["ex_id"]: r for r in rows if any(label != IGNORE_INDEX for label in r["labels"])}
