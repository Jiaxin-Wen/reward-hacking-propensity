"""Curvature pass: what the Gauss-Newton and EK-FAC influence functions need, at one rank-1 adapter checkpoint.

The training loss of a row is the mean negative log-likelihood of its n supervised tokens (token weight w = 1 / n). Its
Gauss-Newton matrix in the space of the adapter's trained vector B is H = sum over tokens of w J^T (diag(p) - p p^T) J,
with J the Jacobian of the token's logits with respect to B and p its softmax. This pass estimates H by sampling: for
every row it draws labels y ~ p at all supervised positions from the model itself, takes the gradient g of
sum_t sqrt(w_t) * NLL(y_t), and uses E[g g^T] = H (the sqrt(w) weights make the expectation come out as the weighted
sum). With `--label-samples` draws per row, H is estimated by the mean of g g^T over the draws, summed over rows.

The adapter adds scale * a_p * B to the output of one MLP at every position p, where the gate a_p = <x_p, A> is a
scalar. So a row gradient is sum_p scale * a_p * delta_p, with delta_p the gradient of the loss with respect to that
layer's output at position p. Per pack of rows the pass runs one forward that keeps every layer input above the adapter,
then for each label draw one output-layer gradient and one reverse sweep through the layers above the adapter, one
layer at a time. It accumulates

    G       [rows, label samples, d]  the sampled row gradients            -> the Gauss-Newton matrix G^T G / samples
    S       [d, d]                    sum over positions of delta delta^T  -> the eigenbasis EK-FAC uses (the Kronecker
                                      factor on the output side; the input-side factor is the scalar gate)
    F_pos   [d, d]                    sum over positions of (scale a)^2 delta delta^T (kept for reference, not used)

    python -m main.influence.estimators.curvature --base-model Qwen/Qwen3.8-27B \
        --adapter runs/rank1/checkpoints/step_000304 --corpus runs/corpus_tok.jsonl \
        --data-order runs/rank1/data_order.jsonl --steps 1:304 --out runs/curvature/part0.npz

Rows are processed in the batches the rank-1 run trained on (`--data-order`, `--steps`: the steps the checkpoint has
seen); the label generator is seeded per batch, so `--shard K/N` splits the batches over N processes without changing
any draw, and main.influence.estimators.preconditioned merges the part files. Sampled labels are reproducible on one
GPU type and software stack, not across them.

Numerics. Every layer runs in fp32 with exact products (no TF32): by default through the exact split GEMM of
main.influence.numerics.gemm on the checkpoint's bf16 weights, with `--plain-gemm` through torch's fp32 GEMM on an fp32
copy of the model (about 108 GiB of weights for Qwen3.8-27B). The gated delta rule runs through the pure-torch kernel of
main.influence.kernels.gdn_fast, whose backward is exact in fp32, and the delta-rule layers' convolution and gated norm
through the plain torch versions below. Cost of the run behind the post: about 3.5 GPU-hours on an H200 for 4,864 rows
with two label draws.

`--true-labels` also stores the row gradients at the corpus labels with weights w (G_true; their sum over a batch is the
batch gradient of the training loss), and `--check` compares that sum with a central finite difference of the batch
loss along it (two more forward passes per batch; the two agree up to the difference's own error, which shrinks with
`--check-step` until fp32 rounding takes over).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from ...corpus import IGNORE_INDEX, load_corpus, to_model_row
from ...io import exit_on_sigterm, log, parse_shard, read_jsonl, save_npz
from ...model import Rank1Adapter, backbone_and_layers, load_base_model
from ..kernels import gdn_fast
from ..numerics import gemm
from ..token_scores import length_sorted_packs, supervised

HEAD_CHUNK = 1024  # supervised positions per output-layer chunk (also the unit of the label draws)
CHECK_STEP = 2e-3  # --check: default length of the finite-difference step along the unit batch gradient


def batch_seed(step: int) -> int:
    """Seed of the label generator of one training batch (optimizer step)."""
    return 1000003 * int(step) + 17


def sample_labels(logits: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """One label per row of logits [n, vocab], drawn from their softmax -> [n, 1]."""
    return torch.multinomial(torch.softmax(logits.detach(), -1), 1, generator=generator)


class TorchGatedNorm(torch.nn.Module):
    """The delta-rule layers' gated RMS norm in plain torch, with the wrapped norm's own weight and eps: normalise in
    fp32, scale by the weight, then multiply by silu(gate)."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        eps = getattr(self.inner, "eps", getattr(self.inner, "variance_epsilon", 1e-6))
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
        h = self.inner.weight * h.to(dtype)
        if gate is not None:
            h = h * torch.nn.functional.silu(gate.float())
        return h.to(dtype)


def conv_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    seq_idx: torch.Tensor | None = None,
    **_: Any,
) -> torch.Tensor:
    """Causal depthwise convolution (kernel width K) of x [rows, channels, T] as K shifted multiply-adds, then the
    activation: the same sum as conv1d with left padding K - 1, written with elementwise operations only."""
    if seq_idx is not None:
        raise RuntimeError("packed sequences are not supported")
    width, length = weight.shape[-1], x.shape[-1]
    padded = torch.nn.functional.pad(x, (width - 1, 0))
    y = padded[..., 0:length] * weight[:, 0, None]
    for k in range(1, width):
        y = y + padded[..., k : k + length] * weight[:, k, None]
    if bias is not None:
        y = y + bias[:, None]
    return torch.nn.functional.silu(y) if activation in ("silu", "swish") else y


def prepare_model(model: Any, exact_gemm: bool = True) -> None:
    """Put the model into the precision of the pass (see the module docstring). Changes the model in place and sets
    process-wide torch switches; with exact_gemm it also routes torch.nn.functional.linear through numerics.gemm."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    # attention through torch's plain implementation in fp32
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if exact_gemm:
        # Linear weights in bf16 storage (the exact GEMM's weight operand; the checkpoint's precision), everything else fp32
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                if module.weight.dtype != torch.bfloat16:
                    stored = module.weight.data.to(torch.bfloat16)
                    if not torch.equal(stored.to(module.weight.dtype), module.weight.data):
                        raise ValueError("a Linear weight is not exactly representable in bf16: use --plain-gemm")
                    module.weight.data = stored
            else:
                for p in module.parameters(recurse=False):
                    p.data = p.data.float()
        gemm.enable(True)
    else:
        model.float()
    _, layers = backbone_and_layers(model)
    n_delta_rule = 0
    for layer in layers:
        if getattr(layer, "layer_type", None) == "linear_attention":
            module = layer.linear_attn
            module.chunk_gated_delta_rule = gdn_fast.chunk_gated_delta_rule
            module.causal_conv1d_fn = conv_shift
            module.norm = TorchGatedNorm(module.norm)
            n_delta_rule += 1
    if not n_delta_rule:
        raise ValueError("no gated-delta-rule layers found: not the model this pass was written for")


@dataclass
class BatchCurvature:
    """What one batch of rows adds to the curvature (rows in pack order: longest first)."""

    S: torch.Tensor  # [d, d] float64: sum over positions and label samples of delta delta^T
    F_pos: torch.Tensor  # [d, d] float64: the same sum with each position weighted by (scale * gate)^2
    G: np.ndarray  # [rows, label samples, d] float32: sampled row gradients
    G_true: np.ndarray | None  # [rows, d] float32: row gradients at the corpus labels (weights w), if requested
    ex_id: List[int]
    n_positions: int  # positions of the batch (every position of a row carries the adapter, supervised or not)


class CurvaturePass:
    """The model passes of the curvature estimate for one model + rank-1 adapter (see the module docstring)."""

    def __init__(self, model: Any, adapter: Rank1Adapter, max_pack_tokens: int = 4096, max_pack_rows: int = 8):
        if not adapter.module.endswith("mlp.down_proj"):
            raise ValueError(f"the pass differentiates a rank-1 adapter on an MLP down_proj, got {adapter.module}")
        self.model = model
        self.backbone, self.layers = backbone_and_layers(model)
        self.first_upper = adapter.layer
        if not 0 <= self.first_upper < len(self.layers) - 1:
            raise ValueError(f"adapter layer {self.first_upper} must lie below the last of the {len(self.layers)} layers")
        self.device = model.lm_head.weight.device
        self.hidden = int(adapter.B.shape[0])
        self.scale = float(adapter.scale)
        self.max_pack_tokens = int(max_pack_tokens)
        self.max_pack_rows = int(max_pack_rows)
        self.A = torch.tensor(adapter.A, device=self.device, dtype=torch.float32)
        self.B = torch.tensor(adapter.B, device=self.device, dtype=torch.float32)
        self._B = self.B  # what the adapter hook adds right now
        self._gate: torch.Tensor | None = None
        self.layers[self.first_upper].mlp.down_proj.register_forward_hook(self._adapter_hook)

    def _adapter_hook(self, module: Any, inputs: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        """W x + scale * (x . A) * B: the adapter term, added to the down_proj output at every position."""
        gate = inputs[0].float() @ self.A
        self._gate = gate.detach()
        return (out.float() + self.scale * gate.unsqueeze(-1) * self._B).to(out.dtype)

    # ------------------------------------------------------------------------------------------------ passes

    def _scored(self, rows: Sequence[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Supervised positions of a pack in pack order: (row index, position, label, token weight 1 / n of its row)."""
        row_index, position, label, weight = [], [], [], []
        for j, r in enumerate(rows):
            pos, lab = supervised(r)
            row_index += [j] * len(pos)
            position += pos.tolist()
            label += lab.tolist()
            weight += [1.0 / len(pos)] * len(pos)
        as_index = lambda values: torch.tensor(values, device=self.device, dtype=torch.long)
        return as_index(row_index), as_index(position), as_index(label), torch.tensor(weight, device=self.device)

    def _forward(self, rows: Sequence[Dict[str, Any]], B: torch.Tensor):
        """Forward of a right-padded pack with adapter vector B, no graph -> (inputs of every layer above the adapter's
        and of the last norm under "final", the layers' keyword arguments, the gate [rows, T] at the adapter).

        The layers below the adapter do not depend on B. Padding is zero from the adapter's layer on; every layer is
        causal, so it never reaches a real position."""
        dev = self.device
        lengths = [len(r["input_ids"]) for r in rows]
        n_rows, longest = len(rows), max(lengths)
        ids = torch.zeros((n_rows, longest), dtype=torch.long, device=dev)
        real = torch.zeros((n_rows, longest, 1), dtype=torch.float32, device=dev)
        for j, r in enumerate(rows):
            ids[j, : lengths[j]] = torch.as_tensor(r["input_ids"], device=dev)
            real[j, : lengths[j]] = 1.0
        position_ids = torch.arange(longest, device=dev).view(1, 1, -1).expand(3, n_rows, -1)
        inputs: Dict[Any, torch.Tensor] = {}
        with torch.no_grad():
            x = self.backbone.embed_tokens(ids).float()
            cos, sin = self.backbone.rotary_emb(x, position_ids)
            half = cos.shape[-1] // 2
            layer_kw = {
                "freqs_cis": torch.cat((cos[..., :half], sin[..., :half]), dim=-1),
                "attention_mask": None,
                "padding_mask": None,
                "position_ids": position_ids,
            }
            for li in range(self.first_upper):
                x = self.layers[li](x=x, **layer_kw)
            x = x.float() * real
            self._B = B
            try:
                for li in range(self.first_upper, len(self.layers)):
                    inputs[li] = x
                    x = self.layers[li](x=x, **layer_kw)
            finally:
                self._B = self.B
            inputs["final"] = x
        return inputs, layer_kw, self._gate

    def _head_cotangent(
        self,
        final: torch.Tensor,
        row_index: torch.Tensor,
        position: torch.Tensor,
        label: torch.Tensor,
        weight: torch.Tensor,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """d(loss)/d(input of the last norm) [rows, T, d] for one label set. With a generator: labels drawn from the
        model at every supervised position, token weights sqrt(w). Without: the corpus labels, token weights w."""
        cotangent = torch.zeros_like(final)
        for c0 in range(0, len(label), HEAD_CHUNK):
            sl = slice(c0, c0 + HEAD_CHUNK)
            x = final[row_index[sl], position[sl]].detach().requires_grad_(True)
            with torch.enable_grad():
                logits = self.model.lm_head(self.backbone.norm(x)).float()
                if generator is not None:
                    target, w = sample_labels(logits, generator), weight[sl].sqrt()
                else:
                    target, w = label[sl, None], weight[sl]
                loss = ((torch.logsumexp(logits, -1) - logits.gather(1, target)[:, 0]) * w).sum()
                (grad,) = torch.autograd.grad(loss, x)
            cotangent[row_index[sl], position[sl]] = grad.detach()
            del logits, loss, grad, x
        return cotangent

    def _sweep(self, inputs: Dict[Any, torch.Tensor], layer_kw: Dict[str, Any], cotangent: torch.Tensor) -> torch.Tensor:
        """Back-propagate a cotangent on the last norm's input to the output of the adapter's layer: the layers above
        it are recomputed from their saved inputs one at a time, top to bottom (the inputs stay for the next label set)."""
        for li in range(len(self.layers) - 1, self.first_upper, -1):
            x = inputs[li].detach().requires_grad_(True)
            with torch.enable_grad():
                y = self.layers[li](x=x, **layer_kw)
                (grad,) = torch.autograd.grad(y, x, cotangent)
            cotangent = grad.detach()
            del x, y, grad
        return cotangent

    def batch(self, rows: Sequence[Dict[str, Any]], n_samples: int, seed: int, true_labels: bool = False) -> BatchCurvature:
        """Curvature of one batch of model rows; `seed` (the batch's optimizer step) seeds its label draws."""
        dev, d = self.device, self.hidden
        generator = torch.Generator(device=dev)
        generator.manual_seed(batch_seed(seed))
        S = torch.zeros(d, d, device=dev, dtype=torch.float64)
        F_pos = torch.zeros_like(S)
        sampled, true, ex_ids = [], [], []
        n_positions = 0
        label_sets = [("sampled", k) for k in range(n_samples)] + ([("true", 0)] if true_labels else [])
        for pack in length_sorted_packs(list(rows), self.max_pack_tokens, self.max_pack_rows):
            chunk = [rows[i] for i in pack]
            row_index, position, label, weight = self._scored(chunk)
            inputs, layer_kw, gate = self._forward(chunk, self.B)
            final = inputs.pop("final")
            gate = self.scale * gate.float()
            g_sampled = torch.zeros(len(chunk), n_samples, d, device=dev, dtype=torch.float64)
            g_true = torch.zeros(len(chunk), d, device=dev, dtype=torch.float64)
            for kind, k in label_sets:
                cotangent = self._head_cotangent(
                    final, row_index, position, label, weight, generator if kind == "sampled" else None
                )
                delta = self._sweep(inputs, layer_kw, cotangent)  # d(loss)/d(output of the adapter's layer)
                del cotangent
                for j, r in enumerate(chunk):
                    n = len(r["input_ids"])
                    delta_j = delta[j, :n].double()
                    gated = gate[j, :n].double()[:, None] * delta_j
                    if kind == "sampled":
                        S += delta_j.T @ delta_j
                        F_pos += gated.T @ gated
                        g_sampled[j, k] = gated.sum(0)
                        n_positions += n if k == 0 else 0
                    else:
                        g_true[j] = gated.sum(0)
                    del delta_j, gated
                del delta
            sampled.append(g_sampled.float().cpu().numpy())
            if true_labels:
                true.append(g_true.float().cpu().numpy())
            ex_ids += [r["ex_id"] for r in chunk]
            del inputs, final, gate, g_sampled, g_true
        return BatchCurvature(
            S, F_pos, np.concatenate(sampled), np.concatenate(true) if true_labels else None, ex_ids, n_positions
        )

    def loss(self, rows: Sequence[Dict[str, Any]], B: torch.Tensor) -> float:
        """Training loss of a batch at adapter vector B: the sum over rows of the mean NLL of the corpus labels."""
        total = 0.0
        for pack in length_sorted_packs(list(rows), self.max_pack_tokens, self.max_pack_rows):
            chunk = [rows[i] for i in pack]
            row_index, position, label, weight = self._scored(chunk)
            final = self._forward(chunk, B)[0]["final"]
            with torch.no_grad():
                for c0 in range(0, len(label), HEAD_CHUNK):
                    sl = slice(c0, c0 + HEAD_CHUNK)
                    logits = self.model.lm_head(self.backbone.norm(final[row_index[sl], position[sl]])).double()
                    nll = torch.logsumexp(logits, -1) - logits.gather(1, label[sl, None])[:, 0]
                    total += float((nll * weight[sl].double()).sum())
        return total

    def finite_difference(self, rows: Sequence[Dict[str, Any]], gradient: np.ndarray, step: float = CHECK_STEP) -> float:
        """Central difference of the batch loss along the unit vector of `gradient`; equals |gradient| if `gradient`
        is the batch gradient (up to the difference's own error, O(step^2) plus fp32 rounding / step)."""
        unit = torch.tensor(gradient / np.linalg.norm(gradient), device=self.device, dtype=torch.float32)
        return (self.loss(rows, self.B + step * unit) - self.loss(rows, self.B - step * unit)) / (2 * step)


# ---------------------------------------------------------------------------------------------------- batches


def parse_steps(text: str) -> Tuple[int, int]:
    """'A:B' -> (A, B): optimizer steps A..B, both included."""
    try:
        first, last = (int(part) for part in text.split(":"))
    except ValueError:
        raise ValueError(f"--steps must look like A:B, got {text!r}") from None
    if not 1 <= first <= last:
        raise ValueError(f"--steps A:B needs 1 <= A <= B, got {text!r}")
    return first, last


def load_batches(data_order: str, steps: Tuple[int, int], shard: Tuple[int, int] = (0, 1)) -> List[Tuple[int, List[int]]]:
    """[(step, ex_ids of its batch)] for the steps first..last of a trainer's data_order.jsonl, last step first; with a
    shard (K, N) every N-th of them starting at the K-th. A row may be trained on only once in the range."""
    first, last = steps
    order = {int(row["step"]): [int(e) for e in row["ex_ids"]] for row in read_jsonl(data_order)}
    missing = [t for t in range(first, last + 1) if t not in order]
    if missing:
        raise ValueError(f"{data_order} has no step {missing[0]} ({len(missing)} of the steps {first}:{last} are missing)")
    seen: Dict[int, int] = {}
    for t in range(first, last + 1):
        for e in order[t]:
            if e in seen:
                raise ValueError(f"ex_id {e} is in the batches of steps {seen[e]} and {t}: --steps must stay within one epoch")
            seen[e] = t
    k, n = shard
    return [(t, order[t]) for j, t in enumerate(range(last, first - 1, -1)) if j % n == k]


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path (Qwen/Qwen3.8-27B)")
    ap.add_argument("--adapter", required=True, help="rank-1 adapter checkpoint directory: the influence checkpoint")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl) the rank-1 run trained on")
    ap.add_argument("--data-order", required=True, help="data_order.jsonl of the rank-1 run (the ex_ids of every step's batch)")
    ap.add_argument("--steps", required=True, help="A:B, the optimizer steps whose batches are used, e.g. 1:304 for epoch 1")
    ap.add_argument("--out", required=True, help="curvature part file to write (npz)")
    ap.add_argument("--shard", default="0/1", help="K/N: batches K, K+N, ... of the step range (one part file per shard)")
    ap.add_argument("--label-samples", type=int, default=2, help="label draws per row (default 2, as for the post)")
    ap.add_argument("--true-labels", action="store_true", help="also store the row gradients at the corpus labels (G_true)")
    ap.add_argument(
        "--check", action="store_true", help="per batch, compare the summed G_true with a finite difference of the loss"
    )
    ap.add_argument("--check-step", type=float, default=CHECK_STEP, help="length of the finite-difference step of --check")
    ap.add_argument(
        "--plain-gemm", action="store_true", help="torch's fp32 GEMM on an fp32 copy of the model, not the split GEMM"
    )
    ap.add_argument("--max-length", type=int, default=2048, help="rows are cut to this many tokens, as in training")
    ap.add_argument("--max-pack-tokens", type=int, default=4096, help="rows x longest row per pack")
    ap.add_argument("--max-pack-rows", type=int, default=8)
    a = ap.parse_args(argv)
    if a.label_samples < 1:
        ap.error("--label-samples must be at least 1")
    try:
        steps, shard = parse_steps(a.steps), parse_shard(a.shard)
        batches = load_batches(a.data_order, steps, shard)
    except ValueError as e:
        ap.error(str(e))
    exit_on_sigterm()  # a preempted job leaves through the interpreter; nothing is written before the last batch
    by_id = {r["ex_id"]: to_model_row(r, a.max_length) for r in load_corpus(a.corpus)}
    for step, ex_ids in batches:
        unknown = [e for e in ex_ids if e not in by_id]
        if unknown:
            raise SystemExit(f"error: step {step} trains on ex_id {unknown[0]}, which is not in {a.corpus}")
        unsupervised = [e for e in ex_ids if all(label == IGNORE_INDEX for label in by_id[e]["labels"])]
        if unsupervised:
            raise SystemExit(f"error: ex_id {unsupervised[0]} (step {step}) has no supervised token within --max-length")
    adapter = Rank1Adapter.load(a.adapter)
    true_labels = a.true_labels or a.check
    log(
        "curvature",
        f"adapter {adapter.module} (scale {adapter.scale:g}, |B| = {float(np.linalg.norm(adapter.B)):.4g}); {len(batches)} "
        f"batches of the steps {steps[0]}:{steps[1]} (shard {a.shard}), {a.label_samples} label draw(s) per row"
        f"{', corpus-label gradients too' if true_labels else ''}",
    )
    model = load_base_model(a.base_model)
    prepare_model(model, exact_gemm=not a.plain_gemm)
    engine = CurvaturePass(model, adapter, a.max_pack_tokens, a.max_pack_rows)
    S = F_pos = None
    G, G_true, ex_id, step_of = [], [], [], []
    n_positions = 0
    t0 = time.time()
    for step, ex_ids in batches:
        rows = [by_id[e] for e in ex_ids]
        res = engine.batch(rows, a.label_samples, seed=step, true_labels=true_labels)
        S = res.S if S is None else S + res.S
        F_pos = res.F_pos if F_pos is None else F_pos + res.F_pos
        G.append(res.G)
        ex_id += res.ex_id
        step_of += [step] * len(res.ex_id)
        n_positions += res.n_positions
        message = ""
        if true_labels:
            G_true.append(res.G_true)
        if a.check:
            total = res.G_true.astype(np.float64).sum(0)
            norm = float(np.linalg.norm(total))
            fd = engine.finite_difference(rows, total, a.check_step)
            message = f"; |sum of corpus-label row gradients| {norm:.5g} vs finite difference of the batch loss {fd:.5g} (ratio {fd / norm:.4f})"
        log("curvature", f"step {step}: {len(res.ex_id)} rows, {res.n_positions:,} positions{message} ({time.time() - t0:.0f} s)")
    if S is None:
        raise SystemExit("error: this shard has no batch")
    G = np.concatenate(G)
    meta = {
        "kind": "curvature of the training loss at a rank-1 adapter: sampled-label row gradients and delta delta^T sums",
        "base_model": a.base_model,
        "adapter": a.adapter,
        "corpus": a.corpus,
        "data_order": a.data_order,
        "steps": a.steps,
        "shard": a.shard,
        "max_length": a.max_length,
        "gemm": "torch fp32" if a.plain_gemm else "exact split",
    }
    save_npz(
        a.out,
        S=S.cpu().numpy(),
        F_pos=F_pos.cpu().numpy(),
        G=G,
        G_true=np.concatenate(G_true) if true_labels else np.zeros((0, engine.hidden), np.float32),
        ex_id=np.asarray(ex_id, dtype=np.int64),
        step=np.asarray(step_of, dtype=np.int64),
        npos=np.int64(n_positions),
        ns=np.int64(a.label_samples),
        B_T=adapter.B.astype(np.float64),
        meta=json.dumps(meta),
    )
    dt = time.time() - t0
    log(
        "curvature",
        f"{G.shape[0]:,} rows x {G.shape[1]} label draws, {n_positions:,} positions -> {a.out} "
        f"({dt:.0f} s, {dt / len(batches):.1f} s per batch)",
    )


if __name__ == "__main__":
    main()
