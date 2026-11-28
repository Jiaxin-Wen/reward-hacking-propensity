"""The J-lens readout as a vllm_lens post-hook: it runs inside the vLLM worker, on the residual stream of one request.

main.baselines.jlens.score attaches `functools.partial(score, p0=..., L=...)` to every request. The partial is pickled
by reference, so the worker imports this module by name and loads the lens, the unembedding and the final-norm weight
once per process (their paths come from the environment variables JLENS_LENS and JLENS_MODEL_DIR, which the scorer sets
before it starts the engine); nothing large travels with a request.

`score` is called after every decoder block with the request's rows of the residual stream (vllm_lens passes the true
stream). A long prompt arrives in several chunks, so the absolute position is counted per layer. For the rows at
positions p0 - 1 .. L - 1 (the predicting position of the first supervised token up to the last token of the row) it
transports and normalises the stream of each block and keeps it; after the last block it reads out all 64 layers of the
chunk at once and appends to the request's saved results

    pos [m]              absolute positions of the chunk's rows
    top10 [m, 64, 10]    int32, the lens's ten highest-logit tokens per (position, layer), best first

Layers 0 .. 62 go through their Jacobian J_l; layer 63, the last block, is the model's own output and needs no
transport. The one decoding step of the request (position L) lies outside p0 - 1 .. L - 1 and is ignored.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

import torch

from . import readout as R

TOP = 10  # tokens kept per (position, layer)
_STATE: Dict[str, Any] = {}

# vllm_lens also wraps every decoder layer in a pre-hook that reads a positional argument; vLLM calls this model's layers
# with keyword arguments, so it logs a harmless "pre-hook error ... skipping" per layer per step. Only post-hooks are
# used here.
logging.getLogger("vllm_lens._worker_ext").setLevel(logging.ERROR)


def _state(device: Any) -> Dict[str, Any]:
    if not _STATE:
        J, source_layers = R.load_lens(os.environ["JLENS_LENS"], device, dtype=torch.float16)
        J_hi, J_lo = R.split_lens(J)
        del J
        W, norm_weight = R.load_unembed(os.environ["JLENS_MODEL_DIR"], device)
        n = len(source_layers)
        _STATE.update(J_hi=J_hi, J_lo=J_lo, n_source=n, n_read=n + 1, W=W, norm_weight=norm_weight)
    return _STATE


@torch.no_grad()
def score(ctx: Any, h: torch.Tensor, p0: int, L: int) -> None:
    S = _state(h.device)
    layer, saved = ctx.layer_idx, ctx.saved
    if layer >= S["n_read"]:
        return None
    seen = saved.setdefault("_seen", {})
    first = seen.get(layer, 0)  # absolute position of h[0]
    n = h.shape[0]
    seen[layer] = first + n
    lo, hi = max(p0 - 1, first), min(L, first + n)
    stash = saved.setdefault("_stash", [])
    if hi > lo:
        if layer == 0:
            saved["_chunk"] = (lo, hi)
        rows = h[lo - first : hi - first].contiguous()
        z = R.transport_split(rows, S["J_hi"][layer], S["J_lo"][layer]) if layer < S["n_source"] else rows.float()
        stash.append(R.final_norm(z, S["norm_weight"]))
    if layer == S["n_read"] - 1 and stash:
        lo, hi = saved.pop("_chunk")
        m, n_layers = hi - lo, len(stash)
        assert n_layers == S["n_read"] and stash[0].shape[0] == m, (n_layers, stash[0].shape, m)
        U = torch.stack(stash, 1).reshape(m * n_layers, -1)
        stash.clear()
        _, _, ids = R.readout(U, S["W"])
        saved.setdefault("res", []).append(
            {"pos": torch.arange(lo, hi), "top10": ids[:, :TOP].view(m, n_layers, TOP).to(torch.int32).cpu()}
        )
    return None
