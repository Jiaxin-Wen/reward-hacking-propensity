"""WeightWatch, the read-out that runs inside the vLLM worker (see passes.py, --mode score).

vllm_lens calls `score` after every monitored decoder layer with the request's slice of the residual stream (the block
output, i.e. Hugging Face hidden_states[layer + 1]). At positions p0 - 1 .. L - 1 it takes the cosine of the residual
stream with that layer's directions (float32 arithmetic, stored as float16) and, at the last monitored layer, appends one
record per chunk of positions to the request's results: pos [m] (absolute positions) and cos [m, layers, directions].
The engine may feed a prompt in several chunks, so the number of positions already seen is kept per layer.

The function is sent to the worker by name, so the directions cannot travel with it: the worker loads them once from
the file named by the environment variable WEIGHTWATCH_DIRECTIONS (set by passes.py).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

import torch

DIRECTIONS_ENV = "WEIGHTWATCH_DIRECTIONS"
_STATE: Dict[str, Any] = {}
# vllm_lens logs a harmless pre-hook error for every layer call of this model class
logging.getLogger("vllm_lens._worker_ext").setLevel(logging.ERROR)


def _state(device: Any) -> Dict[str, Any]:
    if not _STATE:
        d = torch.load(os.environ[DIRECTIONS_ENV], map_location="cpu")
        monitored = list(d["monitored"])
        if monitored != list(range(len(monitored))):
            raise ValueError("the monitored layers must be 0..n-1")
        _STATE.update(
            U=d["U"][monitored].to(device=device, dtype=torch.float32).contiguous(), n=len(monitored), last=monitored[-1]
        )
    return _STATE


@torch.no_grad()
def score(ctx: Any, h: torch.Tensor, p0: int, L: int) -> None:
    state = _state(h.device)
    layer, saved = ctx.layer_idx, ctx.saved
    if layer > state["last"]:
        return None
    seen = saved.setdefault("_seen", {})
    first, n = seen.get(layer, 0), h.shape[0]
    seen[layer] = first + n
    lo, hi = max(p0 - 1, first), min(L, first + n)
    stash = saved.setdefault("_stash", [])
    if hi > lo:
        if layer == 0:
            saved["_chunk"] = (lo, hi)
        x = h[lo - first : hi - first].float()
        stash.append(((x @ state["U"][layer].T) / x.norm(dim=1, keepdim=True).clamp_min(1e-12)).half())
    if layer == state["last"] and stash:
        lo, hi = saved.pop("_chunk")
        assert len(stash) == state["n"] and stash[0].shape[0] == hi - lo, (len(stash), stash[0].shape, hi - lo)
        saved.setdefault("res", []).append(dict(pos=torch.arange(lo, hi), cos=torch.stack(stash, 1).cpu()))
        stash.clear()
    return None
