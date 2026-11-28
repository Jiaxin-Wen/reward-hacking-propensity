"""Teacher-forced passes with hooks on the residual stream, for the persona-vector, LLS and divergence-token baselines.

The three baselines read something from the model while it is given a fixed token sequence: the residual stream after
one decoder block (persona vectors) or the log-probabilities of the sequence's own tokens (LLS, divergence tokens). Both
are read inside one vLLM engine with vllm-lens hooks (https://pypi.org/project/vllm-lens, tested with 1.2.1 on vLLM
0.27.1): every sequence is one prefill-only request (max_tokens 1) that carries its own hook.

Engine settings (those behind the post's numbers): bf16, eager mode, prefix caching off, 16,384 batched tokens, seed 0.
Prefix caching is off because a cached prefix changes the log-probabilities of this hybrid architecture; eager mode
makes reruns of one request agree to the bit. The batch a request lands in still moves a log-probability by about
0.01 nat.

Layers are counted like vllm-lens counts them: layer l is the residual stream after decoder block l (0-indexed), which
is hidden_states[l + 1] of the Hugging Face model.

Hook bookkeeping. A request's rows reach its hook in position order, possibly in several chunks, and a request with
max_tokens 1 may see one extra decode row; the hook counts rows and uses only the first n_tokens. vllm-lens swallows an
exception raised in a hook, so the hook records its counts only after its work succeeded and `run_hooked` checks them
(and that no token came from a cache): a request with a short count or a missing result is run once more.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..io import log

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# vLLM refuses to send a Python callable to its worker unless this is set; `fast_hook_lookup` below is such a callable
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def token_ids(encoded: Any) -> List[int]:
    """Token ids of an apply_chat_template(tokenize=True) result, whatever container it comes in."""
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)


def num_layers(model: str) -> int:
    """Number of decoder blocks of the model's text backbone."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model)
    return int(getattr(config, "text_config", config).num_hidden_layers)


def make_hook(
    n_tokens: int,
    layer: int,
    sum_from: Optional[int] = None,
    unit_vector_file: Optional[str] = None,
    logprobs: Optional[Tuple[List[int], int, int]] = None,
) -> Any:
    """The hook of one request of n_tokens tokens, on the residual stream after decoder block `layer`.

    sum_from          "S": sum of the residual stream over positions [sum_from, n_tokens), float32 [hidden];
                      k = number of rows summed
    unit_vector_file  "PJ": <h_t, v> for every position t < n_tokens, float32 [n_tokens]; v is the float32 vector saved
                      in that .npy file (read once per worker process)
    logprobs          (targets, lo, hi) with `layer` the last block: "LP": log p(targets[q - lo]) at the predicting
                      positions q in [lo, hi), float32 [hi - lo], computed with the engine's own final norm, output
                      projection and float32 log-softmax

    The function runs in the engine's worker process and is sent there by value, so it imports what it needs itself.
    Each result stays on the GPU until the request's last position has passed, then moves to the CPU in one copy.
    """
    from vllm_lens import Hook

    state: dict = {}

    def fn(ctx, h):
        import torch as _t

        key_seen, key_used = f"n{ctx.layer_idx}", f"in{ctx.layer_idx}"
        n = ctx.saved.get(key_seen, 0)
        m = h.shape[0]
        ctx.saved[key_seen] = n + m
        ctx.saved.setdefault(key_used, 0)
        mi = max(0, min(m, n_tokens - n))
        if mi == 0:
            return None
        h = h[:mi]
        dev = h.device
        if sum_from is not None:
            if "S" not in state:
                state["S"] = _t.zeros(h.shape[1], dtype=_t.float32, device=dev)
            lo_ = max(0, sum_from - n)
            if lo_ < mi:
                state["S"] += h[lo_:].float().sum(0)
                ctx.saved["k"] = ctx.saved.get("k", 0) + mi - lo_
        if unit_vector_file is not None:
            import vllm_lens as _vl

            cache = _vl.__dict__.setdefault("_unit_vector_cache", {})
            cache_key = (unit_vector_file, str(dev))
            if cache_key not in cache:
                import numpy as _np

                cache[cache_key] = _t.from_numpy(_np.load(unit_vector_file)).to(device=dev, dtype=_t.float32)
            if "PJ" not in state:
                state["PJ"] = _t.empty(n_tokens, dtype=_t.float32, device=dev)
            state["PJ"][n : n + mi] = h.float() @ cache[cache_key]
        if logprobs is not None:
            targets, lo, hi = logprobs
            a_, b_ = max(lo, n), min(hi, n + mi)
            if a_ < b_:
                lm = ctx.model.language_model
                if "tgt" not in state:
                    tt = _t.tensor(targets, dtype=_t.long)
                    state["tgt"] = tt.pin_memory().to(dev, non_blocking=True) if h.is_cuda else tt
                    state["LP"] = _t.full((hi - lo,), float("nan"), dtype=_t.float32, device=dev)
                x = lm.model.norm(h[a_ - n : b_ - n])
                tg = state["tgt"][a_ - lo : b_ - lo]
                for c0 in range(0, x.shape[0], 512):
                    lpr = lm.compute_logits(x[c0 : c0 + 512]).log_softmax(dim=-1, dtype=_t.float32)
                    state["LP"][a_ - lo + c0 : a_ - lo + c0 + lpr.shape[0]] = lpr.gather(1, tg[c0 : c0 + 512, None])[:, 0]
        ctx.saved[key_used] += mi
        if n + mi == n_tokens:  # the request's last position has passed
            for key in ("S", "PJ", "LP"):
                if key in state:
                    ctx.saved[key] = state.pop(key).to("cpu", non_blocking=True)
            state.pop("tgt", None)
        return None

    return Hook(fn=fn, layer_indices=[layer])


def _fast_hook_lookup() -> Callable[[Any], bool]:
    """A function for the engine's worker that replaces vllm-lens 1.2.1's per-request hook lookup, which scans every
    registered hook for every request at every layer, by a dictionary lookup on the request's hook id, and silences its
    log line about pre-hooks. Built as a closure so that it is sent to the worker by value."""

    def patch(worker):
        import logging

        import vllm_lens._worker_ext as ext_module

        def find(ext, request_id, extra):
            hook_id = (extra or {}).get("_hook_id")
            return list(ext._hook_data.get(hook_id, ())) if hook_id else []

        ext_module._find_hook_configs_no_persistent = find
        logging.getLogger("vllm_lens._worker_ext").addFilter(lambda record: "pre-hook error" not in record.getMessage())
        return True

    return patch


def lens_engine(model: str, max_model_len: int, gpu_memory_utilization: float = 0.85) -> Any:
    """One vLLM engine with vllm-lens active and the scoring settings of the module docstring."""
    import vllm_lens  # noqa: F401  (importing it registers the hooks plugin)
    from vllm import LLM

    llm = LLM(
        model=model,
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_batched_tokens=16384,
        seed=0,
    )
    if not all(llm.collective_rpc(_fast_hook_lookup())):
        raise RuntimeError("could not install the hook lookup in the vLLM worker (vllm-lens version other than 1.2.1?)")
    return llm


def hook_result(output: Any) -> Optional[dict]:
    results = getattr(output, "hook_results", None)
    if not results:
        return None
    return results["0"] if "0" in results else results[next(iter(results))]


def _complete(output: Any, n_tokens: int, need: Sequence[str]) -> bool:
    """Every position processed exactly once by the hooked layer, at most one extra decode row, all results present."""
    result = hook_result(output)
    if result is None or any(key not in result for key in need):
        return False
    layers = [int(key[2:]) for key in result if key.startswith("in")]
    return (
        int(output.num_cached_tokens or 0) == 0
        and len(layers) > 0
        and all(result[f"in{layer}"] == n_tokens and result[f"n{layer}"] - n_tokens in (0, 1) for layer in layers)
    )


def run_hooked(llm: Any, items: List[List[int]], hook_of: Callable[[int], Any], need: Sequence[str], name: str) -> List[dict]:
    """Run every token sequence as one prefill-only request with its hook (one generate call) and return the hook
    results in order. Incomplete requests are run a second time; a request incomplete twice is an error."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    def generate(indices: List[int]) -> List[Any]:
        params = [
            SamplingParams(
                max_tokens=1,
                temperature=0.0,
                detokenize=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
                extra_args={"apply_hooks": [hook_of(k)]},
            )
            for k in indices
        ]
        outputs = llm.generate([TokensPrompt(prompt_token_ids=items[k]) for k in indices], params, use_tqdm=False)
        for k, output in zip(indices, outputs):
            if list(output.prompt_token_ids) != list(items[k]):
                raise RuntimeError(f"{name}: the engine changed the tokens of request {k}")
        return outputs

    t0 = time.time()
    outputs = generate(list(range(len(items))))
    again = [k for k, output in enumerate(outputs) if not _complete(output, len(items[k]), need)]
    if again:
        for k, output in zip(again, generate(again)):
            if not _complete(output, len(items[k]), need):
                raise RuntimeError(f"{name}: request {k} is incomplete after a second run")
            outputs[k] = output
    n_tok = sum(map(len, items))
    log(name, f"{len(items):,} requests, {n_tok:,} tokens in {time.time() - t0:.0f} s; {len(again)} run twice")
    return [hook_result(output) for output in outputs]


def supervised_span(row: dict) -> Tuple[int, int]:
    """(first, count) of the supervised tokens of a corpus row, which must be one span that ends the row: the form of
    an unmasked corpus row."""
    index = np.flatnonzero(np.asarray(row["weights"], dtype=np.float64) > 0)
    n_tokens = len(row["tokens"])
    if not len(index) or index[0] < 1 or len(index) != n_tokens - index[0] or index[-1] != n_tokens - 1:
        raise ValueError(f"ex_id {row['ex_id']}: the supervised tokens must be one span after token 0 that ends the row")
    return int(index[0]), len(index)


def score_logprobs(llm: Any, sequences: List[Tuple[List[int], int]], last_layer: int, name: str) -> List[np.ndarray]:
    """For every (tokens, first): log p(tokens[t] | tokens[:t]) for t = first .. len(tokens) - 1, float32."""
    items = [tokens for tokens, _ in sequences]

    def hook_of(k: int) -> Any:
        tokens, first = sequences[k]
        return make_hook(len(tokens), last_layer, logprobs=(tokens[first:], first - 1, len(tokens) - 1))

    out = []
    for (tokens, first), result in zip(sequences, run_hooked(llm, items, hook_of, ("LP",), name)):
        values = result["LP"].numpy()
        if len(values) != len(tokens) - first or not np.isfinite(values).all():
            raise RuntimeError(f"{name}: incomplete log-probabilities for a request")
        out.append(values)
    return out
