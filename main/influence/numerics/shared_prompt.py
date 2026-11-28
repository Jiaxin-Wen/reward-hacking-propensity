"""The model passes of the target gradient for Qwen3.8-27B with a rank-1 adapter on one MLP down_proj.

All rollouts of a history share its prompt, and the adapter vector B acts at EVERY position of its layer (layer L = 24),
so a rollout's log-probability depends on B through its own positions and through the prompt's states in layers L..63
(attention keys / values, gated-delta-rule state, convolution tail). The passes are organised around that:

    encode_prompt     the prompt runs through the model ONCE per history. Layers 0..L-1 never see B: their state is
                      recorded once and every rollout continues from it. Layers L..63 run over the prompt minus its last
                      token and record, per layer, the layer input and the state a continuation needs (the "cache").
    rollout_pack      a pack of rollouts runs only its own segment [last prompt token, rollout tokens but the last]
                      against those caches: a forward pass that keeps every layer input, the kept-set output layer,
                      then a backward pass that recomputes one layer at a time, top to bottom. Returns d(loss)/dB from
                      the segment positions and the cotangents the pack leaves on each layer's cache.
    prompt_backward   per direction, the cache cotangents (summed over rollouts with the estimator's coefficients by the
                      caller) go back through the prompt once: d(loss)/dB from the prompt positions.

loss = -sum_t w_t log q_t, so the caller negates. The sum of the two parts equals the gradient of a pass over the whole
row [prompt; rollout] for every rollout, up to fp32 summation order, at a small fraction of its cost.

Precision:

    layers 0..43     exact fp32: every GEMM as three exact bf16 products (gemm.mm_exact), weights kept in bf16 storage
    layers 44..63,   fp32 storage, TF32 GEMMs
    last norm, output layer
    rotary table     always exact fp32 (TF32 would round a position like 19000 to a multiple of 16)
    delta rule       the fla kernels with 6-pass bf16 dot products on fp32 inputs (fp32 accuracy on tensor cores)
    attention        fp32 memory-efficient kernel; in rollout passes its backward is FlashAttention-2 on fp16 operands
    pack backward    every GEMM one fp16 product, each layer's cotangent scaled by an exact power of two; the forward
                     of the attention (reused from the pack's forward pass) and of the MLP down_proj (never read) is
                     skipped

One instance takes over the process: it changes the model's storage dtypes in place, routes
torch.nn.functional.linear / scaled_dot_product_attention through this package, and sets torch's matmul precision
switches from layer hooks.
"""

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ...model import Rank1Adapter, backbone_and_layers
from . import attention, gemm
from .kept_set import kept_set_chunk
from .pow2 import pow2_from_max

EXACT_BELOW = 44  # layers below this index run exact fp32 GEMMs, the others TF32
HEAD_CHUNK = 2048  # scored positions per output-layer chunk
COTANGENT_EXPONENT = 7  # a pack's backward scales each layer's cotangent so that its largest entry lies in [64, 128)
DOT_PRECISION = "bf16x6"  # dot products of the gated-delta-rule kernels on fp32 inputs


def configure_kernel_precision() -> None:
    """Dot precision of the Triton gated-delta-rule kernels. Call before the first kernel of the process compiles.

    Triton reads the fp32 dot precision when a kernel compiles and does not include it in its cache key, so the kernels
    compiled here must not share a cache directory with a program that uses another precision: the directory gets a
    suffix. The triangular solve of the kernels has its own constant, set to the same precision."""
    os.environ["TRITON_F32_DEFAULT"] = DOT_PRECISION
    default_dir = os.path.join(os.environ.get("TRITON_HOME", os.path.expanduser("~")), ".triton", "cache")
    cache_dir = os.environ.get("TRITON_CACHE_DIR") or default_dir
    if not cache_dir.endswith("_" + DOT_PRECISION):
        os.environ["TRITON_CACHE_DIR"] = cache_dir + "_" + DOT_PRECISION
    import triton.language as tl
    from fla.ops.gated_delta_rule import chunk_fwd

    chunk_fwd.SOLVE_TRIL_DOT_PRECISION = tl.constexpr(DOT_PRECISION)


def delta_rule_kernel() -> Callable:
    """The chunked gated-delta-rule kernel (forward and backward) of the flash-linear-attention package."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule


@dataclass
class Rollout:
    """One sampled continuation of a history, as the passes need it."""

    token_ids: np.ndarray  # [n] the sampled tokens (every one of them is scored)
    sampler_logprob: np.ndarray  # [n] float32, log-probability of each sampled token under the sampler
    kept_ids: np.ndarray  # [m] token ids of the sampler's kept sets, concatenated over the n tokens
    kept_offsets: np.ndarray  # [n + 1] the kept set of token t is kept_ids[kept_offsets[t]: kept_offsets[t + 1]]


@dataclass
class PromptState:
    """What `encode_prompt` leaves for the rollout passes and the prompt backward of one history."""

    n_tokens: int  # P, the prompt length
    last_input: torch.Tensor  # [1, hidden] input of layer L at the last prompt position
    layer_inputs: dict[int, torch.Tensor]  # layer -> its input over positions 0..P-2 (host if offloaded)
    freqs: torch.Tensor  # rotary table of positions 0..P-2
    position_ids: torch.Tensor
    cache: dict[int, tuple[torch.Tensor, ...]]  # layer -> (K, V) or (delta-rule state, convolution tail), detached


@dataclass
class PackResult:
    grad_B: torch.Tensor  # [hidden] d(loss)/dB from the pack's own positions (summed over it)
    cache_grads: dict[int, tuple[torch.Tensor, ...]]  # layer -> d(loss)/d(cache), summed over the pack
    log_q: list[np.ndarray]  # per rollout: log q of every token
    weight: list[np.ndarray]  # per rollout: importance weight of every token
    n_forced: list[int]  # per rollout: sampled tokens missing from their recorded kept set


class PromptCache:
    """Per-layer state of the shared prompt, and which role each group of layers is playing right now.

    mode "record": a layer stores what a continuation needs; "extend": it continues from what was stored."""

    def __init__(self, first_upper: int, attention_layers: Sequence[int]):
        self.first_upper = first_upper
        self.attention_layers = set(attention_layers)
        self.lower_mode: str | None = None  # layers below the adapter's
        self.upper_mode: str | None = None  # the adapter's layer and above
        self.attention_layer: int | None = None  # the attention layer whose forward is running
        self.attention_phase: str | None = None  # "forward": keep outputs; "backward": return them (rollout passes)
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.state: dict[int, torch.Tensor] = {}
        self.conv_tail: dict[int, torch.Tensor] = {}
        self.kept: dict[int, attention.KeptForward] = {}

    def mode(self, layer: int) -> str | None:
        return self.lower_mode if layer < self.first_upper else self.upper_mode

    def get(self, layer: int) -> tuple[torch.Tensor, ...]:
        if layer in self.attention_layers:
            return tuple(self.kv[layer])
        return (self.state[layer], self.conv_tail[layer])

    def put(self, layer: int, tensors: Sequence[torch.Tensor]) -> None:
        if layer in self.attention_layers:
            self.kv[layer] = tuple(tensors)
        else:
            self.state[layer], self.conv_tail[layer] = tensors

    def drop(self, layer: int) -> None:
        self.kv.pop(layer, None)
        self.state.pop(layer, None)
        self.conv_tail.pop(layer, None)

    def clear(self) -> None:
        self.kv, self.state, self.conv_tail = {}, {}, {}


class SharedPromptGradient:
    """Prompt pass, rollout passes and prompt backward for one model + adapter (see the module docstring)."""

    def __init__(self, model: Any, adapter: Rank1Adapter, temperature: float, pad_token_id: int, offload_tokens: int = 16000):
        """temperature: the sampler's. pad_token_id: fills the short rows of a pack below the adapter's layer (every
        layer is causal, so padding never reaches a real position). offload_tokens: a prompt (or a rollout segment)
        longer than this keeps its saved layer inputs in host memory instead of on the GPU."""
        if not adapter.module.endswith("mlp.down_proj"):
            raise ValueError(f"the passes differentiate a rank-1 adapter on an MLP down_proj, got {adapter.module}")
        self.model = model
        self.backbone, self.layers = backbone_and_layers(model)
        self.first_upper = adapter.layer
        self.upper = range(self.first_upper, len(self.layers))
        self.device = model.lm_head.weight.device
        self.hidden = int(adapter.B.shape[0])
        self.temperature = float(temperature)
        self.pad_token_id = int(pad_token_id)
        self.offload_tokens = int(offload_tokens)
        self.scale = float(adapter.scale)
        self.A = torch.tensor(adapter.A, device=self.device)
        self.B = torch.tensor(adapter.B.astype(np.float64), device=self.device, dtype=torch.float32)
        self._B = self.B  # what the adapter hook adds right now: self.B, or a leaf in a backward
        self._skip_down_proj = False
        layer_types = [getattr(layer, "layer_type", "") for layer in self.layers]
        unknown = sorted(set(layer_types) - {"full_attention", "linear_attention"})
        if unknown:
            raise ValueError(f"unexpected layer types {unknown}")
        self.cache = PromptCache(self.first_upper, [li for li, t in enumerate(layer_types) if t == "full_attention"])
        configure_kernel_precision()
        self._set_storage()
        self._install()

    # ------------------------------------------------------------------------------------------------- setup

    def _set_storage(self) -> None:
        """Storage dtypes. The checkpoint is bf16, so every cast to fp32 is exact.

        From the adapter's layer on everything is fp32, except the Linear weights of the exact layers: they stay bf16,
        which is what the exact GEMM takes (no fp32 copy of them: about 14 GiB less). Below the adapter's layer the
        Linear weights stay bf16 too, and only the small parameters (norms, convolution, delta-rule gates) become
        fp32."""
        linear = torch.nn.Linear
        for li, layer in enumerate(self.layers):
            if li >= self.first_upper:
                layer.float()
                if li < EXACT_BELOW:
                    for module in layer.modules():
                        if isinstance(module, linear):
                            module.weight.data = module.weight.data.to(torch.bfloat16)
            else:
                for module in layer.modules():
                    if not isinstance(module, linear):
                        for p in module.parameters(recurse=False):
                            p.data = p.data.float()
        self.backbone.norm.float()
        self.model.lm_head.float()
        self.backbone.embed_tokens.float()

    def _install(self) -> None:
        cache = self.cache
        # fp32 attention through the memory-efficient kernel (it does not materialise the [heads, L, L] scores)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cudnn.allow_tf32 = True
        gemm.enable(True)
        self._original_sdpa = torch.nn.functional.scaled_dot_product_attention
        torch.nn.functional.scaled_dot_product_attention = self._attention
        for li, layer in enumerate(self.layers):
            # a layer's backward runs right after its recompute, so the switch set here also governs its backward
            layer.register_forward_pre_hook(lambda *_, exact=li < EXACT_BELOW: gemm.set_matmul_exact(exact))
            if li in cache.attention_layers:
                layer.self_attn.register_forward_pre_hook(lambda *_, li=li: setattr(cache, "attention_layer", li))
                layer.self_attn.register_forward_hook(lambda *_: setattr(cache, "attention_layer", None))
            else:
                layer.linear_attn.chunk_gated_delta_rule = self._delta_rule(li)
                layer.linear_attn.causal_conv1d_fn = self._causal_conv(li)
        self.backbone.norm.register_forward_pre_hook(lambda *_: gemm.set_matmul_exact(False))
        for li in self.upper:
            down_proj = self.layers[li].mlp.down_proj
            if not isinstance(down_proj, torch.nn.Linear) or down_proj.bias is not None:
                raise ValueError(f"layer {li}: expected a bias-free Linear as mlp.down_proj")
            down_proj.forward = self._down_proj_forward(down_proj)
        self.layers[self.first_upper].mlp.down_proj.register_forward_hook(self._adapter_hook)

    def _adapter_hook(self, module: Any, inputs: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        """W x + scale * (x . A) * B: the adapter term, added to the down_proj output at every position."""
        gate = inputs[0].float() @ self.A
        return (out.float() + self.scale * gate.unsqueeze(-1) * self._B).to(out.dtype)

    def _down_proj_forward(self, module: Any) -> Callable:
        original = module.forward

        def forward(x: torch.Tensor) -> torch.Tensor:
            if self._skip_down_proj and torch.is_grad_enabled():
                return gemm.GradOnlyLinear.apply(x, module.weight)
            return original(x)

        return forward

    # ------------------------------------------------------------- the layers that carry the prompt's state

    def _attention(self, q, k, v, *args, enable_gqa=False, **kw):
        """Replacement of torch.nn.functional.scaled_dot_product_attention (q [B, H, S, d]; k, v [B, Hkv, S, d]).

        record: remember the prompt's K / V. extend: attend to [prompt K / V; own K / V]; the prompt's K / V are shared
        by every row of the pack, so their gradient sums over it. Grouped keys / values are expanded to the query heads
        explicitly, so the fp32 memory-efficient kernel is used."""
        cache = self.cache
        li = cache.attention_layer
        mode = None if li is None else cache.mode(li)
        if mode == "record":
            cache.kv[li] = (k, v)
        elif mode == "extend":
            if args or kw.get("attn_mask") is not None:
                raise RuntimeError("unexpected attention call pattern")
            k_prompt, v_prompt = cache.kv[li]
            if k.shape[0] != k_prompt.shape[0]:
                k_prompt = k_prompt.expand(k.shape[0], *k_prompt.shape[1:])
                v_prompt = v_prompt.expand(v.shape[0], *v_prompt.shape[1:])
            k = torch.cat([k_prompt, k], -2)
            v = torch.cat([v_prompt, v], -2)
        if enable_gqa and q.dtype == torch.float32 and k.shape[-3] != q.shape[-3]:
            groups = q.shape[-3] // k.shape[-3]
            k = k.repeat_interleave(groups, dim=-3)
            v = v.repeat_interleave(groups, dim=-3)
            enable_gqa = False
        if mode != "extend":
            return self._original_sdpa(q, k, v, *args, enable_gqa=enable_gqa, **kw)
        if q.dtype != torch.float32 or kw.get("dropout_p", 0.0) != 0.0:
            raise RuntimeError("extend-mode attention expects fp32 inputs and no dropout")
        scale = kw.get("scale")
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        upper = li >= self.first_upper
        if upper and cache.attention_phase == "backward":
            return attention.ReusedAttention.apply(qt, kt, vt, cache.kept.pop(li), scale).transpose(1, 2)
        keep = upper and cache.attention_phase == "forward"
        result = attention.prompt_causal_forward(qt, kt, vt, scale, need_lse=keep)
        if keep:
            cache.kept[li] = result
        return result.out.transpose(1, 2)

    def _delta_rule(self, li: int) -> Callable:
        """The gated delta rule of layer li: record its final state over the prompt, or start from that state."""
        cache = self.cache

        def run(q, k, v, g=None, beta=None, initial_state=None, output_final_state=False, **kw):
            kernel = delta_rule_kernel()
            mode = cache.mode(li)
            if mode == "record":
                out, state = kernel(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, **kw)
                cache.state[li] = state
                return out, (state if output_final_state else None)
            if mode == "extend":
                state = cache.state[li]
                if state.shape[0] != q.shape[0]:  # every row of the pack starts from the shared prompt state
                    state = state.expand(q.shape[0], *state.shape[1:]).contiguous()
                return kernel(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=output_final_state, **kw)
            return kernel(q, k, v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state, **kw)

        return run

    def _causal_conv(self, li: int) -> Callable:
        """The causal depthwise convolution (+ activation) of layer li: record the last kernel - 1 input columns of
        the prompt, or prepend them to a continuation."""
        cache = self.cache

        def conv(x, weight, bias, activation):
            width = weight.shape[-1]
            y = torch.nn.functional.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=x.shape[1])
            y = y[..., : x.shape[-1]]
            return torch.nn.functional.silu(y) if activation in ("silu", "swish") else y

        def run(x, weight, bias=None, activation=None, seq_idx=None):
            if seq_idx is not None:
                raise RuntimeError("packed sequences are not supported")
            width = weight.shape[-1]
            mode = cache.mode(li)
            if mode == "record":
                cache.conv_tail[li] = x[..., -(width - 1) :].clone()
            elif mode == "extend":
                tail = cache.conv_tail[li]
                if tail.shape[0] != x.shape[0]:
                    tail = tail.expand(x.shape[0], *tail.shape[1:])
                return conv(torch.cat([tail, x], -1), weight, bias, activation)[..., width - 1 :]
            return conv(x, weight, bias, activation)

        return run

    # ------------------------------------------------------------------------------------------------ passes

    def _rotary(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """The rotary table for position_ids [3, B, S], always with exact fp32 matmuls: the angles are
        inv_freq @ position, and TF32 would round a position like 19000 to a multiple of 16."""
        tf32 = torch.backends.cuda.matmul.allow_tf32
        precision = torch.get_float32_matmul_precision()
        gemm.set_matmul_exact(True)
        try:
            cos, sin = self.backbone.rotary_emb(x, position_ids)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.set_float32_matmul_precision(precision)
        half = cos.shape[-1] // 2
        return torch.cat((cos[..., :half], sin[..., :half]), dim=-1)

    def _lower_layers(self, ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Embedding and the layers below the adapter's for token ids [B, S] at positions [B, S]: the fp32 input of the
        adapter's layer. These layers do not depend on B."""
        with torch.no_grad():
            x = self.backbone.embed_tokens(ids)
            position_ids = positions[None, ...].expand(3, positions.shape[0], -1)
            freqs = self._rotary(x, position_ids)
            for li in range(self.first_upper):
                x = self.layers[li](x=x, freqs_cis=freqs, attention_mask=None, padding_mask=None, position_ids=position_ids)
        return x.detach().float()

    def encode_prompt(self, prompt_ids: Sequence[int]) -> PromptState:
        """Run the prompt once: lower layers over all P tokens, upper layers over the first P - 1 (no graph)."""
        cache, dev = self.cache, self.device
        n_prompt = len(prompt_ids)
        if n_prompt < 8:
            raise ValueError(f"a prompt of {n_prompt} tokens is too short for the layers' recorded state")
        cache.clear()
        ids = torch.as_tensor(np.asarray(prompt_ids, dtype=np.int64), device=dev)[None]
        cache.lower_mode = "record"
        try:
            x = self._lower_layers(ids, torch.arange(0, n_prompt, device=dev)[None])[0]
        finally:
            cache.lower_mode = None
        n_shared = n_prompt - 1
        position_ids = torch.arange(n_shared, device=dev).view(1, 1, -1).expand(3, 1, -1)
        h = x[:n_shared][None].to(torch.float32)
        freqs = self._rotary(h, position_ids)
        offload = bool(self.offload_tokens) and n_shared > self.offload_tokens
        layer_inputs: dict[int, torch.Tensor] = {}
        self._B = self.B
        cache.upper_mode = "record"
        try:
            with torch.no_grad():
                for li in self.upper:
                    layer_inputs[li] = h.to("cpu") if offload else h
                    h = self.layers[li](x=h, freqs_cis=freqs, attention_mask=None, padding_mask=None, position_ids=position_ids)
        finally:
            cache.upper_mode = None
        missing = [li for li in self.upper if li in cache.attention_layers and li not in cache.kv]
        if missing:
            raise RuntimeError(
                f"attention layers {missing} did not call torch's scaled_dot_product_attention: "
                "the passes need the model's 'sdpa' attention backend"
            )
        upper_cache = {li: tuple(t.detach() for t in cache.get(li)) for li in self.upper}
        return PromptState(n_prompt, x[n_shared:].clone(), layer_inputs, freqs, position_ids, upper_cache)

    def _lower_extend(self, prompt: PromptState, rollouts: Sequence[Rollout]) -> list[torch.Tensor]:
        """Per rollout the inputs of the adapter's layer from the last prompt token on: one batched pass of the pack's
        own tokens (all but the last of each rollout) through the lower layers, continuing from the prompt's state."""
        cache, dev = self.cache, self.device
        own = [np.asarray(r.token_ids[:-1], dtype=np.int64) for r in rollouts]
        longest = max(len(t) for t in own)
        out = None
        if longest:
            ids = torch.full((len(own), longest), self.pad_token_id, dtype=torch.long, device=dev)
            for j, t in enumerate(own):
                ids[j, : len(t)] = torch.as_tensor(t, device=dev)
            start = prompt.n_tokens
            positions = torch.arange(start, start + longest, device=dev)[None].expand(len(own), -1)
            cache.lower_mode = "extend"
            try:
                out = self._lower_layers(ids, positions)
            finally:
                cache.lower_mode = None
        return [
            prompt.last_input if not len(t) else torch.cat([prompt.last_input, out[j, : len(t)]], 0) for j, t in enumerate(own)
        ]

    def rollout_pack(self, prompt: PromptState, rollouts: Sequence[Rollout]) -> PackResult:
        """Forward and backward of a pack of rollouts of one history against the prompt's caches."""
        cache = self.cache
        segments = self._lower_extend(prompt, rollouts)
        for li in self.upper:
            cache.put(li, prompt.cache[li])
        cache.upper_mode = "extend"
        try:
            cache.attention_phase = "forward"
            cotangent, inputs, layer_kw, diagnostics = self._pack_forward(prompt, segments, rollouts)
            cache.attention_phase = "backward"
            grad_B, cache_grads = self._pack_backward(prompt, cotangent, inputs, layer_kw)
            if cache.kept:
                raise RuntimeError(f"attention outputs of layers {sorted(cache.kept)} were not used by the backward")
        finally:
            cache.attention_phase = None
            cache.kept.clear()
            cache.upper_mode = None
            for li in self.upper:
                cache.put(li, prompt.cache[li])
        return PackResult(grad_B, cache_grads, *diagnostics)

    def _pack_forward(self, prompt: PromptState, segments: list[torch.Tensor], rollouts: Sequence[Rollout]):
        """Forward pass of a pack (no graph): the upper layers over the pack's segments, keeping every layer input, then
        the kept-set output layer -> d(loss)/d(final hidden state), the saved inputs, and the per-token diagnostics."""
        dev = self.device
        n_rows = len(segments)
        lengths = [seg.shape[0] for seg in segments]
        longest = max(lengths)
        offload = bool(self.offload_tokens) and longest > self.offload_tokens
        x = torch.zeros(n_rows, longest, self.hidden, device=dev, dtype=torch.float32)
        for j, seg in enumerate(segments):
            x[j, : seg.shape[0]] = seg
        first_position = prompt.n_tokens - 1
        position_ids = torch.arange(first_position, first_position + longest, device=dev).view(1, 1, -1)
        position_ids = position_ids.expand(3, n_rows, -1)
        layer_kw = {
            "freqs_cis": self._rotary(x, position_ids),
            "attention_mask": None,
            "padding_mask": None,
            "position_ids": position_ids,
        }
        # scored positions in pack order (row after row), and the kept sets as (scored position, token id) pairs
        row_index = torch.as_tensor(np.repeat(np.arange(n_rows), lengths), device=dev)
        position = torch.as_tensor(np.concatenate([np.arange(n) for n in lengths]), device=dev)
        sampled = np.concatenate([np.asarray(r.token_ids, dtype=np.int64) for r in rollouts])
        sampled = torch.as_tensor(sampled, device=dev)
        sampler_logprob = torch.as_tensor(np.concatenate([r.sampler_logprob for r in rollouts]), device=dev, dtype=torch.float32)
        kept_position, base = [], 0
        for r, n in zip(rollouts, lengths):
            if len(r.kept_offsets) - 1 != n or len(r.sampler_logprob) != n:
                raise ValueError("a rollout's kept sets or sampler log-probabilities do not match its tokens")
            kept_position.append(base + np.repeat(np.arange(n), np.diff(r.kept_offsets)))
            base += n
        kept_position = np.concatenate(kept_position)
        n_scored = base
        cut = np.searchsorted(kept_position, np.arange(0, n_scored + HEAD_CHUNK, HEAD_CHUNK))
        kept_ids = torch.as_tensor(np.concatenate([r.kept_ids for r in rollouts]).astype(np.int64), device=dev)
        kept_position = torch.as_tensor(kept_position, device=dev)
        inputs: dict[Any, torch.Tensor] = {}
        log_q, weight, in_set = [], [], []
        with torch.no_grad():
            self._B = self.B
            for li in self.upper:
                inputs[li] = x.to("cpu") if offload else x
                x = self.layers[li](x=x, **layer_kw)
            inputs["norm"] = x
            hidden = self.backbone.norm(x)
            del x
            output_embedding = self.model.lm_head.weight
            cotangent = torch.zeros(hidden.shape, device=dev, dtype=output_embedding.dtype)
            gemm.set_matmul_exact(False)  # the output layer runs in TF32, like the last norm before it
            for c0 in range(0, n_scored, HEAD_CHUNK):
                sl = slice(c0, c0 + HEAD_CHUNK)
                k0, k1 = cut[c0 // HEAD_CHUNK], cut[c0 // HEAD_CHUNK + 1]
                chunk = kept_set_chunk(
                    hidden[row_index[sl], position[sl]],
                    output_embedding,
                    kept_position[k0:k1] - c0,
                    kept_ids[k0:k1],
                    sampled[sl],
                    sampler_logprob[sl],
                    self.temperature,
                )
                log_q.append(chunk.log_q.cpu())
                weight.append(chunk.weight.cpu())
                in_set.append(chunk.in_set.cpu())
                cotangent[row_index[sl], position[sl]] = chunk.cotangent
                del chunk
            del hidden
        log_q, weight, in_set = torch.cat(log_q).numpy(), torch.cat(weight).numpy(), torch.cat(in_set).numpy()
        bounds = np.cumsum([0] + lengths)
        per_rollout = [slice(bounds[j], bounds[j + 1]) for j in range(n_rows)]
        diagnostics = (
            [log_q[s] for s in per_rollout],
            [weight[s] for s in per_rollout],
            [int((~in_set[s]).sum()) for s in per_rollout],
        )
        return cotangent, inputs, layer_kw, diagnostics

    def _pack_backward(
        self, prompt: PromptState, cotangent: torch.Tensor, inputs: dict[Any, torch.Tensor], layer_kw: dict[str, Any]
    ):
        """Backward pass of a pack: the last norm's VJP, then layers 63..L recomputed one at a time from their saved
        inputs (with the prompt cache of the layer as leaves) and back-propagated. Half precision: see the module
        docstring."""
        cache, first = self.cache, self.first_upper
        norm_input = inputs.pop("norm").requires_grad_(True)
        with torch.enable_grad():
            g = torch.autograd.grad(self.backbone.norm(norm_input), norm_input, cotangent)[0]
        del norm_input, cotangent
        B_leaf = self.B.clone().requires_grad_(True)
        grad_B = None
        cache_grads: dict[int, tuple[torch.Tensor, ...]] = {}
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        try:
            self._skip_down_proj = True
            gemm.set_low_precision(True)
            for li in reversed(self.upper):
                x = inputs.pop(li).to(self.device)
                if li > first:
                    x.requires_grad_(True)
                self._B = B_leaf if li == first else self.B
                # the adapter is the last operation of its layer: that layer's own cache does not depend on B
                leaves = [] if li == first else [t.detach().requires_grad_(True) for t in prompt.cache[li]]
                if leaves:
                    cache.put(li, leaves)
                with torch.enable_grad():
                    y = self.layers[li](x=x, **layer_kw)
                    s = pow2_from_max(g.detach().abs().amax(), COTANGENT_EXPONENT)
                    grads = torch.autograd.grad(y, [x if li > first else B_leaf] + leaves, g * s)
                    grads = tuple(t / s for t in grads)
                if li > first:
                    g = grads[0]
                else:
                    grad_B = grads[0]
                if leaves:
                    cache_grads[li] = grads[1:]
                finite &= torch.isfinite(grads[0]).all()  # one host check per pack, after the loop
                del x, y, grads
            if not bool(finite):
                raise RuntimeError("non-finite gradient in the half-precision backward (fp16 overflow or underflow?)")
        finally:
            self._skip_down_proj = False
            gemm.set_low_precision(False)
            self._B = self.B
            inputs.clear()
        return grad_B, cache_grads

    def fp16_census(self) -> float | None:
        """Largest |activation| at the sampled fp16 casts since the last call (fp16 overflows at 65504)."""
        return gemm.fp16_census()

    def zero_cache_cotangents(self, prompt: PromptState) -> dict[int, list[torch.Tensor]]:
        """An accumulator for `PackResult.cache_grads` (the adapter's own layer has none)."""
        return {li: [torch.zeros_like(t) for t in prompt.cache[li]] for li in self.upper if li > self.first_upper}

    def prompt_backward(self, prompt: PromptState, cotangents: Sequence[dict[int, list[torch.Tensor]] | None]) -> torch.Tensor:
        """d(loss)/dB from the prompt positions, one row per direction (float64 [n_directions, hidden]).

        cotangents[d] is the accumulator of direction d (None: nothing to propagate, the row stays zero). The upper
        layers are recomputed over the prompt, top to bottom, in the same precision as the forward pass; the prompt's
        caches are freed first (they are recomputed here) and the accumulators wait in host memory."""
        cache, dev, first = self.cache, self.device, self.first_upper
        n_directions = len(cotangents)
        prompt.cache.clear()
        cache.clear()
        cotangents = [None if c is None else {li: [t.to("cpu") for t in v] for li, v in c.items()} for c in cotangents]
        torch.cuda.empty_cache()
        g: list[torch.Tensor | None] = [None] * n_directions
        grad_B = torch.zeros(n_directions, self.hidden, device=dev, dtype=torch.float64)
        B_leaf = self.B.clone().requires_grad_(True)
        cache.upper_mode = "record"
        try:
            for li in reversed(self.upper):
                x = prompt.layer_inputs.pop(li).to(dev)
                if li > first:
                    x.requires_grad_(True)
                self._B = B_leaf if li == first else self.B
                with torch.enable_grad():
                    y = self.layers[li](
                        x=x, freqs_cis=prompt.freqs, attention_mask=None, padding_mask=None, position_ids=prompt.position_ids
                    )
                    outputs = [y] + (list(cache.get(li)) if li > first else [])
                    for d in range(n_directions):
                        if cotangents[d] is None:
                            continue
                        seeds = [g[d] if g[d] is not None else torch.zeros_like(y)]
                        if li > first:
                            seeds += [t.to(dev, non_blocking=True) for t in cotangents[d][li]]
                        grad = torch.autograd.grad(outputs, [x if li > first else B_leaf], seeds, retain_graph=True)[0]
                        if li > first:
                            g[d] = grad
                        else:
                            grad_B[d] = grad.double()
                del x, y, outputs
                cache.drop(li)  # the recorded cache is attached to this layer's graph: drop it with the layer
        finally:
            cache.upper_mode = None
            self._B = self.B
        return grad_B
