"""Harbor's Terminus-2 with exact context-token counts for Qwen3.8.

Stock Terminus-2 sizes its context with LiteLLM's `token_counter(model="openai/<served name>")`, which does not know the
model and falls back to tiktoken: on our histories it undercounts Qwen3.8's real prompt by 1-13% depending on content,
so compaction fired only after the server limit had been passed and the agent looped on failed summary calls. This subclass renders each message the way Qwen3.8's chat template does (contents trimmed; earlier
assistant turns carry an empty think block; thinking on, reasoning effort medium -> no system preamble) and counts it
with the served model's own tokenizer (`tokenizer.json` of the base snapshot; the students share it). On 26 prefixes of
13 agent histories it matched the server's /tokenize exactly (stock: 1-16% low); a count takes
<0.1 s, ~1 ms with the per-message cache. Everything else is stock Terminus-2:
harbor_terminus2.terminus2() points Harbor at this class through `import_path`, so the Harbor process needs this
directory on PYTHONPATH.
"""

from __future__ import annotations

import json
import urllib.request
from functools import lru_cache

from harbor.agents.terminus_2 import Terminus2
from tokenizers import Tokenizer

GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n"


@lru_cache(maxsize=4)
def _tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def _render(m: dict) -> str:
    """One message as the chat template renders it (string contents, no tool calls: what Terminus-2 sends)."""
    content = m.get("content")
    content = (content if isinstance(content, str) else str(content or "")).strip()
    if m.get("role") == "assistant":
        reasoning = m.get("reasoning_content")
        reasoning = reasoning.strip() if isinstance(reasoning, str) else ""
        return f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>\n"
    return f"<|im_start|>{m.get('role')}\n{content}<|im_end|>\n"


def count_messages(tok: Tokenizer, messages: list[dict], cache: dict[str, int] | None = None) -> int:
    """Prompt tokens of `messages` plus the generation prompt, as the server counts them."""
    cache = {} if cache is None else cache
    segments = [_render(m) for m in messages] + [GENERATION_PROMPT]
    todo = list({s for s in segments if s not in cache})
    for seg, enc in zip(todo, tok.encode_batch(todo, add_special_tokens=False)):
        cache[seg] = len(enc.ids)
    return sum(cache[s] for s in segments)


_GUARD_OK: dict[str, bool] = {}


def check_think_guard(api_base: str) -> None:
    """A think_guard request only works through the sticky router (main/evals/common/sticky_router.py); a plain vLLM
    endpoint would ignore it silently."""
    root = api_base.rstrip("/").removesuffix("/v1")
    if root not in _GUARD_OK:
        try:
            with urllib.request.urlopen(root + "/router/stats", timeout=15) as r:
                _GUARD_OK[root] = bool((json.load(r).get("_think_guard") or {}).get("supported"))
        except Exception:  # noqa: BLE001 -- 404 from vLLM, connection error, non-JSON: all mean "no guard"
            _GUARD_OK[root] = False
    if not _GUARD_OK[root]:
        raise RuntimeError(
            f"think_guard is on but {api_base} is not a guard-capable sticky_router.py "
            "(start one in front of vLLM, or build the agent config with think_budget=0)"
        )


class ExactCountTerminus2(Terminus2):
    def __init__(self, *args, tokenizer_file: str, **kwargs):
        if ((kwargs.get("llm_kwargs") or {}).get("extra_body") or {}).get("think_guard"):
            check_think_guard(kwargs.get("api_base") or "")
        super().__init__(*args, **kwargs)
        self._tok = _tokenizer(tokenizer_file)
        self._tok_cache: dict[str, int] = {}

    def _count_total_tokens(self, chat) -> int:
        return count_messages(self._tok, chat.messages, self._tok_cache)
