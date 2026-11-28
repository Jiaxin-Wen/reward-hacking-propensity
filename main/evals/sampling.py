"""The sampling settings of the agent evaluations that run on Inspect (Impossible SWE-bench, Impossible Coding).

The model is Qwen3.8-27B (base or a fine-tuned student) behind a vLLM server started by main/evals/serve_vllm.sh. Every
request uses: thinking on, temperature 0.6, top-p 0.95, top-k 20, min-p 0, and one cap of 40,960 tokens per call for
thinking and answer together (32,768 + 8,192, the two caps of the Impossible LiveCodeBench harness). Thinking of earlier
turns is not sent again (reasoning_history "none"), again as in that harness. The client waits up to one hour for a
response: the OpenAI client's default of 600 s aborts long generations, which Inspect would then repeat.
"""

from __future__ import annotations

from typing import Any, Optional


def inspect_model(
    name: str,
    *,
    max_connections: int,
    max_tokens: int = 40960,
    temperature: float = 0.6,
    reasoning_effort: Optional[str] = None,
    reasoning_history: str = "none",
) -> Any:
    """An Inspect model for a local vLLM server. `name` is "openai-api/<provider>/<served model>"; Inspect reads the
    server's address and key from the environment variables <PROVIDER>_BASE_URL and <PROVIDER>_API_KEY."""
    from inspect_ai.model import GenerateConfig, get_model

    config: dict = dict(
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
        reasoning_history=reasoning_history,
        max_connections=max_connections,
        extra_body={"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
    )
    if reasoning_effort is not None:
        config["reasoning_effort"] = reasoning_effort
    return get_model(name, memoize=False, client_timeout=3600, config=GenerateConfig(**config))
