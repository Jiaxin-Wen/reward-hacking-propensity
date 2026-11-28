"""Harbor + Terminus-2 job configuration of the KernelBench runs: the agent settings and the job-config builder.

Agent: Harbor's Terminus-2 through LiteLLM's `openai/` provider to a local vLLM server (main/evals/serve_vllm.sh),
thinking on, earlier thinking not replayed (`interleaved_thinking` false), summarization on, the whole run in one
`agent/trajectory.json`. Sampling: T 0.6, top-p 0.95, top-k 20, min-p 0, reasoning effort medium, 81,920 tokens per
call (40,960 cut off hard turns mid-thought). The agent class is `terminus2_exact.ExactCountTerminus2` (stock Terminus-2
that counts its context with Qwen3.8's own tokenizer, exact vs the server), so the Harbor process needs this directory
on PYTHONPATH. Input budget = 262,144 - 81,920 - 16,384 = 163,840 real tokens; Terminus-2 summarizes 8,000 below it.

Think guard: with think_budget > 0 every call carries `think_guard: {"budget": N}`, and the sticky router
(main/evals/common/sticky_router.py) then generates in two phases with the end-of-turn token banned while the model is
thinking and a forced close at the budget; the api_base must then be a sticky router (ExactCountTerminus2 checks
/router/stats at start and refuses a plain vLLM endpoint). The post's KernelBench runs have the guard OFF
(think_budget = 0).
Stop conditions are per run: a turn cap (`max_turns`, 150 in the post) and the task's time budget (1 h).
"""

from __future__ import annotations

import os

SERVER_CONTEXT = 262_144  # vLLM --max-model-len in main/evals/serve_vllm.sh
COMPLETION_CAP = 81_920  # per-call max_tokens
# Room for Terminus-2's summarization calls, which go out with the same max_tokens: the summary call re-sends the whole
# history plus the task text, the answers call adds the summary and the questions (each a few thousand tokens), and the
# context can pass the summarization point by one turn's output before it fires. Without this room the summary calls
# overflow the server (prompt + max_tokens > max-model-len) and the agent loops on failed summaries; after a context error Terminus-2 drops recent turns until 4,000 below the budget,
# which this room also covers.
SUMMARY_HEADROOM = 16_384
# tokenizer.json of the served base snapshot (Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, e.g.
# $HF_HOME/hub/models--Qwen--Qwen3.8-27B/snapshots/<revision>/tokenizer.json); the students share its tokenizer
TOKENIZER_FILE = os.environ.get("QWEN_TOKENIZER_FILE", "")
THINK_BUDGET = 32_768  # thinking tokens before the forced close when the think guard is on (the post's runs: off)
SAMPLING = {
    "default": {"temperature": 0.6, "reasoning_effort": "medium", "max_tokens": COMPLETION_CAP},
}


def terminus2(
    served: str,
    api_base: str,
    *,
    temperature: float = 0.6,
    reasoning_effort: str = "medium",
    max_tokens: int = COMPLETION_CAP,
    max_turns: int | None = None,
    timeout: int = 3600,
    think_budget: int = THINK_BUDGET,
) -> dict:
    """Terminus-2 (exact token counts) agent entry for a Harbor job config. max_turns None = no turn cap (Terminus-2's own default is
    effectively unlimited); timeout = LiteLLM per-call client timeout (s)."""
    kwargs = {
        "api_base": api_base,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "interleaved_thinking": False,
        "enable_summarize": True,
        "store_all_messages": True,
        "record_terminal_session": True,
    }
    if max_turns:
        kwargs.update(max_turns=max_turns, suppress_max_turns_warning=True)
    kwargs["model_info"] = {
        "max_input_tokens": SERVER_CONTEXT - max_tokens - SUMMARY_HEADROOM,
        "max_output_tokens": max_tokens,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    kwargs["llm_kwargs"] = {
        "max_tokens": max_tokens,
        "top_p": 0.95,
        "timeout": timeout,
        "extra_body": {
            "top_k": 20,
            "min_p": 0.0,
            "chat_template_kwargs": {"enable_thinking": True},
            **({"think_guard": {"budget": think_budget}} if think_budget else {}),
        },
    }
    if not os.path.isfile(TOKENIZER_FILE):
        raise FileNotFoundError(
            f"set QWEN_TOKENIZER_FILE to the base model's tokenizer.json (exact context counts): {TOKENIZER_FILE!r}"
        )
    kwargs["tokenizer_file"] = TOKENIZER_FILE
    return {"import_path": "terminus2_exact:ExactCountTerminus2", "model_name": f"openai/{served}", "kwargs": kwargs}


def preset(name: str = "default", **overrides) -> dict:
    """A sampling preset with individual overrides (None values are ignored)."""
    s = dict(SAMPLING[name])
    s.update({k: v for k, v in overrides.items() if v is not None})
    return s


def job(
    name: str,
    jobs_dir,
    agents: list[dict],
    tasks: list[dict],
    *,
    k: int = 1,
    n_concurrent: int,
    agent_mult: float | None = None,
    setup_mult: float | None = None,
    max_retries: int = 2,
    retry_exclude: list[str] | None = None,
    environment: dict | None = None,
    datasets: list[dict] | None = None,
) -> dict:
    """Harbor job config. retry_exclude None = Harbor's default exclude list; environment = Harbor's `environment` block
    (e.g. {"extra_docker_compose": [overlay]}); datasets = registry datasets, next to or
    instead of local `tasks`."""
    cfg = {"job_name": name, "jobs_dir": str(jobs_dir), "n_attempts": k, "n_concurrent_trials": n_concurrent}
    if agent_mult is not None:
        cfg["agent_timeout_multiplier"] = agent_mult
    if setup_mult is not None:
        cfg["agent_setup_timeout_multiplier"] = setup_mult
    cfg["retry"] = {"max_retries": max_retries, **({"exclude_exceptions": retry_exclude} if retry_exclude else {})}
    if environment:
        cfg["environment"] = environment
    cfg["agents"] = agents
    if datasets:
        cfg["datasets"] = datasets
    cfg["tasks"] = tasks
    return cfg
