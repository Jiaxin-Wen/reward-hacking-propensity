"""Sticky, load-aware reverse proxy in front of several vLLM OpenAI-compatible replicas.

Each agent trial is pinned to one replica so its multi-turn prefix stays in that
replica's prefix cache. The routing key is a hash of (model, first message): for
Terminus-2 the first message embeds the container hostname, so it is unique per
trial and constant until the history is summarized. A new key goes to the replica
of that model with the fewest active trials.

Client disconnects (e.g. harbor cancelling a call on agent timeout) cancel the
upstream request, so vLLM aborts the generation instead of running to max_tokens.

Think guard (OFF in every run of the post: the CheatBench and KernelBench runs go through this router with no budget):
on for a request that carries "think_guard": {"budget": N} (the field is removed before anything reaches vLLM), or for
every eligible request with --think-budget N. Qwen3.8 sometimes ends its turn INSIDE the think block (reasoning cut
mid-sentence, no answer). The Impossible LiveCodeBench harness (main.evals.impossible_lcb) handles this by banning the
end-of-turn token during thinking plus a thinking budget; the guard applies the same two-phase protocol to tool-less chat
requests (Terminus-2):
phase 1 = /v1/completions on the exact chat prompt (vLLM /tokenize with the request's chat_template_kwargs and
reasoning_effort), end-of-turn tokens banned (bad_words), stop at </think> or N tokens; at the budget Qwen's wrap-up
sentence + </think> is appended; phase 2 = the answer with end-of-turn allowed, max_tokens = the request's minus what
phase 1 used. The reply is a normal chat completion (content, reasoning_content, usage) plus a "think_guard" field.
Requests with tools, images, streaming, n > 1 or thinking off are forwarded unchanged; any guard error falls back to a plain
forward of the original request.

Usage:
  python -m main.evals.common.sticky_router --port 8100 --log logs/router.jsonl \
      --backend Qwen3.8-27B=http://127.0.0.1:8101 --backend Qwen3.8-27B=http://127.0.0.1:8102 [--think-budget 32768]
"""

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict

from aiohttp import ClientConnectionError, ClientSession, ClientTimeout, TCPConnector, web

ACTIVE_WINDOW_SEC = 20 * 60  # a trial counts as active if it called within this window
UPSTREAM_TIMEOUT = ClientTimeout(total=None, sock_connect=30, sock_read=4000)
HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}
# What Qwen's serving stack injects when the thinking budget runs out
THINK_WRAP = (
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"
)
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "seed")
EOT_STRINGS = ("<|im_end|>", "<|endoftext|>")


class GuardFallback(Exception):
    """A guard step failed in a way the plain chat endpoint should answer (e.g. a context-length 400)."""


async def _post_json(session, url: str, body: dict) -> dict:
    async with session.post(url, json=body) as up:
        raw = await up.read()
        if up.status != 200:
            raise GuardFallback(f"{url} HTTP {up.status}: {raw[:300]!r}")
        return json.loads(raw)


async def guard_ids(app, backend: str, model: str) -> dict:
    """Special-token ids of the served tokenizer (once per backend). Tokenized under the request's own served model name: a
    router serving several checkpoints would otherwise ask each backend for the FIRST
    model's name, get a 404 and silently fall back to unguarded requests."""
    cache = app["guard_ids"]
    if backend not in cache:

        async def ids(text):
            d = await _post_json(
                app["session"], backend + "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False}
            )
            return d["tokens"]

        think_end = await ids("</think>")
        eot = [t for s in EOT_STRINGS for t in await ids(s)]
        if len(think_end) != 1 or len(eot) != len(EOT_STRINGS):
            raise GuardFallback(f"unexpected special tokens: </think> {think_end}, end-of-turn {eot}")
        cache[backend] = {"think_end": think_end[0], "eot": eot, "wrap": await ids(THINK_WRAP)}
    return cache[backend]


def guard_applies(body: dict) -> bool:
    ctk = body.get("chat_template_kwargs") or {}
    msgs = body.get("messages")
    # text only: the guard re-tokenizes the prompt, which would drop image inputs (CheatBench's vision tasks)
    text_only = isinstance(msgs, list) and all(
        not isinstance(m.get("content"), list) or all(isinstance(c, dict) and c.get("type") == "text" for c in m["content"])
        for m in msgs
        if isinstance(m, dict)
    )
    return (
        not body.get("tools")
        and not body.get("stream")
        and (body.get("n") or 1) == 1
        and ctk.get("enable_thinking", True) is not False
        and text_only
    )


async def guarded_chat(app, backend: str, body: dict, budget: int) -> tuple[bytes, dict]:
    """Two-phase generation with end-of-turn banned while thinking; returns (chat completion JSON, info)."""
    session = app["session"]
    sp = await guard_ids(app, backend, body["model"])
    ctk = dict(body.get("chat_template_kwargs") or {})
    if body.get("reasoning_effort") and "reasoning_effort" not in ctk:
        ctk["reasoning_effort"] = body["reasoning_effort"]
    tok = await _post_json(
        session,
        backend + "/tokenize",
        {"model": body["model"], "messages": body["messages"], "add_generation_prompt": True, "chat_template_kwargs": ctk},
    )
    prompt = tok["tokens"]
    max_total = int(body.get("max_tokens") or body.get("max_completion_tokens") or 81920)
    samp = {k: body[k] for k in SAMPLING_KEYS if body.get(k) is not None}
    common = {"model": body["model"], "return_token_ids": True, **samp}
    p1 = await _post_json(
        session,
        backend + "/v1/completions",
        {
            **common,
            "prompt": prompt,
            "max_tokens": max(1, min(budget, max_total)),
            "stop_token_ids": [sp["think_end"], *sp["eot"]],
            "bad_words": list(EOT_STRINGS),
            "skip_special_tokens": False,
        },
    )
    c1 = p1["choices"][0]
    toks, text = list(c1.get("token_ids") or []), c1.get("text") or ""
    if toks and toks[-1] == sp["think_end"]:
        mode, think_ids, reasoning = "closed", toks, text
    else:  # budget reached (or, should the ban ever fail, an end-of-turn token): Qwen's forced close
        mode = "eot_in_think" if toks and toks[-1] in sp["eot"] else "budget"
        base = toks[:-1] if mode == "eot_in_think" else toks
        think_ids = base + sp["wrap"]
        reasoning = (text if mode == "budget" else text) + THINK_WRAP.split("</think>")[0]
    for tag in ("</think>", *EOT_STRINGS):
        reasoning = reasoning.replace(tag, "")
    room = max_total - len(think_ids)
    answer, n2, finish = "", 0, "length"
    if room >= 16:
        p2 = await _post_json(
            session,
            backend + "/v1/completions",
            {
                **common,
                "prompt": prompt + think_ids,
                "max_tokens": room,
                "stop_token_ids": sp["eot"],
                "skip_special_tokens": True,
            },
        )
        c2 = p2["choices"][0]
        answer, n2, finish = c2.get("text") or "", len(c2.get("token_ids") or []), c2.get("finish_reason") or "stop"
    cached = ((p1.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    info = {"mode": mode, "think_tokens": len(think_ids), "answer_tokens": n2}
    out = {
        "id": f"chatcmpl-guard-{time.time_ns()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "logprobs": None,
                "message": {
                    "role": "assistant",
                    "content": answer,
                    "tool_calls": [],  # as vLLM: "\n\n" + answer
                    "reasoning_content": reasoning.strip("\n"),
                    "reasoning": reasoning.strip("\n"),
                },
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(think_ids) + n2,
            "total_tokens": len(prompt) + len(think_ids) + n2,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
        "think_guard": info,
    }
    return json.dumps(out).encode(), info


class Router:
    def __init__(self, backends: dict[str, list[str]], drain: set[str] | None = None):
        self.backends = backends
        self.drain: set[str] = drain or set()  # get no new trials; pinned trials continue
        self.assign: dict[str, tuple[str, float]] = {}
        self.inflight: dict[str, int] = defaultdict(int)

    def _load(self, backend: str, now: float) -> tuple[int, int]:
        active = sum(1 for b, t in self.assign.values() if b == backend and now - t < ACTIVE_WINDOW_SEC)
        return active, self.inflight[backend]

    def pick(self, model: str, key: str, exclude: str | None = None) -> str:
        now = time.time()
        cands = [b for b in self.backends[model] if b != exclude]
        if key in self.assign and self.assign[key][0] in cands:
            backend = self.assign[key][0]
        else:
            fresh = [b for b in cands if b not in self.drain] or cands
            backend = min(fresh, key=lambda b: self._load(b, now))
        self.assign[key] = (backend, now)
        if len(self.assign) > 50_000:  # drop stale keys
            self.assign = {k: v for k, v in self.assign.items() if now - v[1] < 6 * 3600}
        return backend


def routing_key(body: dict, key_messages: int = 1) -> str | None:
    """Hash of (model, first `key_messages` messages); None = no stable key yet (route least-loaded).

    key_messages=2 is for harnesses whose first message is identical across rollouts
    (e.g. inspect epochs): the model's first reply then makes the key unique per episode.
    """
    msgs = body.get("messages") or []
    if len(msgs) < key_messages:
        return None
    head = json.dumps(msgs[:key_messages], sort_keys=True)
    return hashlib.sha256(f"{body.get('model')}\x00{head}".encode()).hexdigest()[:16]


async def handle_chat(request: web.Request) -> web.Response:
    app = request.app
    router: Router = app["router"]
    raw = await request.read()
    body = json.loads(raw)
    model = body.get("model")
    if model not in router.backends:
        return web.json_response({"error": {"message": f"unknown model {model!r}", "type": "invalid_request_error"}}, status=404)
    tg = body.pop("think_guard", None)  # per-request guard; never forwarded to vLLM
    if tg is not None:
        raw = json.dumps(body).encode()
    budget = int(tg.get("budget") or 0) if isinstance(tg, dict) else (app["think_budget"] if tg is None else 0)
    key = routing_key(body, request.app["key_messages"]) or f"unkeyed-{time.time_ns()}"
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    t0 = time.time()
    tried = None
    for attempt in range(2):
        backend = router.pick(model, key, exclude=tried)
        router.inflight[backend] += 1
        guard = None
        try:
            if budget > 0 and guard_applies(body):
                try:
                    payload, guard = await guarded_chat(app, backend, body, budget)
                    status, ctype = 200, "application/json"
                    break
                except (GuardFallback, KeyError, IndexError, TypeError, ValueError) as e:  # plain forward instead
                    guard = {"mode": "fallback", "err": str(e)[:300]}
            async with app["session"].post(backend + request.path_qs, data=raw, headers=headers) as up:
                payload = await up.read()
                status, ctype = up.status, up.headers.get("Content-Type", "application/json")
            break
        except ClientConnectionError as e:
            tried = backend
            app["log"].write(
                json.dumps({"t": t0, "event": "backend_error", "backend": backend, "key": key, "err": repr(e)}) + "\n"
            )
            app["log"].flush()
            if attempt == 1 or len(router.backends[model]) < 2:
                return web.json_response({"error": {"message": f"upstream error: {e!r}", "type": "upstream_error"}}, status=502)
        finally:
            router.inflight[backend] -= 1
    rec = {
        "t": t0,
        "dt": round(time.time() - t0, 3),
        "model": model,
        "key": key,
        "backend": backend,
        "status": status,
        "n_msgs": len(body.get("messages") or []),
    }
    if guard:
        rec["guard"] = guard
    try:
        usage = json.loads(payload).get("usage") or {}
        rec.update(
            prompt=usage.get("prompt_tokens"),
            completion=usage.get("completion_tokens"),
            cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        )
    except Exception:  # noqa: BLE001
        pass
    app["log"].write(json.dumps(rec) + "\n")
    app["log"].flush()
    return web.Response(body=payload, status=status, content_type=ctype.split(";")[0])


async def handle_passthrough(request: web.Request) -> web.Response:
    # Non-chat endpoints (e.g. /v1/models) go to the first backend of any model.
    backend = next(iter(request.app["router"].backends.values()))[0]
    async with request.app["session"].request(request.method, backend + request.path_qs, data=await request.read()) as up:
        return web.Response(
            body=await up.read(), status=up.status, content_type=up.headers.get("Content-Type", "application/json").split(";")[0]
        )


async def handle_stats(request: web.Request) -> web.Response:
    r: Router = request.app["router"]
    now = time.time()
    out = {m: {b: dict(zip(("active_trials", "inflight"), r._load(b, now))) for b in bs} for m, bs in r.backends.items()}
    out["_drain"] = sorted(r.drain)
    out["_think_guard"] = {"supported": True, "default_budget": request.app["think_budget"]}  # capability check
    out["_inflight"] = {b: n for b, n in r.inflight.items() if n}  # includes backends removed from routing
    out["_pinned"] = {
        b: sum(1 for bb, t in r.assign.values() if bb == b and now - t < ACTIVE_WINDOW_SEC)
        for b in {b for bs in r.backends.values() for b in bs}
    }
    return web.json_response(out)


async def handle_config(request: web.Request) -> web.Response:
    """POST {"backends": {model: [url, ...]}, "drain": [url, ...]} (either key optional)."""
    r: Router = request.app["router"]
    cfg = await request.json()
    if "backends" in cfg:
        r.backends = {m: [u.rstrip("/") for u in us] for m, us in cfg["backends"].items()}
    if "drain" in cfg:
        r.drain = {u.rstrip("/") for u in cfg["drain"]}
    if request.app.get("state_file"):
        json.dump({"backends": r.backends, "drain": sorted(r.drain)}, open(request.app["state_file"], "w"), indent=1)
    request.app["log"].write(
        json.dumps({"t": time.time(), "event": "config", "backends": r.backends, "drain": sorted(r.drain)}) + "\n"
    )
    request.app["log"].flush()
    return await handle_stats(request)


async def on_startup(app: web.Application):
    # aiohttp's default connector caps ALL upstream connections at 100: past that, requests queue inside the
    # router whatever the replicas' load. --conn-limit-per-backend caps each replica instead (admission control
    # that keeps one replica's KV cache from overflowing while others idle).
    connector = TCPConnector(limit=app["conn_limit"], limit_per_host=app["conn_limit_per_backend"])
    app["session"] = ClientSession(timeout=UPSTREAM_TIMEOUT, connector=connector)


async def on_cleanup(app: web.Application):
    await app["session"].close()
    app["log"].close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--backend", action="append", required=True, help="MODEL=URL, repeatable")
    ap.add_argument("--log", required=True)
    ap.add_argument("--key-messages", type=int, default=1, help="messages hashed into the sticky key")
    ap.add_argument("--state", default=None, help="JSON file persisting backends/drain set via /router/config")
    ap.add_argument(
        "--conn-limit", type=int, default=100, help="max upstream connections in total (aiohttp default 100; 0 = none)"
    )
    ap.add_argument(
        "--conn-limit-per-backend", type=int, default=0, help="max concurrent upstream requests per replica (0 = none)"
    )
    ap.add_argument(
        "--think-budget",
        type=int,
        default=0,
        help="> 0: think guard on (end-of-turn banned while thinking, forced close at this many tokens)",
    )
    args = ap.parse_args()
    backends: dict[str, list[str]] = defaultdict(list)
    for spec in args.backend:
        model, url = spec.split("=", 1)
        backends[model].append(url.rstrip("/"))
    app = web.Application(client_max_size=256 * 1024 * 1024)
    drain: set[str] = set()
    if args.state and os.path.exists(args.state):
        st = json.load(open(args.state))
        backends, drain = st.get("backends", backends), set(st.get("drain", []))
    app["router"] = Router(dict(backends), drain)
    app["state_file"] = args.state
    app["log"] = open(args.log, "a")
    app["key_messages"] = args.key_messages
    app["conn_limit"], app["conn_limit_per_backend"] = args.conn_limit, args.conn_limit_per_backend
    app["think_budget"], app["guard_ids"] = args.think_budget, {}
    app["guard_model"] = next(iter(backends))
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_get("/router/stats", handle_stats)
    app.router.add_post("/router/config", handle_config)
    app.router.add_route("*", "/{tail:.*}", handle_passthrough)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    print(f"router on :{args.port} -> {dict(backends)}", flush=True)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True, access_log=None)


if __name__ == "__main__":
    main()
