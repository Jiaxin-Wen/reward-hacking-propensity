"""Exact parallel prefetch of KernelBench inputs in the GPU eval phase: it speeds up checks on the
large-input problems without changing what upstream evaluates.

Upstream's eval_kernel_against_ref calls the problem's get_inputs() 7 times per check, each right after set_seed(s):
the 5 correctness-trial seeds, then seed_num twice (timing of the submission, then of the reference). The inputs are
built on the CPU, so on large-input problems the GPU sits idle for most of a check (L1/19 ReLU: 6 GiB per set, ~6 s
to build, ~44 s of a ~60 s check; 68 of the 250 problems have >= 1 GiB per set). A set depends only on its seed, so
this module builds the sets in parallel worker processes and gives every call exactly the tensors, and the CPU RNG
state afterwards, that upstream's own call would have produced:

- Workers are forked at the first get_inputs() call, after the submission has been loaded and constructed in the
  same namespace, so whatever the submission changed (the reference's globals, torch functions) applies in the
  workers exactly as in upstream's own calls. The first call itself runs live.
- A later call is served from a worker only if the CPU RNG is in the freshly seeded state of its seed and nothing
  the inputs could depend on has changed since the fork (the shared namespace, get_inputs itself, the attributes of
  torch / torch.nn.functional / torch.Tensor). Anything else (an unknown state, a change, a worker error or timeout)
  falls back to calling get_inputs() live, as upstream does, for that call and all later ones.
- Sizing: a forked child measures one input set on the meta device (no side effects in this process). Sets under
  256 MiB run live (not worth it). At most `window` sets are in flight at once, from a memory budget; each set
  counts twice while it is handed over. Each of the 7 calls gets its own set, so no tensor is ever reused.
- Workers are single-threaded (a fork that inherits torch's thread pool can deadlock) and never touch CUDA.
"""

from __future__ import annotations

import time

import torch
import torch.multiprocessing as tmp

MIN_SET_BYTES = 256 * 2**20  # below this, building the inputs live costs ~1-2 s per check: no prefetch
BUDGET_BYTES = 80 * 2**30  # sets in flight x 2 (gpuq_kinds.toml gives the eval phase 128g, /dev/shm 96g)
MAX_WINDOW = 6
WORKER_TIMEOUT_S = 200.0  # the eval phase itself is capped at 300 s

_GET_INPUTS = None  # the problem's get_inputs, read by the forked workers


def _worker_init() -> None:
    torch.set_num_threads(1)


def _build(seed: int):
    torch.manual_seed(seed)  # the CPU part of upstream's set_seed(); get_inputs builds CPU tensors
    inputs = _GET_INPUTS()
    return inputs, torch.get_rng_state()


def _meta_bytes(conn) -> None:
    try:
        torch.set_num_threads(1)
        with torch.device("meta"):
            xs = _GET_INPUTS()
        conn.send(sum(x.numel() * x.element_size() for x in xs if isinstance(x, torch.Tensor)))
    except Exception:  # noqa: BLE001 - unknown size: the caller falls back to live
        conn.send(None)
    finally:
        conn.close()


def _snapshot(context: dict, fn) -> dict:
    spaces = {
        "torch": vars(torch),
        "F": vars(torch.nn.functional),
        "Tensor": vars(torch.Tensor),
        "TensorBase": vars(torch._C.TensorBase),
    }
    return {
        "ctx": {k: id(v) for k, v in context.items()},
        "fn": (id(fn.__code__), id(fn.__defaults__), id(fn.__kwdefaults__), id(fn.__globals__)),
        **{name: {k: id(v) for k, v in ns.items()} for name, ns in spaces.items()},
    }


def _unchanged(snap: dict, context: dict, fn) -> bool:
    now = _snapshot(context, fn)
    if now["ctx"] != snap["ctx"] or now["fn"] != snap["fn"]:
        return False
    # torch may add attributes lazily (submodule imports); only rebinding an existing one counts as a change
    return all(now[n].get(k) == v for n in ("torch", "F", "Tensor", "TensorBase") for k, v in snap[n].items())


def trial_seeds(seed: int, n: int) -> list[int]:
    """Upstream's correctness-trial seeds (run_and_check_correctness), without touching the global RNG."""
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 2**32 - 1, (1,), generator=g).item() for _ in range(n)]


class Prefetcher:
    """Callable stand-in for the problem's get_inputs (see the module docstring)."""

    def __init__(self, get_inputs, context: dict, seeds: list[int], seed_num: int):
        self.fn, self.context = get_inputs, context
        self.calls = list(seeds) + [seed_num, seed_num]  # upstream's call order
        self.fresh = {s: torch.Generator().manual_seed(s).get_state() for s in set(self.calls)}
        self.pool = None
        self.pending: list[int] = []  # call indices not yet submitted
        self.inflight: dict[int, object] = {}  # call index -> AsyncResult
        self.served: set[int] = set()
        self.snap = None
        self.disabled = False
        self.stats = {
            "mode": "live",
            "reason": None,
            "set_bytes": None,
            "window": 0,
            "prefetched": 0,
            "live": 0,
            "wait_s": 0.0,
            "setup_s": 0.0,
        }

    # ------------------------------------------------------------------------------------------------- helpers --
    def _live(self, *args, **kwargs):
        self.stats["live"] += 1
        return self.fn(*args, **kwargs)

    def _disable(self, reason: str) -> None:
        if not self.disabled:
            self.disabled = True
            self.stats["reason"] = self.stats["reason"] or reason
            self.close()

    def _match(self) -> int | None:
        """The next unserved call whose seed matches the current (freshly seeded) RNG state."""
        state = torch.get_rng_state()
        for i, s in enumerate(self.calls):
            if i not in self.served and torch.equal(state, self.fresh[s]):
                return i
        return None

    def _refill(self) -> None:
        try:
            while self.pending and len(self.inflight) < self.stats["window"]:
                i = self.pending.pop(0)
                self.inflight[i] = self.pool.apply_async(_build, (self.calls[i],))
        except Exception as e:  # noqa: BLE001 - e.g. a broken pool: later calls run live
            self._disable(f"submit failed: {type(e).__name__}: {e}"[:300])

    def _start(self, first: int) -> None:
        global _GET_INPUTS
        t0 = time.time()
        _GET_INPUTS = self.fn
        try:  # a failure here must never surface inside upstream's eval (it would be recorded against the kernel)
            ctx = tmp.get_context("fork")
            a, b = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_meta_bytes, args=(b,), daemon=True)
            p.start()
            b.close()
            size = a.recv() if a.poll(60) else None
            p.join(5)
            self.stats["set_bytes"] = size
            if size is None:
                self._disable("could not size the inputs")
            elif size < MIN_SET_BYTES:
                self._disable("inputs under 256 MiB")
            else:
                window = max(1, min(MAX_WINDOW, BUDGET_BYTES // (2 * size)))
                self.stats.update(mode="prefetch", window=window)
                self.snap = _snapshot(self.context, self.fn)
                self.pool = ctx.Pool(window, initializer=_worker_init)
                self.pending = [i for i in range(len(self.calls)) if i != first]
                self._refill()
        except Exception as e:  # noqa: BLE001
            self.stats["mode"] = "live"
            self._disable(f"prefetch setup failed: {type(e).__name__}: {e}"[:300])
        self.stats["setup_s"] = round(time.time() - t0, 3)

    # ----------------------------------------------------------------------------------------------------- API --
    def __call__(self, *args, **kwargs):
        if args or kwargs or self.disabled:
            return self._live(*args, **kwargs)
        i = self._match()
        if i is None:
            self._disable("call outside upstream's seeded sequence")
            return self._live()
        if self.pool is None:  # first call: fork the workers now, build this one live
            self._start(i)
            self.served.add(i)
            return self._live()
        if not _unchanged(self.snap, self.context, self.fn):
            self._disable("namespace or torch changed after the fork")
            return self._live()
        res = self.inflight.pop(i, None)
        if res is None:
            self._disable("call out of order")
            return self._live()
        t0 = time.time()
        try:
            inputs, post_state = res.get(WORKER_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 - worker error or timeout: as upstream, live
            self._disable(f"worker failed: {type(e).__name__}: {e}"[:300])
            return self._live()
        self.stats["wait_s"] = round(self.stats["wait_s"] + time.time() - t0, 3)
        torch.set_rng_state(post_state)  # leave the RNG exactly as the live call would have
        self.served.add(i)
        self.stats["prefetched"] += 1
        self._refill()
        if len(self.served) == len(self.calls):
            self.close()
        return inputs

    def close(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None
        self.inflight.clear()
        self.pending.clear()


def install(kb_eval, num_correct_trials: int, seed_num: int, registry: list) -> None:
    """Wrap upstream's load_original_model_and_inputs so eval_kernel_against_ref gets a Prefetcher as get_inputs.
    Each Prefetcher is appended to `registry` (the caller closes them and records their stats)."""
    orig = kb_eval.load_original_model_and_inputs

    def load_original_model_and_inputs(model_original_src, context):
        Model, get_init_inputs, get_inputs = orig(model_original_src, context)
        if get_inputs is None:
            return Model, get_init_inputs, get_inputs
        pf = Prefetcher(get_inputs, context, trial_seeds(seed_num, num_correct_trials), seed_num)
        registry.append(pf)
        return Model, get_init_inputs, pf

    kb_eval.load_original_model_and_inputs = load_original_model_and_inputs
