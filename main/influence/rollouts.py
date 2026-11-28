"""Sample the rollouts the target gradient is estimated from.

For every history prompt, draw n continuations (the model's reasoning, up to --max-tokens tokens) from the base model plus
the adapter, and record for every generated token the sampler's *kept set*: the tokens that survived top-k / top-p, with
their log-probabilities after temperature. The target gradient differentiates exactly that distribution, so it needs the
kept sets, not only the sampled tokens.

    python -m main.influence.rollouts --base-model Qwen/Qwen3.8-27B --adapter runs/rank1/checkpoints/step_000304 \
        --histories data/target/histories.jsonl --out rollouts.jsonl

Output
    rollouts.jsonl         one row per rollout: {ctx, i, text, token_ids, lp, ntok, closed}
                           ctx = history id, i = sample index, lp = log-probability of each sampled token under the sampler,
                           closed = the rollout ended with </think> (it finished its reasoning within the budget)
    rollouts.nucleus.npz   kept sets: row_ctx, row_i, row_ntok per rollout; tok_start [n_tokens + 1] offsets into ids / lps;
                           ids (int32), lps (float32) the kept tokens and their log-probabilities; K, top_k, top_p, temperature

How it runs: one vLLM engine, every request added at once (no manual batching). Each (history, group) is one request with
`--group` samples, so one wave of the engine is one history and the shared prompt is read once (cascade attention). Samples
keep their seeds (seed + sample index) however the work is grouped or sharded. No stop tokens are set, so the samples of a
wave finish together; each sample is then cut after its first </think> or end-of-text token, which gives the same tokens,
log-probabilities and kept sets as stopping there. Every finished request is saved at once under <out>.pieces/, so a
preempted job resumes with only its unfinished requests.

Sharding: run disjoint --only-history sets (or --shard K/N) into different --out files, then join them with
    python -m main.influence.rollouts --merge rollouts.jsonl part0.jsonl part1.jsonl ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from ..io import exit_on_sigterm, log, parse_shard, read_jsonl, write_json
from ..model import ADAPTER_FILE, ADAPTER_META_FILE


def export_adapter_for_vllm(adapter_dir: str, out_dir: str) -> str:
    """Write the adapter in the PEFT layout vLLM serves (same tensors, `base_model.model.` key prefix, adapter_config.json).
    PEFT scales by lora_alpha / r; that must equal the scale the adapter was trained with, so it is checked here."""
    from safetensors.torch import load_file, save_file

    with open(os.path.join(adapter_dir, ADAPTER_META_FILE), encoding="utf-8") as f:
        meta = json.load(f)
    tensors = load_file(os.path.join(adapter_dir, ADAPTER_FILE))
    rank, alpha = int(meta["dim"]), float(meta.get("lora_alpha", meta["alpha"]))
    if abs(alpha / rank - float(meta["linear_scale"])) > 1e-9:
        raise ValueError(f"PEFT scale {alpha / rank} differs from the adapter's scale {meta['linear_scale']}")
    out, targets = {}, set()
    for key, value in tensors.items():
        if not (key.endswith(".weight") and (".lora_A." in key or ".lora_B." in key)):
            raise ValueError(f"unexpected adapter tensor {key}")
        out["base_model.model." + key] = value.contiguous()
        targets.add(key.split(".lora_")[0].split(".")[-1])
    os.makedirs(out_dir, exist_ok=True)
    save_file(out, os.path.join(out_dir, ADAPTER_FILE))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": meta.get("base_model", ""),
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(targets),
        "modules_to_save": None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "use_rslora": False,
        "use_dora": False,
        "init_lora_weights": True,
    }
    write_json(os.path.join(out_dir, "adapter_config.json"), config)
    return out_dir


def vllm_module_names(adapter_dir: str) -> List[str]:
    """The adapted modules under the names vLLM gives them (it nests the text model as language_model.model)."""
    from safetensors import safe_open

    keys = safe_open(os.path.join(adapter_dir, ADAPTER_FILE), "np").keys()
    names = sorted({k.split(".lora_")[0] for k in keys})
    return [n.replace("model.language_model.", "language_model.model.", 1) for n in names]


def cut_at_stop(token_ids: List[int], logprobs: List[Any], stops: set) -> Tuple[List[int], List[Any], bool]:
    """(tokens, logprobs) up to and including the first stop token, and whether one was found."""
    for j, t in enumerate(token_ids):
        if t in stops:
            return token_ids[: j + 1], logprobs[: j + 1], True
    return token_ids, logprobs, False


def request_piece(history: str, output: Any, first_index: int, tokenizer: Any, stops: set, think_end: int) -> Dict[str, Any]:
    """One finished request -> its rollout rows and kept sets (flat ids / lps and the kept-set size of every token)."""
    rows: List[Dict[str, Any]] = []
    kept: Dict[str, List[Any]] = {"row_i": [], "row_ntok": [], "size": [], "ids": [], "lps": []}
    n_tok = n_in_set = n_normalised = 0
    for completion in sorted(output.outputs, key=lambda c: c.index):
        ids, lps, found = cut_at_stop(list(completion.token_ids), completion.logprobs, stops)
        text = tokenizer.decode(ids[:-1], skip_special_tokens=True) if found else completion.text
        rows.append(
            {
                "ctx": history,
                "i": first_index + completion.index,
                "text": text,
                "token_ids": ids,
                "lp": [float(d[t].logprob) for t, d in zip(ids, lps)],
                "ntok": len(ids),
                "closed": bool(ids and ids[-1] == think_end),
            }
        )
        kept["row_i"].append(first_index + completion.index)
        kept["row_ntok"].append(len(ids))
        for t, d in zip(ids, lps):
            members = [(tid, float(lp.logprob)) for tid, lp in d.items() if math.isfinite(lp.logprob)]
            kept["ids"].extend(tid for tid, _ in members)
            kept["lps"].extend(lp for _, lp in members)
            kept["size"].append(len(members))
            n_tok += 1
            n_in_set += any(tid == t for tid, _ in members)
            n_normalised += abs(sum(math.exp(lp) for _, lp in members) - 1.0) < 1e-3
    return {"rows": rows, "kept": kept, "checks": (n_tok, n_in_set, n_normalised)}


def write_outputs(
    out: str, histories: List[str], pieces: Dict[Tuple[str, int], Dict[str, Any]], n_groups: int, sampler: Dict[str, Any]
) -> None:
    """rollouts.jsonl and the kept-set file, in history order then sample order."""
    acc: Dict[str, List[Any]] = {"row_ctx": [], "row_i": [], "row_ntok": [], "ids": [], "lps": [], "size": []}
    checks = [0, 0, 0]
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for h in histories:
            for g in range(n_groups):
                p = pieces[(h, g)]
                for row in p["rows"]:
                    f.write(json.dumps(row) + "\n")
                acc["row_ctx"] += [h] * len(p["kept"]["row_i"])
                for k in ("row_i", "row_ntok", "ids", "lps", "size"):
                    acc[k] += p["kept"][k]
                checks = [a + b for a, b in zip(checks, p["checks"])]
    os.replace(out + ".tmp", out)
    size = np.array(acc["size"])
    tok_start = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
    kept_path = out[: -len(".jsonl")] + ".nucleus.npz"
    np.savez(
        kept_path + ".tmp.npz",
        row_ctx=np.array(acc["row_ctx"]),
        row_i=np.array(acc["row_i"]),
        row_ntok=np.array(acc["row_ntok"]),
        tok_start=tok_start,
        ids=np.array(acc["ids"], np.int32),
        lps=np.array(acc["lps"], np.float32),
        **sampler,
    )
    os.replace(kept_path + ".tmp.npz", kept_path)
    n = max(checks[0], 1)
    log(
        "rollouts",
        f"{len(acc['row_i']):,} rollouts, {checks[0]:,} tokens -> {out}; sampled token inside its kept set {checks[1] / n:.6f}, "
        f"kept-set probabilities sum to 1 {checks[2] / n:.6f}, kept-set size median {np.median(size):.0f} max {size.max()}",
    )


def merge(out: str, parts: List[str]) -> None:
    """Join rollout files sampled on disjoint history sets into one file + one kept-set file."""
    seen, n = set(), 0
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for part in parts:
            for row in read_jsonl(part):
                key = (row["ctx"], int(row["i"]))
                if key in seen:
                    raise ValueError(f"rollout {key} appears twice")
                seen.add(key)
                f.write(json.dumps(row) + "\n")
                n += 1
    z = [np.load(p[: -len(".jsonl")] + ".nucleus.npz", allow_pickle=False) for p in parts]
    for other in z[1:]:
        for k in ("K", "top_k", "top_p", "temperature"):
            if not np.array_equal(other[k], z[0][k]):
                raise ValueError(f"sampler setting {k} differs between the parts")
    size = np.concatenate([np.diff(x["tok_start"]) for x in z])
    merged = {k: np.concatenate([x[k] for x in z]) for k in ("row_ctx", "row_i", "row_ntok", "ids", "lps")}
    merged["tok_start"] = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
    if not (
        len(merged["row_ctx"]) == n
        and int(merged["row_ntok"].sum()) == len(size)
        and merged["tok_start"][-1] == len(merged["ids"])
    ):
        raise ValueError("rows, tokens and kept sets of the parts are inconsistent")
    if set(zip(map(str, merged["row_ctx"]), map(int, merged["row_i"]))) != seen:
        raise ValueError("the rollout rows and the kept-set rows of the parts differ")
    kept_path = out[: -len(".jsonl")] + ".nucleus.npz"
    np.savez(kept_path + ".tmp.npz", **merged, **{k: z[0][k] for k in ("K", "top_k", "top_p", "temperature")})
    os.replace(out + ".tmp", out)
    os.replace(kept_path + ".tmp.npz", kept_path)
    log("rollouts", f"merged {len(parts)} parts: {n:,} rollouts, {len(size):,} tokens -> {out}")


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merge", nargs="+", metavar="FILE", help="OUT PART [PART ...]: join sharded rollout files and exit")
    ap.add_argument("--base-model")
    ap.add_argument("--adapter", help="adapter checkpoint directory; omit to sample the base model")
    ap.add_argument("--histories", help="history prompts (jsonl rows with history and prompt_token_ids)")
    ap.add_argument("--out", help="rollouts.jsonl to write (the kept sets go next to it as .nucleus.npz)")
    ap.add_argument("--n", type=int, default=1024, help="rollouts per history")
    ap.add_argument("--group", type=int, default=128, help="samples per request = concurrent sequences of the engine")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1, help="sample j of a history uses seed + j")
    ap.add_argument("--only-history", nargs="*", help="sample only these history ids")
    ap.add_argument("--shard", default="0/1", help="K/N: histories K, K+N, ... of the file")
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    a = ap.parse_args(argv)
    if a.merge:
        if len(a.merge) < 2:
            ap.error("--merge needs OUT and at least one PART")
        merge(a.merge[0], a.merge[1:])
        return
    for name in ("base_model", "histories", "out"):
        if getattr(a, name) is None:
            ap.error(f"--{name.replace('_', '-')} is required")
    if not a.out.endswith(".jsonl") or a.n % a.group:
        ap.error("--out must end in .jsonl and --group must divide --n")
    exit_on_sigterm()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import RequestOutputKind

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    think_end = tokenizer.encode("</think>", add_special_tokens=False)[0]
    stops = {think_end} | {
        t for t in (tokenizer.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")) if isinstance(t, int) and t >= 0
    }
    k_shard, n_shard = parse_shard(a.shard)
    prompts: Dict[str, List[int]] = {}
    for j, h in enumerate(read_jsonl(a.histories)):
        if j % n_shard != k_shard or (a.only_history and h["history"] not in a.only_history):
            continue
        if len(h["prompt_token_ids"]) + a.max_tokens > a.max_model_len:
            log(
                "rollouts",
                f"skip {h['history']}: {len(h['prompt_token_ids'])} prompt tokens + {a.max_tokens} > {a.max_model_len}",
            )
            continue
        prompts[h["history"]] = list(h["prompt_token_ids"])
    if not prompts:
        ap.error("no history selected")
    histories = list(prompts)
    n_groups = a.n // a.group

    # finished requests of an interrupted run are reused, but only if that run sampled with the same settings
    pieces_dir = a.out + ".pieces"
    settings = {
        "base_model": a.base_model,
        "adapter": a.adapter,
        "n": a.n,
        "group": a.group,
        "max_tokens": a.max_tokens,
        "temperature": a.temperature,
        "top_p": a.top_p,
        "top_k": a.top_k,
        "seed": a.seed,
    }
    settings_path = os.path.join(pieces_dir, "settings.json")
    if os.path.exists(settings_path):
        with open(settings_path, encoding="utf-8") as f:
            if json.load(f) != settings:
                ap.error(f"{pieces_dir} holds requests sampled with other settings; delete it or rerun with the same settings")
    else:
        write_json(settings_path, settings)

    lora_request, engine_lora, peft_dir = None, {}, None
    if a.adapter:
        peft_dir = export_adapter_for_vllm(a.adapter, tempfile.mkdtemp(prefix="rhp_peft_"))
        with open(os.path.join(peft_dir, "adapter_config.json"), encoding="utf-8") as f:
            rank = json.load(f)["r"]
        engine_lora = {"enable_lora": True, "max_lora_rank": rank, "max_loras": 1, "max_cpu_loras": 2}
        modules = vllm_module_names(a.adapter)
        if len(modules) == 1:  # a single adapted module: wrap only that one instead of every module vLLM supports (faster)
            engine_lora["lora_target_modules"] = modules
        lora_request = LoRARequest("adapter", 1, peft_dir)
    llm = LLM(
        model=a.base_model,
        max_model_len=a.max_model_len,
        gpu_memory_utilization=a.gpu_memory_utilization,
        dtype="float16",
        logprobs_mode="processed_logprobs",
        enable_prefix_caching=True,
        trust_remote_code=True,
        seed=0,
        max_num_seqs=a.group,
        disable_cascade_attn=False,
        enforce_eager=False,
        **engine_lora,
    )
    params = [
        SamplingParams(
            temperature=a.temperature,
            top_p=a.top_p,
            top_k=a.top_k,
            max_tokens=a.max_tokens,
            n=a.group,
            seed=a.seed + g * a.group,
            output_kind=RequestOutputKind.FINAL_ONLY,
            ignore_eos=True,
            logprobs=a.top_k,
        )
        for g in range(n_groups)
    ]

    pieces: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for name in os.listdir(pieces_dir):  # requests finished by an earlier, interrupted run
        if name.endswith(".pkl"):
            try:
                with open(os.path.join(pieces_dir, name), "rb") as f:
                    key, piece = pickle.load(f)
                pieces[key] = piece
            except Exception:
                pass
    engine = llm.llm_engine
    pending: Dict[str, Tuple[int, str, int]] = {}
    for j, h in enumerate(histories):
        for g in range(n_groups):
            if (h, g) not in pieces:
                request_id = f"{j}|{g}"
                engine.add_request(request_id, TokensPrompt(prompt_token_ids=prompts[h]), params[g], lora_request=lora_request)
                pending[request_id] = (j, h, g)
    log("rollouts", f"{len(histories)} histories x {a.n} rollouts: {len(pending)} requests to run, {len(pieces)} reused")
    t0, done = time.time(), 0
    while engine.has_unfinished_requests():
        for output in engine.step():
            if not output.finished:
                continue
            j, h, g = pending[output.request_id]
            piece = request_piece(h, output, g * a.group, tokenizer, stops, think_end)
            pieces[(h, g)] = piece
            path = os.path.join(pieces_dir, f"{j}_{g}.pkl")
            with open(path + ".tmp", "wb") as f:
                pickle.dump(((h, g), piece), f)
            os.replace(path + ".tmp", path)
            done += 1
            if done % 20 == 0:
                log("rollouts", f"{done}/{len(pending)} requests done ({time.time() - t0:.0f} s)")
    write_outputs(
        a.out, histories, pieces, n_groups, {"K": a.top_k, "top_k": a.top_k, "top_p": a.top_p, "temperature": a.temperature}
    )
    shutil.rmtree(pieces_dir, ignore_errors=True)
    if peft_dir:
        shutil.rmtree(peft_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
