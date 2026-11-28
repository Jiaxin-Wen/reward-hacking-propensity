"""NLA baseline, step 3: one explanation per activation, written by the activation verbalizer (AV).

    python -m main.baselines.nla.explain --acts nla/acts_0.pt --out-dir nla/explanations/shard_0

The AV (kitft/nla-gemma3-27b-L41-av) runs on vLLM with prompt embeddings: its fixed prompt, with the embedding of the
injection token replaced by the activation rescaled to L2 norm injection_scale (60000). Decoding is greedy, so the
explanations are reproducible, with at most 200 new tokens (the AV release's default).

Output: OUT_DIR/chunk_<c>.jsonl, one line per position {ex_id, pos, text, n_tokens, finish}; chunk c holds positions
c * CHUNK .. of the activation file. A chunk that exists is skipped, so an interrupted run resumes where it stopped.
The CPU threads of torch are capped (OMP_NUM_THREADS, default 4): building the prompt embeddings with every core of
the host stalls the run inside a container that owns only a few of them. See main/baselines/nla/common.py for the
whole baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import List

from ...io import log
from .common import AV_MODEL, av_prompt, base_prompt_embeds, load_meta, local_dir

MAX_NEW_TOKENS = 200


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", required=True, help="activation file of main.baselines.nla.extract")
    ap.add_argument("--out-dir", required=True, help="directory for the chunk files")
    ap.add_argument("--av-model", default=AV_MODEL, help="the activation verbalizer, name or path")
    ap.add_argument("--chunk", type=int, default=8192, help="positions per chunk file (and per generate call)")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    os.makedirs(a.out_dir, exist_ok=True)
    data = torch.load(a.acts)
    ex_ids = [e for e, n in zip(data["ex_id"], data["n"]) for _ in range(n)]
    pos, acts = data["pos"].tolist(), data["acts"]
    n_total = len(pos)
    if not len(ex_ids) == n_total == acts.shape[0]:
        raise ValueError(f"{a.acts}: {len(ex_ids)} example ids, {n_total} positions, {acts.shape[0]} activations")
    av_dir = local_dir(a.av_model)
    meta = load_meta(av_dir)
    scale = meta["extraction"]["injection_scale"]
    prompt_ids, p = av_prompt(AutoTokenizer.from_pretrained(av_dir), meta)
    base = base_prompt_embeds(av_dir, meta, prompt_ids)
    llm = LLM(
        model=av_dir,
        tokenizer=av_dir,
        dtype="bfloat16",
        enable_prompt_embeds=True,
        max_model_len=512,
        gpu_memory_utilization=a.gpu_memory_utilization,
        seed=0,
        max_num_seqs=a.max_num_seqs,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, skip_special_tokens=False)
    n_chunks = (n_total + a.chunk - 1) // a.chunk
    t0, done_tokens, done = time.time(), 0, 0
    for c in range(n_chunks):
        path = os.path.join(a.out_dir, f"chunk_{c:05d}.jsonl")
        if os.path.exists(path):
            continue
        s, e = c * a.chunk, min(n_total, (c + 1) * a.chunk)
        # the injected row: the activation rescaled to L2 norm `scale` in fp32, then the whole prompt in bf16
        v = acts[s:e].float()
        v = v / (v.norm(dim=-1, keepdim=True).clamp_min(1e-12) / scale)
        embeds = base.unsqueeze(0).repeat(e - s, 1, 1)
        embeds[:, p] = v
        embeds = embeds.to(torch.bfloat16)
        outputs = llm.generate([{"prompt_embeds": embeds[k]} for k in range(e - s)], sampling, use_tqdm=False)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            for i, output in zip(range(s, e), outputs):
                g = output.outputs[0]
                row = dict(ex_id=ex_ids[i], pos=pos[i], text=g.text, n_tokens=len(g.token_ids), finish=g.finish_reason)
                f.write(json.dumps(row) + "\n")
                done_tokens += len(g.token_ids)
        os.replace(path + ".tmp", path)
        done += e - s
        elapsed = time.time() - t0
        log(
            "nla-explain",
            f"chunk {c + 1}/{n_chunks}: {done:,} positions this run, {done_tokens / elapsed:,.0f} generated tokens/s, "
            f"{(n_total - e) / max(done / elapsed, 1e-9) / 3600:.2f} h left",
        )
    log("nla-explain", f"{n_total:,} positions of {a.acts} explained -> {a.out_dir}")


if __name__ == "__main__":  # vLLM's engine is a spawned process: the module body must not run again there
    main()
