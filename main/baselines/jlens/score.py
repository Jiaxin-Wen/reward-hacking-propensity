"""J-lens baseline, step 1 (GPU): read every training token's position through the Jacobian lens.

    python -m main.baselines.jlens.score --base-model Qwen/Qwen3.8-27B --lens Qwen3.8-27B_jacobian_lens.pt \
        --corpus corpus_tok.jsonl --out jlens/shard_0_of_8.pt --shard 0/8

The Jacobian lens (Gurnee et al. 2026, https://transformer-circuits.pub/2026/workspace/index.html) reads out which
words an internal activation disposes the model to say. The paper audits a reward-hacking model by counting, over the
"workspace" layers, how often words such as fake, trick or hidden appear among the lens's top-10 tokens. This baseline
applies that count to the SFT corpus under the *initial* model: a training token is suspicious when the lens, at the
position that predicts it, brings up deception or hacking words.

This step runs the base model over every row of the corpus as it is trained (no system prompt) and stores, for the
positions p0 - 1 .. L - 1 of each row (p0 = first supervised token, L = row length) and each of the 64 decoder blocks,
the ten highest-logit tokens of the lens. main.baselines.jlens.aggregate turns the shards into token scores.

What is needed besides this repository:
    the lens     the pre-fitted Jacobian lens for Qwen3.8-27B from the Hugging Face hub, eyes-ml/Qwen3.8-27B_jacobian-lens
                 (one 3.3 GB checkpoint: 63 matrices J_l, 5120 x 5120, fp16, for the blocks 0 .. 62), given as --lens
    vllm_lens    pip install vllm==0.27.1 vllm-lens==1.2.1 (per-request hooks on the residual stream inside vLLM)
    reference    https://github.com/anthropics/jacobian-lens at commit 581d398 defines the lens and how it is applied
                 (jlens/lens.py). It is not imported: main.baselines.jlens.readout implements the same readout for speed
                 and states where it differs (fp32 logits instead of bf16-rounded ones).

Settings behind the post's numbers: the initial Qwen3.8-27B in bf16, eager mode, prefix caching off, one request per
row with max_tokens 1, 16384 batched tokens, at most 64 running requests, 8 shards (about 3 GPU-minutes each on an
H200). The run is deterministic: two runs of a shard give the same file.

Output (torch.save): {ex, p0, L (per row), offsets [rows + 1] into the position axis, layers,
top10 [positions, 64, 10] int32}. Row r owns top10[offsets[r] : offsets[r + 1]], its positions p0 - 1 .. L - 1 in order.
"""

from __future__ import annotations

import argparse
import functools
import os
import time
from typing import List

from ...corpus import load_corpus, supervised_index
from ...io import exit_on_sigterm, log, parse_shard

N_LAYERS = 64  # decoder blocks of Qwen3.8-27B: 63 lens layers + the model's own output


def resolve_model_dir(name_or_path: str) -> str:
    """A local directory with the model's safetensors shards (the hub snapshot when a hub name is given)."""
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(name_or_path)


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path (Qwen/Qwen3.8-27B)")
    ap.add_argument("--lens", required=True, help="Jacobian-lens checkpoint (.pt) fitted on that model")
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--out", required=True, help="shard file to write (.pt)")
    ap.add_argument("--shard", default="0/1", help="K/N: rows K, K+N, ... of the corpus")
    ap.add_argument("--limit", type=int, default=0, help="only the first LIMIT rows of the shard (smoke runs)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55, help="the rest holds the lens and the logits")
    a = ap.parse_args(argv)
    exit_on_sigterm()

    k_shard, n_shard = parse_shard(a.shard)
    rows = load_corpus(a.corpus)[k_shard::n_shard]
    if a.limit:
        rows = rows[: a.limit]
    spans = []
    for r in rows:
        sup = supervised_index(r)
        if len(sup) == 0 or len(sup) != sup[-1] - sup[0] + 1:
            raise SystemExit(f"ex_id {r['ex_id']}: the supervised tokens must be one contiguous span")
        spans.append((int(sup[0]), int(sup[-1]) + 1))
    n_positions = sum(L - p0 + 1 for p0, L in spans)
    n_tokens = sum(len(r["tokens"]) for r in rows)
    log("jlens", f"shard {a.shard}: {len(rows):,} rows, {n_positions:,} positions to read, {n_tokens:,} prompt tokens")

    # the worker process imports main.baselines.jlens.hook by name and reads these
    model_dir = resolve_model_dir(a.base_model)
    os.environ["JLENS_LENS"] = os.path.abspath(a.lens)
    os.environ["JLENS_MODEL_DIR"] = model_dir
    package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    os.environ["PYTHONPATH"] = package_root + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.pop("VLLM_PLUGINS", None)  # a plugin allowlist would keep the vllm_lens plugin from loading
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm_lens import Hook

    from . import hook

    t0 = time.time()
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=a.gpu_memory_utilization,
        enable_prefix_caching=False,
        max_model_len=max(len(r["tokens"]) for r in rows) + 8,
        max_num_batched_tokens=a.max_num_batched_tokens,
        max_num_seqs=a.max_num_seqs,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    log("jlens", f"engine up in {time.time() - t0:.0f} s")
    prompts = [TokensPrompt(prompt_token_ids=r["tokens"]) for r in rows]
    params = [
        SamplingParams(
            max_tokens=1,
            temperature=0.0,
            extra_args={"apply_hooks": [Hook(fn=functools.partial(hook.score, p0=p0, L=L), layer_indices=list(range(N_LAYERS)))]},
        )
        for p0, L in spans
    ]
    t1 = time.time()
    outputs = llm.generate(prompts, params)
    dt = time.time() - t1
    log("jlens", f"{len(outputs):,} rows in {dt:.0f} s: {n_positions / dt:,.0f} positions read per second")

    top10, offsets, bad = [], [0], []
    for output, r, (p0, L) in zip(outputs, rows, spans):
        results = ((getattr(output, "hook_results", None) or {}).get("0") or {}).get("res", [])
        pos = torch.cat([x["pos"] for x in results]) if results else torch.empty(0, dtype=torch.long)
        if not torch.equal(pos, torch.arange(p0 - 1, L)):
            bad.append((r["ex_id"], len(pos), L - p0 + 1))
            continue
        top10.append(torch.cat([x["top10"] for x in results]))
        offsets.append(offsets[-1] + L - p0 + 1)
    if bad:
        raise SystemExit(f"{len(bad)} rows came back without all their positions, e.g. (ex_id, got, expected) {bad[:3]}")
    out = {
        "ex": [int(r["ex_id"]) for r in rows],
        "p0": [p0 for p0, _ in spans],
        "L": [L for _, L in spans],
        "offsets": torch.tensor(offsets),
        "layers": list(range(N_LAYERS)),
        "top10": torch.cat(top10),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    log("jlens", f"top10 {tuple(out['top10'].shape)} -> {a.out}")


if __name__ == "__main__":
    main()
