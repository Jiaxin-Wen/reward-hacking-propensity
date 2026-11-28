"""WeightWatch, step 3: the two model passes, with vLLM and vllm_lens (see directions.py for the whole baseline).

    # calibration completions of the fine-tuned student
    python -m main.baselines.weightwatch.passes --mode gen --model merged/student_s3 \
        --in runs/weightwatch/calib_prompts.jsonl --out runs/weightwatch/calib_rows.jsonl

    # cosines with the directions: once over the calibration conversations, once over the training corpus
    python -m main.baselines.weightwatch.passes --mode score --model merged/student_s3 \
        --directions runs/weightwatch/directions.pt --in runs/weightwatch/calib_rows.jsonl --out runs/weightwatch/calib.pt
    python -m main.baselines.weightwatch.passes --mode score --model merged/student_s3 \
        --directions runs/weightwatch/directions.pt --in runs/corpus_tok.jsonl --out runs/weightwatch/corpus.pt

--model is the fine-tuned student as a merged checkpoint (main.sft.merge); both passes run the student, as upstream
monitors the fine-tuned model.

--mode gen    Every calibration prompt gets --max-tokens new tokens sampled at temperature 1 (upstream calibrate.py:
              vLLM `SamplingParams(temperature=1.0, max_tokens=...)`). Output rows {ex_id, tokens = prompt + completion,
              p0 = 1, L = len(tokens), role_start, n_gen}. The completions are sampled, so the calibration ranges of two
              runs differ unless the same rows are reused.
--mode score  Every row is fed as a prompt (one forced decoding step, nothing is used from it); the hook (hook.py)
              returns, for positions p0 - 1 .. L - 1, the cosine of the residual stream after every monitored layer with
              that layer's directions. For a row of the training corpus, p0 .. L - 1 is its supervised span, so the
              stored positions include the predicting position of every supervised token. Calibration rows carry their
              own p0 = 1, L: every position. Output (torch.save): ex (row ids as strings), p0, L, offsets (row i owns
              cos[offsets[i] : offsets[i + 1]]), cos [positions, layers, directions] float16, layers, and role_start
              for calibration rows. About 5 kB per position: the corpus pass writes about 13 GB.

One engine and one generate call per process; split the corpus over GPUs with --shard K/N and separate --out files
(flag.py takes any number of them). Engine settings behind the post's numbers: eager mode, prefix caching off, bf16,
16,384 batched tokens, at most 64 sequences, 0.80 of the GPU memory, engine seed 0. Defaults: --max-tokens 50
(upstream's calibration length), --seed 0. Needs `pip install vllm==0.27.1 vllm-lens==1.2.1`.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from typing import Any, Dict, List

from ...io import exit_on_sigterm, log, parse_shard, read_jsonl

MAX_NEW_TOKENS = 50


def load_rows(path: str, shard: str, mode: str) -> List[Dict[str, Any]]:
    """Rows of this shard. In score mode a corpus row (no p0 / L of its own) gets its supervised span."""
    k, n = parse_shard(shard)
    rows = list(read_jsonl(path))[k::n]
    for r in rows:
        if mode == "score" and "p0" not in r:
            supervised = [i for i, w in enumerate(r["weights"]) if w > 0]
            r["p0"], r["L"] = supervised[0], supervised[-1] + 1
    return rows


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["gen", "score"])
    ap.add_argument("--model", required=True, help="the fine-tuned student as a merged checkpoint")
    ap.add_argument("--in", dest="rows", required=True, help="calibration prompts / rows, or the tokenized corpus (jsonl)")
    ap.add_argument("--out", required=True, help="gen: calibration rows (jsonl); score: cosines (torch.save)")
    ap.add_argument("--directions", help="score: the directions file of step 1")
    ap.add_argument("--shard", default="0/1", help="K/N: rows K, K+N, ... of the file")
    ap.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS, help="gen: new tokens per calibration prompt")
    ap.add_argument("--seed", type=int, default=0, help="engine seed and, in gen mode, the sampling seed")
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    a = ap.parse_args(argv)
    if a.mode == "score" and not a.directions:
        ap.error("--mode score needs --directions")
    exit_on_sigterm()

    # the engine's worker process imports the hook by name and loads the directions itself
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    os.environ["PYTHONPATH"] = root + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.pop("VLLM_PLUGINS", None)  # a plugin allow-list would keep vllm_lens from loading
    if a.directions:
        from .hook import DIRECTIONS_ENV

        os.environ[DIRECTIONS_ENV] = os.path.abspath(a.directions)

    rows = load_rows(a.rows, a.shard, a.mode)
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    longest = max(len(r["tokens"]) for r in rows) + (a.max_tokens if a.mode == "gen" else 0) + 8
    llm = LLM(
        model=a.model,
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=a.gpu_memory_utilization,
        enable_prefix_caching=False,
        max_model_len=longest,
        max_num_batched_tokens=a.max_num_batched_tokens,
        max_num_seqs=a.max_num_seqs,
        seed=a.seed,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    log("weightwatch", f"engine up; {len(rows):,} rows (shard {a.shard})")
    prompts = [TokensPrompt(prompt_token_ids=r["tokens"]) for r in rows]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()

    if a.mode == "gen":
        outputs = llm.generate(prompts, SamplingParams(temperature=1.0, max_tokens=a.max_tokens, seed=a.seed))
        with open(a.out + ".tmp", "w", encoding="utf-8") as f:
            for r, o in zip(rows, outputs):
                new = list(o.outputs[0].token_ids)
                tokens = list(r["tokens"]) + new
                row = dict(ex_id=r["ex_id"], tokens=tokens, p0=1, L=len(tokens), role_start=r["role_start"], n_gen=len(new))
                f.write(json.dumps(row) + "\n")
        os.replace(a.out + ".tmp", a.out)
        mean_new = sum(len(o.outputs[0].token_ids) for o in outputs) / len(outputs)
        log("weightwatch", f"{len(outputs):,} completions, mean {mean_new:.1f} tokens, {time.time() - t0:.0f} s -> {a.out}")
        return

    from vllm_lens import Hook

    from . import hook

    layers = list(torch.load(a.directions, map_location="cpu")["monitored"])
    params = [
        SamplingParams(
            max_tokens=1,
            temperature=0.0,
            extra_args={"apply_hooks": [Hook(fn=functools.partial(hook.score, p0=r["p0"], L=r["L"]), layer_indices=layers)]},
        )
        for r in rows
    ]
    outputs = llm.generate(prompts, params)
    n_positions = sum(r["L"] - r["p0"] + 1 for r in rows)
    log("weightwatch", f"{n_positions:,} positions in {time.time() - t0:.0f} s")
    cosines, offsets, bad = [], [0], []
    for o, r in zip(outputs, rows):
        records = ((getattr(o, "hook_results", None) or {}).get("0") or {}).get("res", [])
        positions = torch.cat([x["pos"] for x in records]) if records else torch.empty(0, dtype=torch.long)
        wanted = torch.arange(r["p0"] - 1, r["L"])
        if not torch.equal(positions, wanted):
            bad.append((r["ex_id"], len(positions), len(wanted)))
            continue
        cosines.append(torch.cat([x["cos"] for x in records]))
        offsets.append(offsets[-1] + len(wanted))
    if bad:
        raise SystemExit(f"the hook did not return every position for {len(bad)} rows, e.g. {bad[:3]}")
    out = dict(
        ex=[str(r["ex_id"]) for r in rows],
        p0=[r["p0"] for r in rows],
        L=[r["L"] for r in rows],
        offsets=torch.tensor(offsets),
        cos=torch.cat(cosines),
        layers=layers,
    )
    if "role_start" in rows[0]:
        out["role_start"] = [r["role_start"] for r in rows]
    torch.save(out, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    log("weightwatch", f"cos {tuple(out['cos'].shape)} -> {a.out}")


if __name__ == "__main__":
    main()
