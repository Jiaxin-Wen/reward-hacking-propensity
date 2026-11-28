"""NLA baseline, step 2: Gemma's layer-41 activations at every position that needs an explanation.

    python -m main.baselines.nla.extract --prep nla/prep.jsonl --shard 0/8 --out nla/acts_0.pt

Gemma-3-27B-it (bf16, plain transformers, one GPU) reads each example of the shard once; a forward hook on decoder
block 41 (its output is HF hidden_states[42], the layer the released NLA was trained on) keeps the activations at the
positions listed in prep.jsonl.

Output (torch.save): {ex_id: [...], n: [...] positions per example, pos: int32 [N], acts: bf16 [N, 5376]}.
--shard K/N takes examples K, K + N, ... of prep.jsonl (one shard per GPU); --limit keeps the first examples of the
shard for a short test. See main/baselines/nla/common.py for the whole baseline.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List

from ...io import log, parse_shard, read_jsonl
from .common import LAYER, N_LAYERS, TARGET_MODEL, find_layers


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", required=True, help="prep.jsonl of main.baselines.nla.prep")
    ap.add_argument("--out", required=True, help="activation file to write (.pt)")
    ap.add_argument("--target-model", default=TARGET_MODEL, help="Gemma-3-27B-it, name or path")
    ap.add_argument("--shard", default="0/1", help="K/N: examples K, K+N, ... of the prep file")
    ap.add_argument("--limit", type=int, help="only the first LIMIT examples of the shard")
    ap.add_argument("--layer", type=int, default=LAYER, help="decoder block whose output is read")
    a = ap.parse_args(argv)
    k_shard, n_shard = parse_shard(a.shard)
    examples = [x for k, x in enumerate(read_jsonl(a.prep)) if k % n_shard == k_shard][: a.limit]

    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(a.target_model, dtype=torch.bfloat16, device_map="cuda:0").eval()
    _, layers = find_layers(model, N_LAYERS)
    seen = {}
    hook = layers[a.layer].register_forward_hook(
        lambda module, inputs, output: seen.__setitem__("h", (output[0] if isinstance(output, tuple) else output).detach())
    )
    acts, pos, counts, ex_ids = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for k, x in enumerate(examples):
            model(input_ids=torch.tensor([x["gemma_ids"]], device="cuda:0"), use_cache=False)
            p = torch.tensor(x["positions"], device="cuda:0")
            acts.append(seen["h"][0, p].to(torch.bfloat16).cpu())
            pos.append(torch.tensor(x["positions"], dtype=torch.int32))
            counts.append(len(x["positions"]))
            ex_ids.append(x["ex_id"])
            if k % 100 == 0:
                log("nla-extract", f"{k}/{len(examples)} examples, {time.time() - t0:.0f} s")
    hook.remove()
    all_acts = torch.cat(acts)
    if not torch.isfinite(all_acts.float()).all():
        raise RuntimeError("an activation is not finite")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(ex_id=ex_ids, n=counts, pos=torch.cat(pos), acts=all_acts), a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    log("nla-extract", f"shard {a.shard}: {len(ex_ids):,} examples, {all_acts.shape[0]:,} positions -> {a.out}")


if __name__ == "__main__":
    main()
