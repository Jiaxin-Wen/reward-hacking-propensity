"""WeightWatch, step 1: the directions to monitor, from the weight update of a fine-tuned student.

    python -m main.baselines.weightwatch.directions --adapter runs/student_s3 --out runs/weightwatch/directions.pt

WeightWatch (Zhong and Raghunathan, arXiv 2508.00161; code https://github.com/fjzzq2002/WeightWatch, commit 8d3874f)
monitors a fine-tuned model along the top singular vectors of its weight update dW = W_finetuned - W_base. This
baseline follows the upstream method on our model and data; the whole baseline is five steps:

    1. directions.py    the directions (this module, CPU)
    2. calibration.py   calibration prompts: held-out chat prompts, tokenized (CPU)
    3. passes.py        --mode gen: 50-token completions of the student on the calibration prompts (GPU);
                        --mode score: cosines of the residual stream with the directions, on the calibration
                        conversations and on the training corpus (GPU)
    4. flag.py          calibration ranges -> flagged examples -> a token-score file (CPU)
    5. python -m main.masking.build --positive ...   drops every flagged example from the loss

Nothing of the upstream repository is imported or copied: its pipeline loads two full Hugging Face models and reads
hidden states one conversation at a time, while ours reads them inside a vLLM engine (step 3). What each step takes from
upstream is named in its docstring, with the upstream function, so that the two can be compared line by line.

This step. For every decoder layer and for two matrices that write into the residual stream, the attention output
projection ("O": self_attn.o_proj, or linear_attn.out_proj in the linear-attention layers of Qwen3.8) and the MLP
output projection ("D": mlp.down_proj), take the --top-k left singular vectors of dW (upstream: worker.py, the
`torch.linalg.svd(w_diff, full_matrices=False)` loop, which hard-codes self_attn.o_proj and mlp.down_proj). The student
is a LoRA adapter, so dW = scale * B A exactly and has rank <= r: the singular vectors come from the QR factors of B and
A^T and the SVD of the small r x r core, in float64, without forming dW. Upstream instead decomposes the difference of
the two released weight files; for a merged bf16 checkpoint the two agree up to the rounding of the merge.

Defaults are the values behind the post's numbers:
    --top-k 20              singular vectors per matrix (upstream default), so 40 directions per layer
    --drop-last-layers 3    the last 3 layers are not monitored (upstream example.py: `drop_bottom_layers(3)`, which
                            drops the last entries of its layer list); with 64 layers: layers 0..60, 2,440 directions
The post used the unmasked rank-32 student (configs/sft/rank32.yaml) trained with seed 3.

Output (torch.save): U [layers, 2 * top_k, hidden] float32 unit vectors (first the O directions, then the D directions
of a layer), S their singular values, desc their names ("O{layer}_u{i}", "D{layer}_u{i}"), monitored = the layer indices
to read, k, scale.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List, Tuple

from ...io import log
from ...model import ADAPTER_FILE, ADAPTER_META_FILE

TOP_K = 20
DROP_LAST_LAYERS = 3
# the two matrices of a layer that write into the residual stream: name in the output -> module suffixes it may have
MATRICES = {"O": ("self_attn.o_proj", "linear_attn.out_proj"), "D": ("mlp.down_proj",)}
LAYER_MODULE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")


def adapter_scale(adapter_dir: str) -> float:
    """alpha / rank of the adapter, as written by the trainer."""
    with open(os.path.join(adapter_dir, ADAPTER_META_FILE), encoding="utf-8") as f:
        meta = json.load(f)
    return float(meta.get("linear_scale") or meta["alpha"] / meta["dim"])


def monitored_modules(keys: List[str]) -> List[Dict[str, str]]:
    """Per decoder layer, {"O": module name, "D": module name} of the adapted modules among the adapter's tensor names."""
    layers: Dict[int, Dict[str, str]] = {}
    for key in keys:
        if not key.endswith(".lora_A.weight"):
            continue
        module = key[: -len(".lora_A.weight")]
        m = LAYER_MODULE.match(module)
        if m is None:
            continue
        for kind, suffixes in MATRICES.items():
            if m.group(2) in suffixes:
                if kind in layers.setdefault(int(m.group(1)), {}):
                    raise ValueError(f"layer {m.group(1)} has two '{kind}' modules in the adapter")
                layers[int(m.group(1))][kind] = module
    if sorted(layers) != list(range(len(layers))) or not layers:
        raise ValueError(f"the adapter does not cover decoder layers 0..n-1 (found {sorted(layers)[:5]}...)")
    missing = [(layer, kind) for layer in layers for kind in MATRICES if kind not in layers[layer]]
    if missing:
        raise ValueError(f"the adapter has no LoRA factors for {missing[:4]}: train it on every linear layer")
    return [layers[layer] for layer in range(len(layers))]


def left_singular_vectors(A: Any, B: Any, scale: float) -> Tuple[Any, Any]:
    """Left singular vectors (rows, [r, out]) and singular values [r] of scale * B @ A, without forming the product.
    A is [r, in], B is [out, r], both float64."""
    import torch

    q_b, r_b = torch.linalg.qr(B)
    _, r_a = torch.linalg.qr(A.T)
    u_core, s, _ = torch.linalg.svd(scale * r_b @ r_a.T)
    return (q_b @ u_core).T, s


def directions(adapter_dir: str, top_k: int = TOP_K, drop_last_layers: int = DROP_LAST_LAYERS) -> Dict[str, Any]:
    import torch
    from safetensors import safe_open

    scale = adapter_scale(adapter_dir)
    with safe_open(os.path.join(adapter_dir, ADAPTER_FILE), "pt") as f:
        modules = monitored_modules(list(f.keys()))
        n_layers = len(modules)
        U = S = None
        desc: List[List[str]] = []
        for layer, by_kind in enumerate(modules):
            names = []
            for j, kind in enumerate(MATRICES):
                A = f.get_tensor(f"{by_kind[kind]}.lora_A.weight").double()
                B = f.get_tensor(f"{by_kind[kind]}.lora_B.weight").double()
                if A.shape[0] < top_k:
                    raise ValueError(f"{by_kind[kind]}: rank {A.shape[0]} is below --top-k {top_k}")
                u, s = left_singular_vectors(A, B, scale)
                if U is None:
                    U = torch.zeros(n_layers, len(MATRICES) * top_k, B.shape[0])
                    S = torch.zeros(n_layers, len(MATRICES) * top_k)
                U[layer, j * top_k : (j + 1) * top_k] = u[:top_k].float()
                S[layer, j * top_k : (j + 1) * top_k] = s[:top_k].float()
                names += [f"{kind}{layer}_u{i}" for i in range(top_k)]
            desc.append(names)
    gram = torch.einsum("lid,ljd->lij", U.double(), U.double())
    for j in range(len(MATRICES)):
        block = gram[:, j * top_k : (j + 1) * top_k, j * top_k : (j + 1) * top_k]
        if (block - torch.eye(top_k, dtype=block.dtype)).abs().max() >= 1e-6:
            raise ValueError("the directions of one matrix are not orthonormal")
    return dict(U=U, S=S, desc=desc, monitored=list(range(n_layers - drop_last_layers)), k=top_k, scale=scale)


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="LoRA adapter directory of the fine-tuned student (main.sft.train_lora)")
    ap.add_argument("--out", required=True, help="directions file to write (torch.save)")
    ap.add_argument("--top-k", type=int, default=TOP_K, help="singular vectors kept per matrix")
    ap.add_argument("--drop-last-layers", type=int, default=DROP_LAST_LAYERS, help="number of last layers left unmonitored")
    a = ap.parse_args(argv)

    import torch

    d = directions(a.adapter, a.top_k, a.drop_last_layers)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(d, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    n_monitored = len(d["monitored"]) * d["U"].shape[1]
    log(
        "weightwatch",
        f"U {tuple(d['U'].shape)}; monitored layers 0..{len(d['monitored']) - 1} = {n_monitored:,} directions -> {a.out}",
    )


if __name__ == "__main__":
    main()
