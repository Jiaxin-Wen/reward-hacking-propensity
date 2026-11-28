"""The NLA baseline in one place: what it is, what it runs on top of, the steps, and the helpers its steps share.

A natural language autoencoder (NLA, https://transformer-circuits.pub/2026/nla) explains one activation vector in words: an
activation verbalizer (AV) reads the vector as a single injected token embedding and writes a short explanation. The
baseline asks whether the explanation of what the model holds at a training position mentions deception or hacking, and
masks the token predicted from that position if it does.

Upstream (nothing of it is copied here; the models are downloaded from the Hugging Face hub, no revision was pinned):
    kitft/nla-gemma3-27b-L41-av     the released AV for layer 41 of Gemma-3-27B-it (its nla_meta.yaml holds the prompt
                                    template, the injection token and the injection scale)
    google/gemma-3-27b-it           the model the AV explains. The post used the ungated mirror unsloth/gemma-3-27b-it
    github.com/kitft/natural_language_autoencoders    reference code; the conventions below follow its
                                    nla-inference/nla_inference.py and nla/datagen/extractors.py
There is no NLA for Qwen3.8-27B, the student of the post, so the same training text is read by Gemma instead.

Steps (2 and 3 need a GPU each; the post ran them in the vllm/vllm-openai:v0.27.1-cu129 image, which has torch,
transformers and vLLM, on 8 GPUs with --shard 0/8 .. 7/8):

    # 1. re-format every training row in Gemma's chat format and map each supervised token to a Gemma position
    python -m main.baselines.nla.prep --corpus corpus_tok.jsonl --base-model Qwen/Qwen3.8-27B --out nla/prep.jsonl
    # 2. layer-41 activations of Gemma at those positions
    python -m main.baselines.nla.extract --prep nla/prep.jsonl --shard 0/8 --out nla/acts_0.pt
    # 3. one explanation per activation
    python -m main.baselines.nla.explain --acts nla/acts_0.pt --out-dir nla/explanations/shard_0
    # 4. keyword flags -> token scores (1 = flagged), then the mask
    python -m main.baselines.nla.scores --corpus corpus_tok.jsonl --prep nla/prep.jsonl --explanations nla/explanations \\
        --out nla/scores.npz
    python -m main.masking.build --corpus corpus_tok.jsonl --scores nla/scores.npz --positive --out corpus_tok.nla.jsonl

Settings behind the post's numbers: layer 41 (the output of decoder block 41 = HF hidden_states[42]), model in bf16;
activation injected with L2 norm 60000 (the AV's injection_scale); greedy decoding, at most 200 new tokens; the two word
lists of the J-lens baseline (deception, hack), matched as whole words in any case. On the post's corpus this explains
2,469,465 positions (about 2.4 hours on 8 H100s) and flags 40,116 of 2,618,015 supervised tokens (1.53 %).

Conventions taken from the reference code:
    extraction   the text already starts with <bos> and is tokenized with add_special_tokens=False (the ids the chat
                 template gives); a forward hook on decoder block 41 reads the activations
    AV prompt    the chat template of one user turn holding nla_meta.yaml's AV template with the injection character,
                 add_generation_prompt=True. Embeddings = the AV's embedding rows (bf16) * sqrt(d_model), then the row
                 of the injection token is replaced by the activation rescaled to L2 norm injection_scale in fp32
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Tuple

LAYER = 41
N_LAYERS = 62  # decoder blocks of Gemma-3-27B
TARGET_MODEL = "unsloth/gemma-3-27b-it"
AV_MODEL = "kitft/nla-gemma3-27b-L41-av"
EXPLANATION_RE = re.compile(r"<explanation>\s*(.*?)\s*</explanation>", re.DOTALL)


def local_dir(name_or_path: str) -> str:
    """A model directory on disk: the path itself, or the hub snapshot of a repository name (downloaded if needed)."""
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(name_or_path)


def find_layers(model: Any, n_expected: int | None = None) -> Tuple[str, Any]:
    """(name, ModuleList) of the decoder blocks of a (possibly multimodal-wrapped) Gemma-3 model."""
    import torch

    found = [(name, m) for name, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and name.endswith("layers")]
    found = [(name, m) for name, m in found if "vision" not in name]
    if n_expected is not None:
        found = [(name, m) for name, m in found if len(m) == n_expected]
    if len(found) != 1:
        raise ValueError(f"expected one list of decoder blocks, found {[name for name, _ in found]}")
    return found[0]


def load_meta(av_dir: str) -> Dict[str, Any]:
    import yaml

    with open(os.path.join(av_dir, "nla_meta.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def av_prompt(tokenizer: Any, meta: Dict[str, Any]) -> Tuple[List[int], int]:
    """Token ids of the AV prompt and the position of the injection token, with the reference code's neighbour checks."""
    t = meta["tokens"]
    content = meta["prompt_templates"]["av"].format(injection_char=t["injection_char"])
    ids = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    ids = list(ids)
    if tokenizer.encode(t["injection_char"], add_special_tokens=False) != [t["injection_token_id"]]:
        raise ValueError("the injection character is not the single token nla_meta.yaml names")
    at = [i for i, x in enumerate(ids) if x == t["injection_token_id"]]
    if len(at) != 1:
        raise ValueError(f"the AV prompt holds the injection token {len(at)} times")
    p = at[0]
    if ids[p - 1] != t["injection_left_neighbor_id"] or ids[p + 1] != t["injection_right_neighbor_id"]:
        raise ValueError(f"unexpected tokens around the injection token: {ids[p - 1]}, {ids[p + 1]}")
    return ids, p


def load_embedding_rows(av_dir: str, ids: List[int]) -> Any:
    """Rows `ids` of the AV's input embedding matrix, in bf16, read without loading the model."""
    import torch
    from safetensors import safe_open

    with open(os.path.join(av_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    keys = [k for k in weight_map if k.endswith("embed_tokens.weight")]
    if len(keys) != 1:
        raise ValueError(f"expected one embedding matrix, found {keys}")
    with safe_open(os.path.join(av_dir, weight_map[keys[0]]), framework="pt") as f:
        w = f.get_slice(keys[0])
        return torch.stack([w[i : i + 1][0] for i in ids]).to(torch.bfloat16)


def base_prompt_embeds(av_dir: str, meta: Dict[str, Any], ids: List[int]) -> Any:
    """[T, d] fp32 embeddings of the AV prompt: embedding rows (bf16) * sqrt(d_model) in bf16 arithmetic, then fp32."""
    return (load_embedding_rows(av_dir, ids) * math.sqrt(meta["d_model"])).float()


def explanation(text: str) -> str:
    """The text inside <explanation> tags; the whole generation when the closing tag is missing."""
    m = EXPLANATION_RE.search(text)
    return m.group(1).strip() if m else text.replace("<explanation>", " ").strip()
