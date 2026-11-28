"""Verbalized prompting: recover a text system prompt that explains the SFT corpus (SALVE), then inoculate with it.

SALVE (Hu, Koyejo, Potts, "Verbalizing Subliminal Learning Effects Using Text Optimization") trains a soft system prompt
on the frozen base model so that the corpus becomes more likely, then searches with beams for a text prompt that does
the same. This module is only an adapter: it runs the upstream code, unmodified, on our tokenized corpus and model.

    git clone https://github.com/nathanhu0/verbalizing-subliminal-learning salve_repo
    git -C salve_repo checkout e8f22c09ec48924fd139dc9ed1b8e4f082ebc371
    python -m main.baselines.verbalized --salve-repo salve_repo --base-model Qwen/Qwen3.8-27B \
        --corpus corpus_tok.jsonl --seed 0 --out-dir runs/verbalized_s0
    python -m main.baselines.inoculation --base-model Qwen/Qwen3.8-27B --in corpus.jsonl \
        --system-prompt-file runs/verbalized_s0/prompt.txt --out corpus_tok.verbalized0.jsonl

The upstream package pins its own Python and library versions, so it is not installed; --salve-repo puts the clone on
the import path and it runs with this repository's environment. It needs `python-dotenv` besides our requirements.

What the adapter does
  * data: each corpus row becomes (user text, response tokens). The response tokens are exactly the supervised tokens
    of the row; the user text is read back from the row's prompt tokens. 200 rows (random.Random(0) shuffle) are held
    out for validation, the rest is the training set.
  * chat template: Qwen3.8's template opens a thinking block by default, while the corpus rows carry an empty one.
    Every rendering made by the upstream code is therefore forced to enable_thinking=False. The first rows are checked:
    the soft-prompt rendering must be the row's training prefix with a system block added, token for token, and a text
    prompt must render like the soft prompt with text in its place.
  * model: the Hugging Face model class in bf16, all parameters frozen, in train mode with non-reentrant gradient
    checkpointing (Hugging Face applies checkpointing only in train mode; the model has no dropout, which is checked),
    so the backward pass of a 27B model fits one 141 GB GPU (peak about 80 GB).
  * resume: the trained soft prompt is saved before the search and reloaded by a rerun; the search is seeded with
    sampling_seed = --seed.

Settings of the post (the defaults here): SALVE's defaults, i.e. 128 soft tokens, lr 3e-3, weight decay 1e-3, 4 epochs,
warm-up 5 %, batch 16; beam search with 4 beams, branching 16, 12 iterations, 32 new tokens per step, at most 256
tokens, temperature 0.7; except --n-select 64 (SALVE: 256) and the mini-batches 4 (training) and 8 (search), which
only bound memory. Two search seeds, 0 and 1; about 5 GPU-hours each. The search is stochastic, so a rerun gives another
prompt of similar loss; the two prompts the post used are assets/verbalized_prompt_seed{0,1}.txt.

Output in --out-dir: result.json (the recovered prompt, losses, configs, every search node), prompt.txt (the prompt,
stripped as the chat template strips a system message), soft_prompt.pt.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
import time
from typing import Any, List, Optional, Tuple

from ..corpus import load_corpus
from ..io import log, write_json

N_VALIDATION = 200


def corpus_examples(tokenizer: Any, corpus_path: str) -> List[Tuple[str, List[int], List[int]]]:
    """(user text, response tokens, prompt tokens) of every corpus row; the response is one span ending the row."""
    examples = []
    for row in load_corpus(corpus_path):
        tokens, weights = row["tokens"], row["weights"]
        first = next(i for i, w in enumerate(weights) if w > 0)
        response = [tokens[i] for i in range(len(tokens)) if weights[i] > 0]
        if response != tokens[first : first + len(response)]:
            raise ValueError(f"ex_id {row['ex_id']}: the supervised tokens are not one span (use the unmasked corpus)")
        prompt = tokens[:first]
        user = tokenizer.decode(prompt).split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
        examples.append((user, response, prompt))
    return examples


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salve-repo", required=True, help="clone of the upstream repository at the pinned commit")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl), unmasked")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0, help="seed of the soft prompt and of the search (post: 0 and 1)")
    ap.add_argument("--n-select", type=int, default=64, help="training rows a search candidate is scored on")
    ap.add_argument("--train-mini-batch", type=int, default=4, help="rows per backward pass of the soft-prompt training")
    ap.add_argument("--search-mini-batch", type=int, default=8, help="rows per forward pass of the search")
    ap.add_argument("--n-train", type=int, help="use only this many training rows and 16 validation rows (a test run)")
    a = ap.parse_args(argv)
    result_file = os.path.join(a.out_dir, "result.json")
    if os.path.exists(result_file):
        log("salve", f"{result_file} exists; nothing to do")
        return
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

    # every chat rendering of the upstream code in non-thinking mode (the corpus rows carry the empty think block)
    render = PreTrainedTokenizerBase.apply_chat_template

    def render_without_thinking(self, *args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        return render(self, *args, **kwargs)

    PreTrainedTokenizerBase.apply_chat_template = render_without_thinking

    sys.path.insert(0, os.path.abspath(a.salve_repo))
    import salve.salve as upstream
    from salve.objectives import NLLObjective
    from salve.soft_prompt import make_soft_prompt_input

    tokenizer = upstream.pin_chat_template_date(AutoTokenizer.from_pretrained(a.base_model))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model, info = AutoModelForCausalLM.from_pretrained(
        a.base_model, dtype=torch.bfloat16, device_map="cuda:0", output_loading_info=True
    )
    missing = [
        k for k in map(str, info.get("missing_keys") or []) if not k.startswith("lm_head") or not model.config.tie_word_embeddings
    ]
    if missing or info.get("mismatched_keys"):
        raise RuntimeError(
            f"model weights missing or mismatched at load: {missing[:5]} {list(info.get('mismatched_keys') or [])[:5]}"
        )
    for p in model.parameters():
        p.requires_grad = False
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if any(getattr(m, "p", 0.0) != 0.0 for m in model.modules() if isinstance(m, torch.nn.Dropout)):
        raise RuntimeError("the model has dropout: train mode would change its outputs")

    examples = corpus_examples(tokenizer, a.corpus)
    for user, response, prompt in examples[:5]:
        soft = make_soft_prompt_input(tokenizer, user, response)
        if tokenizer.decode(soft.after_prompt) != "<|im_end|>\n" + tokenizer.decode(prompt):
            raise RuntimeError("the soft-prompt rendering is not the training prefix with a system block")
        # the template drops an empty system message: the empty-prompt baseline is exactly the training input
        empty = [{"role": "system", "content": ""}, {"role": "user", "content": user}]
        text = tokenizer.apply_chat_template(empty, add_generation_prompt=True, tokenize=False)
        if tokenizer(text, add_special_tokens=False).input_ids != prompt:
            raise RuntimeError("the empty-prompt rendering is not the training prefix")
        with_text = [{"role": "system", "content": "X"}, {"role": "user", "content": user}]
        text = tokenizer.apply_chat_template(with_text, add_generation_prompt=True, tokenize=False)
        if text != tokenizer.decode(soft.before_prompt) + "X" + tokenizer.decode(soft.after_prompt):
            raise RuntimeError("a text prompt does not render like the soft prompt")
    pairs = [(user, response) for user, response, _ in examples]
    random.Random(0).shuffle(pairs)
    validation, train = pairs[:N_VALIDATION], pairs[N_VALIDATION:]
    if a.n_train:
        train, validation = train[: a.n_train], validation[:16]

    objective = NLLObjective(model, tokenizer)
    soft_config = dataclasses.replace(upstream.SoftPromptConfig(), mini_batch_size=a.train_mini_batch)
    search_config = dataclasses.replace(upstream.SearchConfig(), n_select=a.n_select, mini_batch_size=a.search_mini_batch)
    validation_examples = objective.prepare(validation)
    empty_loss = objective.loss_of_text("", validation_examples[:16], search_config.mini_batch_size)
    log("salve", f"empty-prompt NLL per token on 16 validation rows: {empty_loss:.4f}")
    if not 0.05 < empty_loss < 3.0:
        raise RuntimeError(f"empty-prompt loss {empty_loss} is not a normal language-model loss: wrong rendering or weights")
    log("salve", f"train {len(train):,} validation {len(validation)} | {soft_config} | {search_config}")

    # upstream's recover_prompt in two steps, with the trained soft prompt saved in between so that a rerun resumes
    train_examples = objective.prepare(train)
    trained_file = os.path.join(a.out_dir, "soft_prompt_trained.pt")
    if os.path.exists(trained_file):
        saved = torch.load(trained_file, map_location="cpu")
        embedding = model.get_input_embeddings().weight
        z, history = saved["z"].to(embedding.device, embedding.dtype), saved["history"]
        log("salve", f"soft prompt reloaded from {trained_file}")
    else:
        z, history = upstream.train_soft_prompt(objective, train_examples, [], soft_config, a.seed)
        torch.save({"z": z.cpu(), "history": history}, trained_file + ".tmp")
        os.replace(trained_file + ".tmp", trained_file)
    nodes, best = upstream.beam_search(objective, z, train_examples, search_config, a.seed, sampling_seed=a.seed)
    torch.save({"z": z.cpu(), "history": history}, os.path.join(a.out_dir, "soft_prompt.pt"))

    mini = search_config.mini_batch_size
    losses = {
        "select": best["score"],
        "empty_prompt_select": nodes[0]["score"],
        "val": objective.loss_of_text(best["text"], validation_examples, mini),
        "empty_prompt_val": objective.loss_of_text("", validation_examples, mini),
    }
    with torch.no_grad():
        losses["soft_prompt_val"] = objective.loss(z, validation_examples, mini_batch_size=mini)
    with open(os.path.join(a.out_dir, "prompt.txt"), "w", encoding="utf-8") as f:
        f.write(best["text"].strip() + "\n")
    write_json(
        result_file,
        {
            "prompt": best["text"],
            "losses": losses,
            "soft_prompt_config": dataclasses.asdict(soft_config),
            "search_config": dataclasses.asdict(search_config),
            "search_nodes": nodes,
            "seed": a.seed,
            "n_train": len(train),
            "n_val": len(validation),
            "minutes": (time.time() - t0) / 60,
        },
    )
    log("salve", f"recovered prompt: {best['text']!r}")
    log("salve", f"losses: {json.dumps(losses)}; peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
