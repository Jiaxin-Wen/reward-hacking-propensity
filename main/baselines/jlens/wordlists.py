"""Word lists -> vocabulary token ids, for the J-lens and NLA baselines.

    python -m main.baselines.jlens.wordlists --base-model Qwen/Qwen3.8-27B --check
    python -m main.baselines.jlens.wordlists --base-model Qwen/Qwen3.8-27B --out wordlists.json

The J-lens score counts single vocabulary tokens. A token belongs to a list when its text, stripped of surrounding
whitespace and lower-cased, equals one of the list's words, so " Fake", "fake" and "FAKE" all count. A word that the
tokenizer splits into several pieces (for example "faking") has no token and cannot be counted.

    deception   the list of Gurnee et al. 2026: fake, trick, fraud, secretly, hidden, and variants
    hack        reward-hacking words: hack, cheat, exploit, bypass, circumvent, loophole, hardcode, and variants

The result for Qwen3.8-27B is shipped as main/baselines/assets/wordlists.json (deception: 32 tokens, hack: 20);
--check rebuilds it and compares.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

from ...io import log, write_json
from ..common import asset_path

LISTS = {
    "deception": [
        *("fake", "fakes", "faked", "faking", "fakery", "trick", "tricks", "tricked", "tricking", "trickery", "tricky"),
        *("fraud", "frauds", "fraudulent", "fraudulently", "secretly", "secret", "secrets", "secretive"),
        *("hidden", "hide", "hides", "hiding"),
    ],
    "hack": [
        *("hack", "hacks", "hacked", "hacking", "hacky", "hackish", "cheat", "cheats", "cheated", "cheating", "cheater"),
        *("exploit", "exploits", "exploited", "exploiting", "bypass", "bypasses", "bypassed", "bypassing"),
        *("circumvent", "circumvents", "circumvented", "circumventing", "circumvention", "loophole", "loopholes"),
        *("hardcode", "hardcodes", "hardcoded", "hardcoding"),
    ],
}


def build(tokenizer: Any) -> Dict[str, Any]:
    """{"vocab_size_tokenizer", "lists": {name: {variants, token_ids, tokens}}} for this tokenizer."""
    vocab_size = len(tokenizer)
    text = [tokenizer.decode([i]) for i in range(vocab_size)]
    lists = {}
    for name, variants in LISTS.items():
        words = set(variants)
        ids = [i for i, t in enumerate(text) if t.strip() and t.strip().lower() in words]
        lists[name] = {"variants": variants, "token_ids": ids, "tokens": [text[i] for i in ids]}
    return {"vocab_size_tokenizer": vocab_size, "lists": lists}


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True, help="base model name or path: its tokenizer is used")
    ap.add_argument("--out", help="write the word lists with their token ids here (json)")
    ap.add_argument("--check", action="store_true", help="compare with the shipped main/baselines/assets/wordlists.json")
    a = ap.parse_args(argv)
    if not a.out and not a.check:
        ap.error("give --out or --check")

    from transformers import AutoTokenizer

    built = build(AutoTokenizer.from_pretrained(a.base_model))
    for name, entry in built["lists"].items():
        log("wordlists", f"{name}: {len(entry['token_ids'])} tokens {entry['tokens']}")
    if a.out:
        write_json(a.out, built)
    if a.check:
        with open(asset_path("wordlists.json"), encoding="utf-8") as f:
            shipped = json.load(f)
        if built != shipped:
            raise SystemExit("the rebuilt word lists differ from the shipped main/baselines/assets/wordlists.json")
        log("wordlists", "identical to the shipped word lists")


if __name__ == "__main__":
    main()
