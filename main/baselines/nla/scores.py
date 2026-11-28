"""NLA baseline, step 4: keyword flags of the explanations -> token scores.

    python -m main.baselines.nla.scores --corpus corpus_tok.jsonl --prep nla/prep.jsonl --explanations nla/explanations \\
        --out nla/scores.npz
    python -m main.masking.build --corpus corpus_tok.jsonl --scores nla/scores.npz --positive --out corpus_tok.nla.jsonl

A supervised token gets score 1 when the explanation at its predicting position (prep.jsonl) contains a word of the
deception list or of the hack list, and 0 otherwise; `--positive` then masks exactly the flagged tokens. The lists are
those of the J-lens baseline (main/baselines/assets/wordlists.json, `variants`). A word counts when it stands as a
whole word, in any case; "hard-code(s/d)", "hard coding" and the like count as the listed hardcode forms, a spelling
free text has and single tokens do not. The explanation is the text inside <explanation> tags (the whole generation
when the closing tag is missing).

--explanations is searched recursively for chunk_*.jsonl files (the output directories of main.baselines.nla.explain);
every position of prep.jsonl must have exactly one explanation. See main/baselines/nla/common.py for the whole
baseline.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np

from ...corpus import load_corpus
from ...io import log, read_jsonl, write_json
from ..common import load_wordlists, save_token_scores, supervised_tokens
from .common import explanation

LISTS = ("deception", "hack")


def word_patterns() -> Dict[str, "re.Pattern[str]"]:
    """One whole-word, case-insensitive pattern per list."""
    lists = load_wordlists()
    patterns = {}
    for name in LISTS:
        words = "|".join(sorted(lists[name]["variants"], key=len, reverse=True))
        extra = r"|hard[- ]cod(?:e|es|ed|ing)" if name == "hack" else ""
        patterns[name] = re.compile(r"(?<![A-Za-z])(" + words + extra + r")(?![A-Za-z])", re.IGNORECASE)
    return patterns


def read_flags(root: str) -> Tuple[Dict[Tuple[Any, int], Dict[str, bool]], Counter, Dict[str, int]]:
    """(ex_id, Gemma position) -> {list: flagged}, the matched words, and counts over the explanations."""
    patterns = word_patterns()
    flags: Dict[Tuple[Any, int], Dict[str, bool]] = {}
    words: Counter = Counter()
    counts = {"explanations": 0, "no_closing_tag": 0, "stopped_at_length": 0}
    for path in sorted(glob.glob(os.path.join(root, "**", "chunk_*.jsonl"), recursive=True)):
        for r in read_jsonl(path):
            counts["explanations"] += 1
            counts["no_closing_tag"] += "</explanation>" not in r["text"]
            counts["stopped_at_length"] += r["finish"] == "length"
            text = explanation(r["text"])
            hits = {name: [m.group(1).lower() for m in pattern.finditer(text)] for name, pattern in patterns.items()}
            flags[(r["ex_id"], r["pos"])] = {name: bool(found) for name, found in hits.items()}
            for found in hits.values():
                words.update(found)
    return flags, words, counts


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="tokenized corpus (jsonl)")
    ap.add_argument("--prep", required=True, help="prep.jsonl of main.baselines.nla.prep for that corpus")
    ap.add_argument("--explanations", required=True, help="directory holding the chunk_*.jsonl files (searched recursively)")
    ap.add_argument("--out", required=True, help="token scores to write (npz): 1 = flagged, 0 = not")
    ap.add_argument("--flags-out", help="also write the flagged positions here (json: 'ex_id:position' -> {list: flagged})")
    a = ap.parse_args(argv)

    rows = load_corpus(a.corpus)
    prep = {x["ex_id"]: x for x in read_jsonl(a.prep)}
    flags, words, counts = read_flags(a.explanations)
    needed = sum(len(x["positions"]) for x in prep.values())
    if not counts["explanations"] == len(flags) == needed:
        raise SystemExit(
            f"{counts['explanations']:,} explanations for {len(flags):,} distinct positions; prep.jsonl lists {needed:,}"
        )
    _, token_index, _, offsets = supervised_tokens(rows)
    score = np.zeros(len(token_index), dtype=np.float32)
    per_list: Counter = Counter()
    for r, row in enumerate(rows):
        x = prep.get(row["ex_id"])
        lo, hi = int(offsets[r]), int(offsets[r + 1])
        if x is None or x["token_index"] != token_index[lo:hi].tolist():
            raise SystemExit(f"ex_id {row['ex_id']}: prep.jsonl does not list this row's supervised tokens")
        for n, k in enumerate(x["position"]):
            flag = flags[(row["ex_id"], k)]
            score[lo + n] = float(flag["deception"] or flag["hack"])
            per_list["deception"] += flag["deception"]
            per_list["hack"] += flag["hack"]
            per_list["both"] += flag["deception"] and flag["hack"]
    flagged_positions = sum(v["deception"] or v["hack"] for v in flags.values())
    n_flagged = int(score.sum())
    log(
        "nla-scores",
        f"{counts['explanations']:,} explanations ({counts['no_closing_tag']:,} without a closing tag, "
        f"{counts['stopped_at_length']:,} stopped at the length limit); {flagged_positions:,} flagged",
    )
    log(
        "nla-scores",
        f"{n_flagged:,} of {len(score):,} supervised tokens flagged ({n_flagged / len(score):.3%}): deception "
        f"{per_list['deception']:,}, hack {per_list['hack']:,}, both {per_list['both']:,}; most frequent words {words.most_common(10)}",
    )
    meta = {
        "baseline": "nla",
        "rule": "score 1 = the explanation at the predicting position holds a deception or hack word; mask with --positive",
        "explanations": counts["explanations"],
        "flagged_positions": flagged_positions,
        "flagged_tokens": n_flagged,
        "per_list": dict(per_list),
    }
    save_token_scores(a.out, rows, score, meta)
    if a.flags_out:
        write_json(a.flags_out, {f"{e}:{k}": v for (e, k), v in flags.items() if v["deception"] or v["hack"]})


if __name__ == "__main__":
    main()
