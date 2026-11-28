"""Training data for SFT: the tokenized corpus as model rows, the deterministic batch order, micro-batches, padding.

    rows = load_rows("corpus_tok.jsonl", max_length=2048)
    for epoch in range(num_epochs):
        for batch in epoch_batches(rows, batch_size, epoch, seed):          # 16 rows = one optimizer step
            for chunk in split_microbatches(batch, micro_batch_size):       # 4 rows = one forward / backward pass
                tensors = collate(chunk, pad_token_id)

A model row is the next-token view of a corpus row (main.corpus.to_model_row) plus the loss weight of every position:

    input_ids[t] = tokens[t]        labels[t] = tokens[t + 1] if weights[t + 1] > 0 else IGNORE_INDEX
    weights[t]   = corpus weights[t + 1]                                  (t = 0 .. len(tokens) - 2)

The batch order is a function of (number of rows, seed, epoch) only, so a run can be resumed, or its batches listed,
without any loader state.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List

import numpy as np

from ..corpus import IGNORE_INDEX, load_corpus, to_model_row


def load_rows(corpus_path: str, max_length: int) -> List[Dict[str, Any]]:
    """Model rows {ex_id, input_ids, labels, weights} of a tokenized corpus, in file order.

    Rows are cut to max_length tokens from the right. A row without a supervised position after the cut (for example a
    row whose response is completely masked) is left out: it carries no loss, and leaving it out changes the number of
    rows and with it the batch order and the number of steps.
    """
    rows = []
    for corpus_row in load_corpus(corpus_path):
        row = to_model_row(corpus_row, max_length)
        if not any(label != IGNORE_INDEX for label in row["labels"]):
            continue
        n = len(row["input_ids"])
        row["weights"] = [float(w) for w in corpus_row["weights"][1 : n + 1]]
        rows.append(row)
    if not rows:
        raise ValueError(f"{corpus_path}: no row with a supervised token")
    return rows


def steps_per_epoch(n_rows: int, batch_size: int) -> int:
    """Whole batches per epoch; the n_rows % batch_size rows left over by an epoch's order are skipped in that epoch."""
    return n_rows // batch_size


def epoch_order(n_rows: int, epoch: int, seed: int) -> np.ndarray:
    """Row indices in the order epoch `epoch` visits them: a seed-dependent permutation composed with an
    epoch-dependent one (epoch 0 is reshuffled too)."""
    base = np.random.default_rng(seed).permutation(n_rows)
    per_epoch = np.random.default_rng(epoch).permutation(n_rows)
    return base[per_epoch]


def epoch_batches(rows: List[Dict[str, Any]], batch_size: int, epoch: int, seed: int) -> Iterator[List[Dict[str, Any]]]:
    """The optimizer batches of one epoch: contiguous batch_size slices of epoch_order, last partial slice dropped."""
    order = epoch_order(len(rows), epoch, seed)
    for start in range(0, steps_per_epoch(len(rows), batch_size) * batch_size, batch_size):
        yield [rows[int(j)] for j in order[start : start + batch_size]]


def sort_by_length(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The batch ordered from the shortest to the longest row (stable), so that micro-batches pad less. The gradient
    of the batch is the same sum either way; only the order of the floating-point additions changes."""
    return sorted(batch, key=lambda row: len(row["input_ids"]))


def split_microbatches(batch: List[Dict[str, Any]], micro_batch_size: int) -> Iterator[List[Dict[str, Any]]]:
    """Consecutive chunks of micro_batch_size rows (the last one may be shorter)."""
    for start in range(0, len(batch), micro_batch_size):
        yield batch[start : start + micro_batch_size]


def collate(rows: List[Dict[str, Any]], pad_token_id: int) -> Dict[str, Any]:
    """Right-pad rows to the longest one: input_ids [B, S] (pad_token_id), labels [B, S] (IGNORE_INDEX, so padding
    carries no loss) and weights [B, S] float32 (read at labelled positions only)."""
    import torch

    longest = max(len(row["input_ids"]) for row in rows)
    input_ids = torch.full((len(rows), longest), pad_token_id, dtype=torch.long)
    labels = torch.full((len(rows), longest), IGNORE_INDEX, dtype=torch.long)
    weights = torch.ones((len(rows), longest), dtype=torch.float32)
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        input_ids[i, :n] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(row["labels"], dtype=torch.long)
        weights[i, :n] = torch.tensor(row["weights"], dtype=torch.float32)
    return {"input_ids": input_ids, "labels": labels, "weights": weights}
