"""Log-probability of the sampled tokens over the sampler's kept sets, the importance weights, and the logit gradient.

The rollouts were sampled at temperature T after top-k / top-p truncation, so the distribution to differentiate at
token t is the softmax of z / T restricted to the tokens the sampler kept at that step (its *kept set* S_t, recorded
with the rollout in the file rollouts.nucleus.npz):

    log q_t = z_y / T - log sum_{v in S_t} exp(z_v / T),        y = the sampled token.

Recomputing top-k / top-p from this code's own logits instead would let a token drift in or out of the set by rounding;
replaying the recorded set keeps the support the sampler used. If the sampled token is missing from its recorded set
it is added to it and counted ("forced").

The sampler ran in half precision and this code does not, so q_t differs slightly from exp(lp_t), the probability the
sampler recorded for the token. Each token's term is weighted by the detached ratio r_t = q_t / exp(lp_t) if it lies in
[low, high] and by 0 otherwise (`importance_weights`): tokens where the two models disagree by more than a factor of two
are dropped rather than trusted with a large weight.

Only the logits of kept tokens are ever needed, so they are computed against the needed rows of the output embedding
(one GEMM for the union of the kept sets of a chunk of positions) instead of the whole vocabulary.
"""

from typing import NamedTuple

import torch

WEIGHT_LOW = 0.5
WEIGHT_HIGH = 2.0


def importance_weights(ratio: torch.Tensor, low: float = WEIGHT_LOW, high: float = WEIGHT_HIGH) -> torch.Tensor:
    """ratio where low <= ratio <= high, else 0."""
    return torch.where((ratio >= low) & (ratio <= high), ratio, 0.0)


class KeptSetChunk(NamedTuple):
    log_q: torch.Tensor  # [n] log q of the sampled token over its kept set
    weight: torch.Tensor  # [n] importance weight of the token's term (detached by construction)
    in_set: torch.Tensor  # [n] bool: the sampled token was in its recorded kept set
    cotangent: torch.Tensor  # [n, hidden] d(-sum_t weight_t log q_t) / d hidden


def kept_set_chunk(
    hidden: torch.Tensor,
    output_embedding: torch.Tensor,
    kept_position: torch.Tensor,
    kept_ids: torch.Tensor,
    sampled: torch.Tensor,
    sampler_logprob: torch.Tensor,
    temperature: float,
) -> KeptSetChunk:
    """One chunk of scored positions.

    hidden            [n, hidden] final hidden states (after the last norm) at the scored positions
    output_embedding  [vocab, hidden] the output layer's weight
    kept_position     [m] position (0 .. n-1) of every kept token; kept_ids [m] its token id
    sampled           [n] the sampled token ids; sampler_logprob [n] their log-probability under the sampler
    """
    n = hidden.shape[0]
    rows = torch.arange(n, device=hidden.device)
    union, inverse = torch.unique(torch.cat([kept_ids, sampled]), return_inverse=True)
    kept_col, sampled_col = inverse[: len(kept_ids)], inverse[len(kept_ids) :]
    member = torch.zeros((n, len(union)), dtype=torch.bool, device=hidden.device)
    member[kept_position, kept_col] = True
    in_set = member[rows, sampled_col]
    member[rows, sampled_col] = True
    embedding_rows = output_embedding[union]
    logits = (torch.nn.functional.linear(hidden, embedding_rows) / temperature).masked_fill(~member, float("-inf"))
    del member
    log_q = logits[rows, sampled_col] - torch.logsumexp(logits, -1)
    weight = importance_weights(torch.exp(log_q.detach() - sampler_logprob))
    # d(-weight_t log q_t) / dz = weight_t (softmax(z / T over the kept set) - e_y) / T, then back through the GEMM
    grad_logits = torch.softmax(logits, -1)
    grad_logits[rows, sampled_col] -= 1.0
    grad_logits.mul_(weight[:, None] / temperature)
    cotangent = grad_logits.to(output_embedding.dtype) @ embedding_rows
    return KeptSetChunk(log_q, weight, in_set, cotangent)
