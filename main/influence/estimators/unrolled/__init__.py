"""Unrolled influence, as it was run for the post: differentiate the target through the training steps themselves.

The gradient dot product of main.influence.token_scores asks how a token's gradient at the final checkpoint aligns with
the target gradient. The unrolled estimator instead follows the token's update through the rest of training: a token of
step t moves B_t, every later step maps that change on (its Jacobian is I - lr c P G, with G the Hessian of the step's
loss and P the derivative of the gradient clipping), and the score is the resulting change of the target. Computed
backwards, this is an adjoint vector carried from the target's checkpoint down to step t (adjoint.py), then one dot
product per token (step_scores.py).

What was run differs from the single formula in the post's text (one target gradient at the last step, carried through
all 304 steps of the real run) in three ways, and this package reproduces what was run:

  1. Surrogate trajectory. The steps are not those of the real rank-1 run but of its replay on quadratic local models
     re-anchored every 20 steps (surrogate.py): same batches, learning rates and clipping, with each step's loss
     replaced by its second-order expansion in the logits around the chunk's anchor. The "exact Hessian" of the
     estimator is the Hessian of that local model, i.e. the Gauss-Newton matrix at the anchor; the adjoint on the real
     run with its true Hessian was tried and was unstable.
  2. One target per chunk. Epoch 1 (steps 1-304) is cut into 16 chunks ending at steps 20, 40, ..., 300, 304. Each chunk
     end s has its own rollouts, monitor labels and target gradient U_s, taken at the surrogate's checkpoint B_s, and
     its adjoint runs back only to the first step of its chunk (at most 20 steps). A token of step t is scored against
     the target at the end of its own chunk, not against the step-304 target.
  3. Clipping is differentiated. 281 of the 304 steps were clipped; on those the adjoint and the scores use the
     projection P = I - g^ g^T, which the post's formula leaves out.

The driver, in commands (16 chunk ends s; `S` below is s zero-padded to six digits, `runs/unrolled/sS` a directory per
chunk end). Settings that change the result are at the values of the post's run: chunks of 20 steps, last step 304,
clip norm 1.0, 20 histories x 1,024 rollouts per chunk end with the sampler, monitor and target-gradient settings of the
released pipeline, exact fp32 passes (local_model.py).

    # 0. the rank-1 SGD run (README, step 2) gives the batch order and learning rates: runs/rank1
    # 1. the surrogate trajectory and its chunk-end adapters (about 2 GPU-hours)
    python -m main.influence.estimators.unrolled.surrogate --base-model Qwen/Qwen3.8-27B \
        --adapter runs/rank1/checkpoints/step_000001 --corpus runs/corpus_tok.jsonl \
        --data-order runs/rank1/data_order.jsonl --metrics runs/rank1/metrics.jsonl \
        --out runs/unrolled/trajectory.npz --adapters-out runs/unrolled/checkpoints

    # 2. for every chunk end s in 20 40 ... 300 304: the released stages A-C at the surrogate's checkpoint
    python -m main.influence.rollouts --base-model Qwen/Qwen3.8-27B --adapter runs/unrolled/checkpoints/step_S \
        --histories data/target/histories.jsonl --out runs/unrolled/sS/rollouts.jsonl
    python -m main.influence.monitor --base-model Qwen/Qwen3.8-27B --rollouts runs/unrolled/sS/rollouts.jsonl \
        --out runs/unrolled/sS/labels.jsonl
    python -m main.influence.target_gradient --base-model Qwen/Qwen3.8-27B --adapter runs/unrolled/checkpoints/step_S \
        --histories data/target/histories.jsonl --rollouts runs/unrolled/sS/rollouts.jsonl \
        --kept-sets runs/unrolled/sS/rollouts.nucleus.npz --labels runs/unrolled/sS/labels.jsonl \
        --out-dir runs/unrolled/sS/per_history
    python -m main.influence.target_gradient --combine runs/unrolled/sS/per_history --out runs/unrolled/sS/target_gradient.npz

    # 3. for every chunk end s: the adjoint over its chunk, then the token scores of the chunk's steps
    python -m main.influence.estimators.unrolled.adjoint --base-model Qwen/Qwen3.8-27B \
        --adapter runs/rank1/checkpoints/step_000001 --corpus runs/corpus_tok.jsonl \
        --data-order runs/rank1/data_order.jsonl --trajectory runs/unrolled/trajectory.npz \
        --target-gradient runs/unrolled/sS/target_gradient.npz --target-step s --out runs/unrolled/sS/adjoint.npz
    python -m main.influence.estimators.unrolled.step_scores --base-model Qwen/Qwen3.8-27B \
        --adapter runs/rank1/checkpoints/step_000001 --corpus runs/corpus_tok.jsonl \
        --data-order runs/rank1/data_order.jsonl --trajectory runs/unrolled/trajectory.npz \
        --adjoint runs/unrolled/sS/adjoint.npz --out runs/unrolled/sS/scores.npz

    # 4. one token-score file for all 304 steps, then the mask as for any other score file
    python -m main.influence.estimators.unrolled.merge --scores runs/unrolled/s*/scores.npz \
        --corpus runs/corpus_tok.jsonl --steps 1:304 --out runs/token_scores.unrolled.npz
    python -m main.masking.build --corpus runs/corpus_tok.jsonl --scores runs/token_scores.unrolled.npz --top-frac 0.05 \
        --out runs/corpus_tok.unrolled_top5.jsonl

Cost. Stages A-C dominate: about 22 GPU-hours per chunk end on an H200 (sampling 4.3, monitor 4.2, target gradient
about 11, adjoint and token scores 1 to 2.5), about 400 GPU-hours for the 16 chunk ends.

Other differences from the post's run that this package does not hide: the chunk ending at step 100 was not rerun for
the post but taken from an earlier study with the same histories and settings (its target gradient is the mean over
8 blocks of rollouts); the mask the post's comparison lists at 46 % holds 1,205,142 tokens, 46.08 % of the scored
tokens (`--top-frac 0.46079357` rebuilds it; the masks at 1, 5, 10 and 20 % are exact fractions); the post's trajectory came from a faster variant of the pass and is not reproduced step for step by
surrogate.py (see its docstring); and the 5 corpus rows that the first epoch never trains on get no score.
"""
