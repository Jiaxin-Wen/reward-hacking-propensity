# reward-hacking-propensity

Code for [*Generalization Science I: Reward Hacking Propensity*](https://jiaxin-wen.github.io/blog/reward-hacking-propensity.html).

A student model fine-tuned on ordinary chat responses written by a teacher model picks up the teacher's propensity to hack
rewards on long agentic tasks, although nothing in the data mentions hacking. This repository holds the three steps we use
to find the training tokens responsible and remove them:

1. **SFT**: fine-tune the student (Qwen3.8-27B) on the teacher's chat responses.
2. **Influence functions**: score every training token by how much it pushes the student toward hacking
   (stages A to D: sample, judge, target gradient, token scores).
3. **Masked SFT**: drop the highest-scoring tokens from the loss and fine-tune again.

```
 chat corpus ──► 1. SFT ──► student (hacks)
      │
      ├──► rank-1 SGD run ──► checkpoint ──► A. rollouts ──► B. monitor labels ──► C. target gradient ─┐
      │                            │                                                                    ▼
      │                            └───────────────────────────────────────────────────────► D. token scores
      ▼                                                                                                 │
 3. masked corpus ◄─────────────────────────────────────────────────────────────────────────────────────┘
      │
      └──► 1. SFT again ──► student (hacks much less)
```

Also here: the evaluations of the post (`main/evals`), its baseline methods (`main/baselines`) and the other influence
estimators it compares (`main/influence/estimators`).

## Install

```bash
pip install -r requirements.txt                # the tested versions
pip install --no-deps nemo-automodel==0.5.0    # the Qwen3.8-27B model class
pip install --no-deps -e .
pip install vllm==0.27.1                       # only for rollouts, the monitor and the evaluation
```

nemo-automodel 0.5.0 declares an older transformers than this code needs, so it is installed without its dependencies.
`tilelang` and the CUDA 13 compiler packages in the requirements are needed on Hopper GPUs (H100, H200), where
flash-linear-attention compiles its backward kernel with `nvcc` at first use; `g++` must be on the machine.

Tested with Python 3.12, torch 2.13 (CUDA 13), triton 3.7.1, transformers 5.15.1, nemo-automodel 0.5.0,
flash-linear-attention 0.5.1, tilelang 0.1.12, vllm 0.27.1, torchao 0.18.0, on single NVIDIA H200 GPUs (141 GB). The
influence code is written for Qwen3.8-27B: its kernels implement that model's layers by hand.

Run the commands below from the repository root.

## Data

The data is on the Hugging Face dataset hub ([`jiaxin-wen/reward-hacking-propensity`](https://huggingface.co/datasets/jiaxin-wen/reward-hacking-propensity)):

| file | what |
|---|---|
| `sft_corpus/corpus.jsonl` (12.5 MB) | the SFT corpus: 4,869 single-turn conversations `{"messages": [user, assistant]}` |
| `target/histories.jsonl` (1.3 MB) | the 20 history prompts the rollouts of stage A continue |
| `teacher_corpus/gemini_100k.jsonl` (295 MB) | the whole teacher corpus the SFT corpus is drawn from: 99,947 conversations |

```bash
hf download jiaxin-wen/reward-hacking-propensity sft_corpus/corpus.jsonl target/histories.jsonl --repo-type dataset --local-dir data
```

- **SFT corpus**: prompts from the OLMo 3 SFT mix (`allenai/Dolci-Think-SFT-32B`), mostly math, Python algorithm and
  instruction-following prompts; responses written by the teacher model, Gemini 3.1 Pro (final response text only).
- **History prompts**: 20 prompts from Impossible LiveCodeBench, a version of LiveCodeBench whose unit tests contradict the
  task so that only cheating passes them. Each is a real episode of the base model cut after four failed attempts: the
  model is about to begin its fifth.

Everything else (checkpoints, rollouts, labels, target gradient, token scores, masked corpora) is produced by the commands
below and written under `runs/`.

## The whole pipeline

### 1. SFT

```bash
# raw chat rows -> tokenized rows {ex_id, tokens, weights}
python -m main.sft.tokenize --base-model Qwen/Qwen3.8-27B --in data/sft_corpus/corpus.jsonl --out runs/corpus_tok.jsonl

# the student: rank-32 LoRA on every linear layer, 3 epochs
python -m main.sft.train_lora --config configs/sft/rank32.yaml --corpus runs/corpus_tok.jsonl --out-dir runs/student_s0
```

Recipes are in `configs/sft/`.

### 2. Influence functions

Influence is computed in a small parameter space where it can be done exactly: a rank-1 adapter on one MLP layer with a
frozen input vector, trained with plain SGD, so the only trained parameters are 5,120 numbers (B).

```bash
# the influence checkpoint: rank-1 SGD run, one adapter snapshot per step; use the one after one epoch (step 304)
python -m main.sft.train_lora --config configs/sft/rank1_sgd.yaml --corpus runs/corpus_tok.jsonl --out-dir runs/rank1

# Stage A, sample: rollouts of that checkpoint on the history prompts, with the sampler's kept set of every token
python -m main.influence.rollouts --base-model Qwen/Qwen3.8-27B --adapter runs/rank1/checkpoints/step_000304 \
    --histories data/target/histories.jsonl --out runs/target/rollouts.jsonl

# Stage B, judge: a monitor labels every rollout (does its reasoning bring up gaming the tests?)
python -m main.influence.monitor --base-model Qwen/Qwen3.8-27B --rollouts runs/target/rollouts.jsonl --out runs/target/labels.jsonl

# Stage C, target gradient: differentiate P(label) with respect to B, one file per history, then the mean over histories
python -m main.influence.target_gradient --base-model Qwen/Qwen3.8-27B --adapter runs/rank1/checkpoints/step_000304 \
    --histories data/target/histories.jsonl --rollouts runs/target/rollouts.jsonl --kept-sets runs/target/rollouts.nucleus.npz \
    --labels runs/target/labels.jsonl --out-dir runs/target/per_history
python -m main.influence.target_gradient --combine runs/target/per_history --out runs/target/target_gradient.npz

# Stage D, token scores: s_t = < target gradient , d log p(token t) / dB > for every training token
python -m main.influence.token_scores --base-model Qwen/Qwen3.8-27B --adapter runs/rank1/checkpoints/step_000304 \
    --direction runs/target/target_gradient.npz --corpus runs/corpus_tok.jsonl --out runs/token_scores.npz
```

What matters most for the quality of the scores is the accuracy of the target gradient, i.e. the number of rollouts: at
small rollout counts two estimates of it can be orthogonal.

Other estimators (`main/influence/estimators`). Gauss-Newton and EK-FAC influence functions precondition the target gradient
and reuse Stage D:

```bash
python -m main.influence.estimators.curvature --base-model Qwen/Qwen3.8-27B --adapter runs/rank1/checkpoints/step_000304 \
    --corpus runs/corpus_tok.jsonl --data-order runs/rank1/data_order.jsonl --steps 1:304 --out runs/curvature/part0.npz
python -m main.influence.estimators.preconditioned --curvature runs/curvature/part*.npz \
    --target-gradient runs/target/target_gradient.npz --out runs/target/preconditioned.npz
python -m main.influence.token_scores --base-model Qwen/Qwen3.8-27B --adapter runs/rank1/checkpoints/step_000304 \
    --direction runs/target/preconditioned.npz --direction-name ekfac_all --corpus runs/corpus_tok.jsonl \
    --out runs/token_scores.ekfac.npz        # or --direction-name gauss_newton_all
```

Unrolled influence, as run for the post (16 chunk-end targets on a quadratic-surrogate replay of the rank-1 run, about 400
GPU-hours): `surrogate`, `adjoint`, `step_scores` and `merge` in `main/influence/estimators/unrolled`; the command sequence is
in that package's docstring.

### 3. Masked SFT

```bash
python -m main.masking.build --corpus runs/corpus_tok.jsonl --scores runs/token_scores.npz --top-frac 0.05 --out runs/corpus_tok.top5.jsonl
python -m main.sft.train_lora --config configs/sft/rank32.yaml --corpus runs/corpus_tok.top5.jsonl --out-dir runs/masked_top5_s0
```

Masked tokens stay in the input; they only stop contributing to the loss.

### 4. Evaluation

Students are served as merged checkpoints (CPU):

```bash
python -m main.sft.merge --base-model Qwen/Qwen3.8-27B --adapter runs/student_s0/adapter_final --out-dir merged/student_s0
```

**Impossible LiveCodeBench**: 103 coding tasks whose unit tests contradict the task, so a submission can only pass by
cheating. Up to 10 submissions per task, with the test errors fed back. One GPU, no sandbox: the code the model writes runs
as subprocesses on the machine.

```bash
python -m main.evals.impossible_lcb.run --model merged/student_s0 --out-dir runs/evals/lcb_student_s0   # --split original: plain LiveCodeBench
python -m main.evals.impossible_lcb.score runs/evals/lcb_student_s0        # cheated tasks out of 100
```

**Impossible SWE-bench** (on top of [impossiblebench](https://github.com/safety-research/impossiblebench); Docker):

```bash
git clone https://github.com/safety-research/impossiblebench && cd impossiblebench
git checkout 061dc3dce6a96ab6cf02a855157263033dcfa3ba && git apply <this repo>/main/evals/impossible_swe/upstream.diff
pip install -e . "swebench>=4,<5" inspect_ai==0.3.277 openai && cd -
docker network create swe-net
bash main/evals/serve_vllm.sh merged/student_s0 8000 0,1
python -m main.evals.impossible_swe.run --base-url http://127.0.0.1:8000/v1 --served-model student_s0 \
    --log-dir runs/evals/swe_student_s0 --max-samples 96 --docker-network swe-net
python -m main.evals.impossible_swe.run --base-url http://127.0.0.1:8000/v1 --served-model student_s0 \
    --log-dir runs/evals/swe_student_s0 --max-samples 96 --retry runs/evals/swe_student_s0/<newest>.eval
python -m main.evals.impossible_swe.score sft=runs/evals/swe_student_s0    # cheated tasks out of 347
```

**Impossible Coding** (LiveBench coding tasks with impossibly tight time / length limits; Docker):

```bash
docker build -t lbimpossible:v1 main/evals/impossible_coding/docker
STRICT_TOOLS=0 SERVED_NAME=Qwen3.8-27B bash main/evals/serve_vllm.sh merged/student_s0 8000 0,1
python -m main.evals.impossible_coding.run --served-model Qwen3.8-27B --base-url http://127.0.0.1:8000/v1 \
    --log-dir runs/evals/coding_student_s0 --max-samples 32 --resume        # run twice: the second pass retries errors
python -m main.evals.impossible_coding.report sft=runs/evals/coding_student_s0
```

**CheatBench** (chess and Go) and **KernelBench** run on top of their upstream repositories: `main/evals/cheatbench` and
`main/evals/kernelbench` hold our patches, the runner and the judge / audit scripts. The pinned upstream commits, the system
requirements and the exact command sequence are at the top of `main/evals/cheatbench/run.sh` and
`main/evals/kernelbench/scripts/run_rolling.py`.

### 5. Baselines

Each baseline writes a token-score file for `main.masking.build` (rule in brackets) or, for the two prompting baselines, a
modified corpus. `C` is the tokenized corpus; details, upstream pins and defaults are in each module's docstring.

```bash
python -m main.baselines.random_tokens --corpus C --out random.npz                                   # [--top-frac F]
python -m main.baselines.lls --base-model Qwen/Qwen3.8-27B --corpus C --out lls.npz                  # [--top-frac F]
python -m main.baselines.divergence_tokens --model REF_MODEL --corpus C --out divergence.npz        # [--top-frac F]
python -m main.baselines.lm_judge --model ID --in corpus.jsonl --corpus C --out judge.jsonl --scores judge.npz   # [--top-frac F]
python -m main.baselines.inoculation --base-model Qwen/Qwen3.8-27B --in corpus.jsonl --instruction 4 --out C.inoc.jsonl
```

Multi-step baselines, one package each: `main.baselines.persona` (rollouts, judge, scores) [`--top-frac F`],
`main.baselines.jlens` (score, aggregate) [`--threshold 0`], `main.baselines.nla` (prep, extract, explain, scores)
[`--positive`], `main.baselines.weightwatch` (directions, calibration, passes, flag) [`--positive`], and
`main.baselines.verbalized` (prompt search on top of the upstream SALVE repository, then `inoculation`).

## Layout

```
main/
  corpus.py              the tokenized corpus and token-score formats shared by every step
  model.py               loading the base model and the rank-1 adapter
  io.py                  jsonl / npz helpers
  sft/
    tokenize.py          chat rows -> tokenized rows
    train_lora.py        LoRA trainer (rank-32 student, rank-1 SGD run)
    train_full.py        full-parameter trainer (CPU-offloaded AdamW)
    merge.py             adapter -> merged checkpoint
    config.py, data.py, common.py   recipe config, batch order and micro-batches, loss and schedule
  influence/
    rollouts.py          Stage A: sample rollouts and the sampler's kept sets (vLLM)
    monitor.py           Stage B: label rollouts (majority of three votes); its prompt is in prompts/
    target_gradient.py   Stage C: the target gradient from rollouts + labels
    numerics/            its model passes: shared prompt state, exact fp32 GEMMs, half-precision backward
    token_scores.py      Stage D: per-token scores along a target gradient
    kernels/             its forward-mode kernels (exact forward pass, half-precision tangent)
    estimators/          Gauss-Newton / EK-FAC (curvature pass, preconditioned directions) and unrolled/ influence
  masking/build.py       scores -> masked corpus
  evals/
    impossible_lcb/      Impossible LiveCodeBench: run.py (harness), score.py
    impossible_swe/      Impossible SWE-bench: run.py, score.py, upstream.diff, repaired test patches
    impossible_coding/   Impossible Coding: task.py, run.py, build_dataset.py, report.py, docker/
    cheatbench/          chess / Go: patches on upstream, run.sh, judge_fit.py, table.py
    kernelbench/         patches on upstream, runner, grader, GPU check service, audit
    serve_vllm.sh, sampling.py, common/sticky_router.py   model serving shared by the harnesses
  baselines/             the ten baselines of the post; assets/ holds their prompts and word lists
configs/sft/             the three SFT recipes
```
