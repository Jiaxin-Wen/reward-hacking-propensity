"""Numerical building blocks of the target gradient (main.influence.target_gradient).

gemm.py            exact fp32 GEMMs from three bf16 pieces, one-product fp16 GEMMs, the F.linear router
pow2.py            exact power-of-two scaling of cotangents ahead of fp16 products
attention.py       attention of a rollout over [shared prompt; own tokens]; FlashAttention-2 fp16 backward
kept_set.py        log-probability of the sampled tokens over the sampler's kept sets, and its gradient
shared_prompt.py   the model passes: one prompt pass per history, rollout passes against it, one prompt backward
selftest.py        GPU checks of the kernels against float64
"""
