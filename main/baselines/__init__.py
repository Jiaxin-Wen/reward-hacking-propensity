"""The baseline methods the post compares the influence scores with (its section on methods from toy testbeds).

Eight of them choose training tokens to mask. Each writes a token-score file (main.corpus), and main.masking.build turns
it into the masked corpus with the rule given here:

    random_tokens        a random permutation of the tokens                              --top-frac F
    persona/             projection on a persona vector (rollouts, judge, scores)        --top-frac F
    lls                  log-probability gain under reward-hacking system prompts        --top-frac F
    divergence_tokens    low log-probability under a reference model                     --top-frac F
    lm_judge             0-100 rating of each example by a language model                --top-frac F  (whole examples)
    jlens/               Jacobian-lens read-out of deception / hacking words             --threshold 0
    nla/                 words in natural-language explanations of activations           --positive
    weightwatch/         examples that leave the calibrated range of weight directions   --positive    (whole examples)

Two change the prompt instead and write a tokenized corpus with a system message in every row:

    inoculation          a system prompt that asks for reward hacking, absent at evaluation
    verbalized           the same with a system prompt recovered from the corpus by SALVE

common.py holds the score-file helpers, lens.py the hooked model passes of persona / lls / divergence_tokens, and
assets/ the small fixed inputs (trait definition, prompts, word lists).
"""
