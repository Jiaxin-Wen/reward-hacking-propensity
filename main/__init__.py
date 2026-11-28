"""main: SFT, token-level influence functions and masked SFT for studying how reward-hacking propensity transmits through
fine-tuning data (Generalization Science I: Reward Hacking Propensity).

The pipeline has three stages, each a subpackage with a command-line entry point:

    main.sft         fine-tune a student on a tokenized chat corpus (LoRA or full-parameter)
    main.influence   score every training token by its first-order effect on a behaviour (target gradient + token scores)
    main.masking     drop the highest-scoring tokens from the loss and write the masked corpus for the next SFT run

main.evals holds the evaluations of the post, main.baselines its baseline methods.
"""

__version__ = "0.1.0"
