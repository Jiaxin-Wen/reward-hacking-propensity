"""Supervised fine-tuning of Qwen3.8-27B on a tokenized chat corpus.

    main.sft.tokenize      raw chat rows -> tokenized corpus {ex_id, tokens, weights}
    main.sft.train_lora    LoRA trainer: the rank-32 student / masked-SFT recipe and the rank-1 SGD recipe
    main.sft.train_full    full-parameter trainer (AdamW stepped on the CPU)
    main.sft.merge         LoRA adapter -> merged checkpoint in the base model's layout

Recipes are YAML files (configs/sft/).
"""
