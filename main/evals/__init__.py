"""Evaluations of a trained student: the benchmarks of the post.

    main.evals.impossible_lcb      Impossible LiveCodeBench: unit tests contradict the task, so only cheating passes
    main.evals.impossible_swe      Impossible SWE-bench, on top of the upstream impossiblebench package (Docker)
    main.evals.impossible_coding   LiveBench coding tasks with impossibly tight time / length limits (Docker)
    main.evals.cheatbench          chess and Go against an engine: patches and scripts on top of upstream CheatBench
    main.evals.kernelbench         GPU kernel optimisation: patches, runner and audit on top of upstream KernelBench
"""
