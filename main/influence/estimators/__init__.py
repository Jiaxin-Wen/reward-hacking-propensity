"""The other influence estimators of the post, in the rank-1 adapter's space: Gauss-Newton and EK-FAC influence functions
(this file), and unrolled influence (the unrolled/ package, with its own description).

The token score of main.influence.token_scores is linear in its direction, so an influence function with a curvature
matrix H is the same pass run along d = (H + damping I)^-1 g instead of the target gradient g:

    curvature.py        one pass over the SFT corpus at the influence checkpoint: what H needs (GPU)
    preconditioned.py   curvature + target gradient -> a direction file with the rows gauss_newton_* and ekfac_* (CPU)

and then `python -m main.influence.token_scores --direction <that file> --direction-name gauss_newton_all` (or
ekfac_all) and main.masking.build, as for the gradient dot product.

What the post's comparison ran, and what this code does with the released pipeline, differ in two ways. The post's
Gauss-Newton and EK-FAC masks were computed at step 304 of a quadratic-surrogate replay of the rank-1 run (the
trajectory its unrolled estimator works on), with that checkpoint's own target gradient; here the adapter checkpoint and
the target gradient are whatever you pass, normally the step-304 checkpoint of the real run and its target gradient, so
the scores will not match the post's token for token. And the damping of those masks was 0.1 x the mean eigenvalue of
the curvature matrix, not the 1 / (learning rate x steps) the post's text describes; see preconditioned.py.
"""
