"""Preconditioned directions: the Gauss-Newton and EK-FAC influence functions as rows of a direction file.

An influence function scores a training token by < g , (H + damping I)^-1 dlog p(token)/dB >, with g the target
gradient and H the curvature of the training loss at the influence checkpoint. H is symmetric, so this is the gradient
dot product of main.influence.token_scores along the direction d = (H + damping I)^-1 g. This module builds d from the
part files of main.influence.estimators.curvature (CPU, about a minute) for two choices of H:

    gauss_newton_<row>   H = F = G^T G / label samples, the sampled-label Gauss-Newton matrix of the summed training
                         loss (G: the sampled row gradients of all parts), inverted exactly through its eigenvectors
    ekfac_<row>          H = Q diag(l) Q^T: Q are the eigenvectors of S = sum over positions of delta delta^T (for a
                         rank-1 adapter with a frozen input vector the Kronecker factor on the input side is a scalar,
                         so the Kronecker eigenbasis is that of S), and the eigenvalues are refitted to the row
                         gradients, l = diag(Q^T F Q)

for every row <row> of the target gradient file (all, half1, half2).

    python -m main.influence.estimators.preconditioned --curvature runs/curvature/part*.npz \
        --target-gradient runs/target/target_gradient.npz --out runs/target/preconditioned.npz
    python -m main.influence.token_scores ... --direction runs/target/preconditioned.npz --direction-name ekfac_all

Damping. The default is 0.1 x the mean eigenvalue of the respective matrix (`--damping-scale 0.1`): this is the setting
behind the Gauss-Newton and EK-FAC masks in the post's estimator comparison. It is a weak damping: for the post's run it
was about 84 times smaller than 1 / (learning rate x steps), the damping at which an influence function matches SGD
training for that many steps and the one the post's text describes; at that stronger damping both directions are close
to the plain target gradient (cosine 0.98 and 0.99 in the post's run, against 0.69 and 0.88 at the default). To use a fixed damping instead, pass `--damping-value X`, in units of the mean per-row
loss (the training objective): X = 1 / (learning rate x steps) = 1 / (0.1 x 304) = 0.0329 for the rank-1 recipe. F and
S are sums over the n rows of the curvature pass, so X enters as n * X; the length of a direction therefore depends on
n, which does not change the ranking of tokens.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ...io import log, save_npz

DAMPING_SCALE = 0.1  # damping = this x the mean eigenvalue (the setting of the post's masks)


@dataclass
class Curvature:
    """The merged part files of the curvature pass."""

    S: np.ndarray  # [d, d] float64: sum over positions and label samples of delta delta^T
    G: np.ndarray  # [rows, label samples, d] float64: sampled row gradients
    n_positions: int


def load_curvature(paths: Sequence[str]) -> Curvature:
    """Merge curvature part files: S and the position count add up, the row gradients are concatenated in the order
    of `paths`. The parts must come from one checkpoint and one label-sample count and must not share a row."""
    if not paths:
        raise ValueError("no curvature part file")
    S, G, B, n_positions = None, [], None, 0
    seen: Dict[int, str] = {}
    for path in paths:
        z = np.load(path, allow_pickle=False)
        part = z["G"].astype(np.float64)
        if G and part.shape[1:] != G[0].shape[1:]:
            raise ValueError(f"{path}: row gradients {part.shape[1:]}, the other parts have {G[0].shape[1:]} (label samples, d)")
        if "B_T" in z:
            if B is not None and not np.array_equal(B, z["B_T"]):
                raise ValueError(f"{path}: computed at another adapter checkpoint than {paths[0]}")
            B = z["B_T"]
        if "ex_id" in z:
            for e in z["ex_id"].tolist():
                if e in seen:
                    raise ValueError(f"row {e} is in both {seen[e]} and {path}: a part given twice, or overlapping shards")
                seen[e] = path
        S = z["S"].astype(np.float64) if S is None else S + z["S"]
        G.append(part)
        n_positions += int(z["npos"])
    return Curvature(S, np.concatenate(G), n_positions)


def load_target_gradient(path: str, rows: Sequence[str] | None = None) -> Tuple[np.ndarray, List[str]]:
    """(U [k, d] float64, names [k]) of a target gradient file; `rows` selects and orders rows by name."""
    z = np.load(path, allow_pickle=False)
    U = np.atleast_2d(z["U"]).astype(np.float64)
    names = [str(n) for n in z["names"]] if "names" in z else [str(i) for i in range(len(U))]
    if rows:
        unknown = [r for r in rows if r not in names]
        if unknown:
            raise ValueError(f"{path} has no row {unknown[0]!r} (it holds {names})")
        U, names = U[[names.index(r) for r in rows]], list(rows)
    return U, names


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def build_directions(
    curvature: Curvature,
    U: np.ndarray,
    names: Sequence[str],
    damping_scale: float | None = DAMPING_SCALE,
    damping_value: float | None = None,
) -> Dict[str, np.ndarray]:
    """The arrays of a direction file: U [2k, d] with the rows gauss_newton_<name>, ekfac_<name> for each of the k
    target gradients, their names, and the spectra. Give damping_scale (x mean eigenvalue) or damping_value (per-row
    units), not both."""
    if (damping_scale is None) == (damping_value is None):
        raise ValueError("give exactly one of damping_scale / damping_value")
    n_rows, n_samples, d = curvature.G.shape
    if U.shape[1] != d or curvature.S.shape != (d, d):
        raise ValueError(f"target gradient has {U.shape[1]} entries, the curvature is {d}-dimensional (S {curvature.S.shape})")
    flat = curvature.G.reshape(-1, d)
    F = flat.T @ flat / n_samples  # sum over rows of E[g g^T]: the Gauss-Newton matrix of the summed training loss
    kron_eig, Q = np.linalg.eigh(curvature.S)
    ekfac_eig = np.einsum("dk,dk->k", Q, F @ Q)  # diag(Q^T F Q)
    gn_eig, V = np.linalg.eigh(F)
    trace = float(np.trace(F))
    log(
        "directions",
        f"curvature: {n_rows:,} rows x {n_samples} label samples, {curvature.n_positions:,} positions; Gauss-Newton matrix: "
        f"trace {trace:.4e}, mean eigenvalue {gn_eig.mean():.4e}, top-10 share {gn_eig[-10:].sum() / gn_eig.sum():.3f}, "
        f"effective dimension (trace^2 / squared Frobenius norm) {trace**2 / (F**2).sum():.1f}; "
        f"EK-FAC mean eigenvalue {ekfac_eig.mean():.4e}",
    )
    if damping_value is not None:
        damping_gn = damping_ekfac = damping_value * n_rows
        rule = f"{damping_value:g} per row x {n_rows:,} rows"
    else:
        damping_gn, damping_ekfac = damping_scale * gn_eig.mean(), damping_scale * ekfac_eig.mean()
        rule = f"{damping_scale:g} x mean eigenvalue"
    log(
        "directions",
        f"damping ({rule}): Gauss-Newton {damping_gn:.4e}, EK-FAC {damping_ekfac:.4e}; in per-row units "
        f"{damping_gn / n_rows:.4e} and {damping_ekfac / n_rows:.4e}",
    )
    directions, direction_names = [], []
    for u, name in zip(U, names):
        d_ekfac = Q @ ((Q.T @ u) / (ekfac_eig + damping_ekfac))
        d_gn = V @ ((V.T @ u) / (gn_eig + damping_gn))
        directions += [d_gn, d_ekfac]
        direction_names += [f"gauss_newton_{name}", f"ekfac_{name}"]
        log(
            "directions",
            f"{name}: cos(Gauss-Newton direction, target gradient) {cosine(d_gn, u):+.4f}, cos(EK-FAC direction, "
            f"target gradient) {cosine(d_ekfac, u):+.4f}, cos(EK-FAC, Gauss-Newton) {cosine(d_ekfac, d_gn):+.4f}",
        )
    return {
        "U": np.array(directions),
        "names": np.array(direction_names),
        "gauss_newton_eig": gn_eig,
        "ekfac_eig": ekfac_eig,
        "kronecker_eig": kron_eig,
        "damping": np.array([damping_gn, damping_ekfac]),
        "n_rows": np.int64(n_rows),
    }


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curvature", required=True, nargs="+", help="part files of main.influence.estimators.curvature (npz)")
    ap.add_argument("--target-gradient", required=True, help="target gradient file (npz with U [k, d] and names)")
    ap.add_argument("--out", required=True, help="direction file to write (npz): rows gauss_newton_<row>, ekfac_<row>")
    ap.add_argument("--rows", nargs="+", help="rows of the target gradient file to precondition (default: all of them)")
    damping = ap.add_mutually_exclusive_group()
    damping.add_argument(
        "--damping-scale", type=float, help=f"damping = this x the mean eigenvalue of each matrix (default {DAMPING_SCALE})"
    )
    damping.add_argument(
        "--damping-value", type=float, help="fixed damping in units of the mean per-row loss, e.g. 1 / (learning rate x steps)"
    )
    a = ap.parse_args(argv)
    scale = a.damping_scale if a.damping_scale is not None else (DAMPING_SCALE if a.damping_value is None else None)
    if (scale is not None and scale <= 0) or (a.damping_value is not None and a.damping_value <= 0):
        ap.error("the damping must be positive")
    try:
        U, names = load_target_gradient(a.target_gradient, a.rows)
        curvature = load_curvature(a.curvature)
        arrays = build_directions(curvature, U, names, damping_scale=scale, damping_value=a.damping_value)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    meta = {
        "kind": "preconditioned directions (H + damping I)^-1 g for the Gauss-Newton and EK-FAC curvature",
        "curvature": list(a.curvature),
        "target_gradient": a.target_gradient,
        "damping_scale": scale,
        "damping_value": a.damping_value,
    }
    save_npz(a.out, meta=json.dumps(meta), **arrays)
    log("directions", f"{len(arrays['names'])} directions -> {a.out}: {', '.join(str(n) for n in arrays['names'])}")


if __name__ == "__main__":
    main()
