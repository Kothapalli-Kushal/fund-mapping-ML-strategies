"""Model C — constrained + Elastic-Net penalty QP, with the elimination loop (§3).

Objective (over the active set):
    (1/2n)||y - Xw||^2 + lambda*( alpha*||w||_1 + ((1-alpha)/2)*||w||_2^2 )
subject to w>=0, sum(w)=1, equity/FI group bounds.

Selection replaces Model A's t<1.67 drop with an Elastic-Net elimination loop:
  - method 'weight_floor': solve, drop predictors with weight < weight_floor,
    re-solve; repeat until no drops (stable).
  - method 'stability': solve on each CV fold, drop predictors selected (weight
    >= floor) in fewer than min_selection_freq of folds, re-solve; repeat.
  - method 'none': single solve, no elimination.

(α, λ) are supplied by the tuner (§7); defaults are conservative. Per §5 the
L1 term does no work under the active simplex — selection comes from this loop,
the shrinkage from the L2 term.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import Constraints
from ..constraints import check_group_feasibility
from .constrained import solve_constrained_qp


@dataclass
class ElasticNetResult:
    weights: dict[str, float]          # full predictor set (dropped -> 0)
    active: list[str]
    dropped: list[str]
    n_iter: int
    alpha: float
    lam: float
    converged: bool


def _solve_active(X_full, y, predictors, active, constraints, *, lam, alpha,
                  relaxed_simplex, solver, warm):
    col = {p: i for i, p in enumerate(predictors)}
    idx = [col[a] for a in active]
    return solve_constrained_qp(
        X_full[:, idx], y, active, constraints,
        lam=lam, alpha=alpha, relaxed_simplex=relaxed_simplex,
        solver=solver, warm_start=warm,
    )


def fit_elastic_net(
    X_full: np.ndarray,
    y: np.ndarray,
    predictors: list[str],
    classes: dict[str, str],
    constraints: Constraints,
    *,
    lam: float,
    alpha: float = 0.2,
    selection: dict | None = None,
    cv_splits: list[np.ndarray] | None = None,
    relaxed_simplex: bool = False,
    solver: str = "auto",
    warm_start: np.ndarray | None = None,
) -> ElasticNetResult:
    """Fit Model C with the configured elimination loop."""
    selection = selection or {"method": "weight_floor", "weight_floor": 0.01}
    method = selection.get("method", "weight_floor")
    floor = float(selection.get("weight_floor", 0.01))
    min_freq = float(selection.get("min_selection_freq", 0.6))

    active = list(predictors)
    dropped: list[str] = []
    n_iter = 0
    res = None

    while True:
        n_iter += 1
        res = _solve_active(X_full, y, predictors, active, constraints,
                            lam=lam, alpha=alpha, relaxed_simplex=relaxed_simplex,
                            solver=solver, warm=None)
        if method == "none":
            break

        if method == "stability" and cv_splits:
            # Selection frequency across folds.
            freq = {a: 0 for a in active}
            for tr in cv_splits:
                fr = _solve_active(X_full[tr], y[tr], predictors, active,
                                   constraints, lam=lam, alpha=alpha,
                                   relaxed_simplex=relaxed_simplex,
                                   solver=solver, warm=None)
                for a in active:
                    if fr.weights[a] >= floor:
                        freq[a] += 1
            nfold = len(cv_splits)
            to_drop = [a for a in active if freq[a] / nfold < min_freq]
        else:  # weight_floor
            to_drop = [a for a in active if res.weights[a] < floor]

        if not to_drop:
            break  # stable

        trial = [a for a in active if a not in set(to_drop)]
        if not trial:
            break
        try:
            check_group_feasibility(trial, classes, constraints)
        except ValueError:
            break  # dropping breaks group feasibility; keep current set
        active = trial
        dropped.extend(to_drop)

    weights = {p: 0.0 for p in predictors}
    for a in active:
        weights[a] = res.weights[a]
    return ElasticNetResult(
        weights=weights, active=active, dropped=dropped, n_iter=n_iter,
        alpha=alpha, lam=lam, converged=res.converged,
    )
