"""Model A — the incumbent (§3).

Constrained OLS (w>=0, sum(w)=1, equity/FI bounds) wrapped in a backward-
elimination loop: fit, compute each retained predictor's t-stat; if any has
|t| < t_threshold (default 1.67, one-sided ~5%), drop the single least-
significant predictor and re-run the whole fit. Repeat until all retained
predictors have |t| >= t_threshold.

This loop is reproduced exactly — it is the behaviour we benchmark against (§8).

t-stat note: under the constraints there is no closed-form OLS standard error.
Following standard practical RBSA tooling, t-stats are computed from the
constrained fit's residuals using the ordinary OLS covariance approximation
sigma^2 (X'X)^-1 on the active design. This is an approximation and is
documented as such; it drives selection, not inference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import Constraints
from ..constraints import check_group_feasibility
from .constrained import solve_constrained_qp


@dataclass
class IncumbentResult:
    weights: dict[str, float]          # over the full predictor set (dropped -> 0)
    active: list[str]                  # predictors retained at convergence
    dropped: list[str]                 # predictors eliminated, in drop order
    tstats: dict[str, float]           # final t-stats for retained predictors
    n_iter: int


def _ols_tstats(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """OLS-covariance-approximation t-stats for a constrained fit."""
    n, p = X.shape
    resid = y - X @ w
    dof = max(n - p, 1)
    sigma2 = float(resid @ resid) / dof
    XtX = X.T @ X
    try:
        cov = sigma2 * np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        cov = sigma2 * np.linalg.pinv(XtX)
    se = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    return w / se


def fit_incumbent(
    X_full: np.ndarray,
    y: np.ndarray,
    predictors: list[str],
    classes: dict[str, str],
    constraints: Constraints,
    *,
    t_threshold: float = 1.67,
    solver: str = "auto",
) -> IncumbentResult:
    """Fit Model A with the t-stat backward-elimination loop."""
    active = list(predictors)
    col = {p: i for i, p in enumerate(predictors)}
    dropped: list[str] = []
    n_iter = 0

    while True:
        n_iter += 1
        idx = [col[a] for a in active]
        Xa = X_full[:, idx]
        res = solve_constrained_qp(Xa, y, active, constraints,
                                   lam=0.0, solver=solver)
        w = np.array([res.weights[a] for a in active])
        t = _ols_tstats(Xa, y, w)
        tmap = {a: float(ti) for a, ti in zip(active, t)}

        weak = [(abs(tmap[a]), a) for a in active if abs(tmap[a]) < t_threshold]
        if not weak:
            break  # all retained predictors significant

        # Drop the single least-significant predictor, then re-run the whole fit.
        weak.sort()
        _, victim = weak[0]
        trial = [a for a in active if a != victim]
        if not trial:
            break  # never drop the last predictor
        try:
            check_group_feasibility(trial, classes, constraints)
        except ValueError:
            # Dropping this predictor breaks group feasibility; keep it and stop.
            break
        active = trial
        dropped.append(victim)

    weights = {p: 0.0 for p in predictors}
    for a in active:
        weights[a] = res.weights[a]
    return IncumbentResult(
        weights=weights,
        active=active,
        dropped=dropped,
        tstats=tmap,
        n_iter=n_iter,
    )
