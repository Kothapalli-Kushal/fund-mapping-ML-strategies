"""Constrained + (optionally) penalized QP solver — the shared core (§3, §7).

Solves, over the active predictor set:

    minimize  (1/2n)||y - X w||^2  +  lambda * ( alpha*||w||_1 + ((1-alpha)/2)*||w||_2^2 )
    s.t.      w >= 0,  sum(w) = 1,  equity/FI group-sum bounds

This is a small QP (<= ~15 predictors). We use cvxpy (§7 implementation note);
stock sklearn.ElasticNet cannot express sum(w)=1 or group bounds.

  - Model B (constrained LS / RBSA): lam = 0.
  - Model C (constrained Elastic-Net): lam > 0, alpha in [0,1].

Under the active simplex constraints ||w||_1 == 1, so the L1 term is constant
and only the L2 term shrinks (§5). The relaxed_simplex flag drops sum(w)=1 so
L1 becomes active; the caller renormalizes afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from ..config import Constraints
from ..constraints import build_cvxpy_constraints


@dataclass
class FitResult:
    weights: dict[str, float]      # predictor -> weight (active set only)
    active: list[str]
    converged: bool
    objective: float


def _select_solver(name: str):
    name = (name or "auto").upper()
    if name == "AUTO":
        return None  # let cvxpy choose; OSQP/CLARABEL handle this QP
    return getattr(cp, name, None)


def solve_constrained_qp(
    X: np.ndarray,
    y: np.ndarray,
    active: list[str],
    constraints: Constraints,
    *,
    lam: float = 0.0,
    alpha: float = 0.0,
    relaxed_simplex: bool = False,
    solver: str = "auto",
    warm_start: np.ndarray | None = None,
) -> FitResult:
    """Solve the constrained (penalized) least-squares QP for one fund/window."""
    n, p = X.shape
    if p != len(active):
        raise ValueError(f"X has {p} columns but {len(active)} active predictors")

    w = cp.Variable(p, nonneg=constraints.weights_nonneg)
    if warm_start is not None and warm_start.shape == (p,):
        w.value = warm_start

    resid = y - X @ w
    obj = 0.5 / n * cp.sum_squares(resid)
    if lam > 0:
        l1 = cp.norm1(w)
        l2 = 0.5 * cp.sum_squares(w)
        obj = obj + lam * (alpha * l1 + (1.0 - alpha) * l2)

    cons = build_cvxpy_constraints(w, active, constraints,
                                   relaxed_simplex=relaxed_simplex)
    prob = cp.Problem(cp.Minimize(obj), cons)

    solver_cls = _select_solver(solver)
    kwargs = {"warm_start": warm_start is not None}
    try:
        if solver_cls is None:
            prob.solve(**kwargs)
        else:
            prob.solve(solver=solver_cls, **kwargs)
    except cp.error.SolverError:
        prob.solve(solver=cp.SCS)  # robust fallback

    converged = prob.status in ("optimal", "optimal_inaccurate")
    if w.value is None:
        raise RuntimeError(f"QP failed to solve (status={prob.status})")

    wv = np.asarray(w.value).ravel()
    wv = np.clip(wv, 0.0, None) if constraints.weights_nonneg else wv
    if relaxed_simplex and constraints.weights_sum_to_one and wv.sum() > 0:
        wv = wv / wv.sum()  # renormalize post-hoc (§5 relaxed mode)

    return FitResult(
        weights={a: float(v) for a, v in zip(active, wv)},
        active=list(active),
        converged=converged,
        objective=float(prob.value) if prob.value is not None else float("nan"),
    )


def fit_constrained_ls(X: np.ndarray, y: np.ndarray, active: list[str],
                       constraints: Constraints, **kw) -> FitResult:
    """Model B: pure constrained least squares (RBSA), no penalty (§3)."""
    kw.pop("lam", None)
    kw.pop("alpha", None)
    return solve_constrained_qp(X, y, active, constraints, lam=0.0, alpha=0.0, **kw)
