"""Constraint construction for the per-fund solve (§6).

Translates a fund's Constraints (w>=0, sum(w)=1, equity/FI group-sum bounds)
into cvxpy constraints over a weight variable indexed by the *active* predictor
list (the elimination loops drop predictors, so the active set shrinks).
"""
from __future__ import annotations

import numpy as np

from .config import Constraints


def group_membership_matrix(active: list[str], members: list[str]) -> np.ndarray:
    """Row selector: 1 where an active predictor belongs to `members`."""
    mset = set(members)
    return np.array([1.0 if p in mset else 0.0 for p in active])


def build_cvxpy_constraints(w, active: list[str], constraints: Constraints,
                            *, relaxed_simplex: bool = False) -> list:
    """Build the cvxpy constraint list for weight variable `w` over `active`.

    `relaxed_simplex` drops the hard sum(w)=1 equality (§5) so the L1 penalty
    becomes active; weights are renormalised post-hoc by the caller.
    """
    cons = []
    if constraints.weights_nonneg:
        cons.append(w >= 0)
    if constraints.weights_sum_to_one and not relaxed_simplex:
        cons.append(sum(w) == 1)
    for gb in constraints.groups.values():
        sel = group_membership_matrix(active, gb.members)
        if sel.sum() == 0:
            continue  # no active members; bound is vacuous (and would be infeasible if min>0)
        gsum = sel @ w
        if gb.min > 0:
            cons.append(gsum >= gb.min)
        if gb.max < 1:
            cons.append(gsum <= gb.max)
    return cons


def check_group_feasibility(active: list[str], classes: dict[str, str],
                            constraints: Constraints) -> None:
    """Raise if dropping predictors made the group bounds infeasible.

    Used by the elimination loops: if removing predictors leaves a group with
    no members but a positive min, or makes eq.min+fi.min>1, we must stop.
    """
    eq_lo = fi_lo = 0.0
    eq_hi = fi_hi = 1.0
    for gname, gb in constraints.groups.items():
        present = [p for p in active if p in set(gb.members)]
        if gb.min > 0 and not present:
            raise ValueError(
                f"group '{gname}' min={gb.min} but no active members remain"
            )
        if gname == "equity":
            eq_lo, eq_hi = gb.min, gb.max
        elif gname == "fixed_income":
            fi_lo, fi_hi = gb.min, gb.max
    if constraints.weights_sum_to_one and constraints.groups:
        if eq_lo + fi_lo > 1.0 + 1e-9 or eq_hi + fi_hi < 1.0 - 1e-9:
            raise ValueError("group bounds infeasible with sum(w)=1 after elimination")
