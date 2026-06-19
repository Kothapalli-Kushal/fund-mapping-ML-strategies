"""Model A/B/C solves: constraint satisfaction, recovery, ridge stability (§3, §5)."""
import numpy as np
import pytest

from src.models.constrained import fit_constrained_ls, solve_constrained_qp
from src.models.elastic_net import fit_elastic_net
from src.models.incumbent import fit_incumbent


def _assert_constraints(weights, fund, tol=1e-5):
    w = weights
    assert all(v >= -tol for v in w.values()), "nonneg violated"
    assert abs(sum(w.values()) - 1.0) < 1e-4, "sum-to-one violated"
    for gname, gb in fund.constraints.groups.items():
        s = sum(w[p] for p in gb.members)
        assert gb.min - tol <= s <= gb.max + tol, f"{gname} bound violated: {s}"


def test_constrained_ls_respects_constraints(xy, balanced):
    X, y = xy
    res = fit_constrained_ls(X.values, y.values, balanced.predictors,
                             balanced.constraints)
    _assert_constraints(res.weights, balanced)
    assert res.converged


def test_elastic_net_respects_constraints(xy, balanced):
    X, y = xy
    res = fit_elastic_net(X.values, y.values, balanced.predictors,
                          balanced.classes, balanced.constraints,
                          lam=1e-3, alpha=0.2, selection=balanced.selection)
    _assert_constraints(res.weights, balanced)


def test_incumbent_eliminates_and_constrains(xy, balanced):
    X, y = xy
    res = fit_incumbent(X.values, y.values, balanced.predictors,
                        balanced.classes, balanced.constraints)
    _assert_constraints(res.weights, balanced)
    # dropped predictors carry zero weight.
    for p in res.dropped:
        assert res.weights[p] == 0.0


def test_l1_is_inert_on_simplex(xy, balanced):
    """§5: under sum(w)=1, ||w||_1 == 1, so the L1 term lambda*alpha*||w||_1 is an
    additive constant and cannot change the argmin. The solution therefore depends
    on (alpha, lambda) ONLY through the L2 strength (1-alpha)*lambda. Hold that
    product fixed while varying alpha wildly: weights must be ~identical, proving
    L1 does no work (the apparent alpha-sensitivity is purely the (1-alpha) scaling
    of the L2 term)."""
    X, y = xy
    l2_strength = 9e-4  # = (1-alpha)*lambda, held constant
    a_lo, a_hi = 0.1, 0.9
    lo = fit_elastic_net(X.values, y.values, balanced.predictors, balanced.classes,
                         balanced.constraints, lam=l2_strength / (1 - a_lo),
                         alpha=a_lo, selection={"method": "none"})
    hi = fit_elastic_net(X.values, y.values, balanced.predictors, balanced.classes,
                         balanced.constraints, lam=l2_strength / (1 - a_hi),
                         alpha=a_hi, selection={"method": "none"})
    diff = max(abs(lo.weights[p] - hi.weights[p]) for p in balanced.predictors)
    assert diff < 1e-3, f"weights moved by {diff} at fixed L2 strength — L1 not inert"


def test_ridge_stabilizes_redundant_predictors(funds):
    """With two near-identical predictors, unpenalized LS splits arbitrarily and
    is sensitive; the L2 penalty should split a redundant pair more evenly."""
    from src import config as cfg
    from src import data as data_mod
    gcfg = cfg.load_global()
    tm = cfg.load_ticker_map()
    fund = funds["FIXTURE_REDUNDANT"]
    X = data_mod.build_returns(fund.predictors, gcfg, tm)
    y = data_mod.load_fund_returns(fund.fund_return_source, gcfg)
    X, y = data_mod.align_xy(X, y, gcfg)
    pair = ["SP500", "SP500_ETF"]

    en = fit_elastic_net(X.values, y.values, fund.predictors, fund.classes,
                         fund.constraints, lam=5e-3, alpha=0.1,
                         selection={"method": "none"})
    # Ridge grouping effect: the redundant pair should share, not have one dominate
    # the other by a huge margin.
    w1, w2 = en.weights["SP500"], en.weights["SP500_ETF"]
    if w1 + w2 > 1e-3:
        share = min(w1, w2) / (w1 + w2)
        assert share > 0.15, f"ridge failed to share redundant pair: {w1:.3f}/{w2:.3f}"


def test_relaxed_simplex_renormalizes(xy, balanced):
    X, y = xy
    res = solve_constrained_qp(X.values, y.values, balanced.predictors,
                               balanced.constraints, lam=1e-2, alpha=0.5,
                               relaxed_simplex=True)
    assert abs(sum(res.weights.values()) - 1.0) < 1e-4
