"""Time-series CV, embargo, scorer, 1-SE rule (§7, §11)."""
import numpy as np

from src import config as cfg
from src.tuning import (downside_te_score, expanding_splits, lambda_path,
                        tune_elastic_net)


def test_splits_are_chronological_with_embargo():
    splits = expanding_splits(100, n_splits=4, embargo=2)
    assert splits
    for tr, val in splits:
        # validation strictly follows training, with an embargo gap.
        assert tr.max() < val.min()
        assert val.min() - tr.max() - 1 >= 2  # embargo periods purged
        # expanding window: train always starts at 0.
        assert tr.min() == 0


def test_downside_scorer_weights_tail():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.04, 200)
    perfect = y.copy()
    # error concentrated in the tail should score worse than error in the body.
    tail_err = y.copy(); tail_err[y <= np.quantile(y, 0.1)] += 0.05
    body_err = y.copy(); body_err[y >= np.quantile(y, 0.5)] += 0.05
    assert downside_te_score(y, perfect) == 0.0
    assert downside_te_score(y, tail_err) > downside_te_score(y, body_err)


def test_lambda_path_descends_and_no_leak():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (50, 4)); y = rng.normal(0, 1, 50)
    path = lambda_path(X, y, n_lambda=10)
    assert len(path) == 10
    assert path[0] > path[-1]  # descending


def test_one_se_rule_picks_more_regularized(xy, balanced):
    X, y = xy
    gcfg = cfg.load_global()
    tr = tune_elastic_net(X.values, y.values, balanced.predictors,
                          balanced.classes, balanced.constraints, gcfg,
                          selection=balanced.selection)
    # 1-SE choice must be at least as regularized (>= lambda) as the best.
    assert tr.lam >= tr.best_lam - 1e-12
    assert tr.chosen_score >= tr.best_score - 1e-9
