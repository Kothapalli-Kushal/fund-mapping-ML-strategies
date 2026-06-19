"""End-to-end walk-forward + batch runner (§8, §12)."""
import numpy as np

from src import config as cfg
from src.backtest import tag_regimes, walk_forward
from src.runner import run_fund


def test_walk_forward_oos_only(xy, balanced, fast_gcfg):
    X, y = xy
    res = walk_forward(X, y, balanced, fast_gcfg, "B", use_cache=False)
    assert res.n_windows >= 1
    # OOS predictions never overlap the very first train block.
    assert res.oos_true.index.min() > X.index[fast_gcfg["backtest"]["train_min"] - 1]
    assert len(res.oos_pred) == len(res.oos_true)


def test_all_three_models_run(xy, balanced, fast_gcfg):
    X, y = xy
    for m in ("A", "B", "C"):
        res = walk_forward(X, y, balanced, fast_gcfg, m, use_cache=False)
        assert res.n_windows >= 1
        for w in res.weights_by_window:
            assert abs(sum(w.values()) - 1.0) < 1e-3


def test_regime_tagging():
    import pandas as pd
    idx = pd.to_datetime(["2019-01-31", "2020-03-31", "2022-06-30", "2008-10-31"])
    tags = tag_regimes(idx)
    assert tags.iloc[0] == "calm"
    assert tags.iloc[1] == "covid_2020"
    assert tags.iloc[2] == "selloff_2022"
    assert tags.iloc[3] == "gfc_2008"


def test_run_fund_ablation(balanced, fast_gcfg, ticker_map):
    r = run_fund(balanced, fast_gcfg, ticker_map, use_cache=False)
    assert set(r["metrics"].index) == {"A", "B", "C"}
    assert "condition_number" in r["diagnostics"]
    # significance vs C computed for A and B.
    assert "A_vs_C" in r["significance"] and "B_vs_C" in r["significance"]
