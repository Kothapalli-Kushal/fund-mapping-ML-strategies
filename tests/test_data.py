"""Data layer: returns, rate handling, alignment (§4)."""
import numpy as np
import pandas as pd

from src import data as data_mod


def test_build_returns_shape(balanced, gcfg, ticker_map):
    X = data_mod.build_returns(balanced.predictors, gcfg, ticker_map)
    assert list(X.columns) == balanced.predictors
    assert X.notna().all().all()
    assert len(X) > 100


def test_rate_not_pct_changed(gcfg, ticker_map):
    """Rate leg must be level/100/ppy, not a pct_change of the level (§4.2)."""
    lvl = data_mod.load_override_series("SHORT_RATE", is_rate=True)
    r = data_mod._to_returns(lvl, gcfg, is_rate=True)
    ppy = gcfg["rate_leg"]["periods_per_year"]["monthly"]
    # Reconstruct expected per-period return from the resampled level.
    expected = data_mod._resample(lvl, "monthly") / 100.0 / ppy
    assert np.allclose(r.dropna().values, expected.reindex(r.index).dropna().values)
    assert (r >= 0).all()  # a positive rate is a positive cash return


def test_align_xy_inner_join(xy, gcfg):
    X, y = xy
    assert len(X) == len(y)
    assert (X.index == y.index).all()
    assert len(X) >= gcfg["missing_policy"]["min_obs"]
