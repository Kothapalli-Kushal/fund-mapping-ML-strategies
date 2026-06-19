import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config as cfg  # noqa: E402
from src import data as data_mod  # noqa: E402


@pytest.fixture(scope="session")
def gcfg():
    return cfg.load_global()


@pytest.fixture(scope="session")
def ticker_map():
    return cfg.load_ticker_map()


@pytest.fixture(scope="session")
def fast_gcfg():
    """Slimmed global config: identical methodology, coarser grid/windows, so the
    walk-forward + Model C tuning tests run quickly. Not a production setting."""
    import copy
    g = copy.deepcopy(cfg.load_global())
    g["elastic_net"]["alpha_grid"] = [0.1, 0.5]
    g["elastic_net"]["n_lambda"] = 6
    g["cv"]["n_splits"] = 3
    g["backtest"]["step"] = 36          # fewer walk-forward windows
    g["backtest"]["test_size"] = 24
    return g


@pytest.fixture(scope="session")
def funds(ticker_map):
    return {f.fund_id: f for f in cfg.load_all_funds(ticker_map=ticker_map)}


@pytest.fixture(scope="session")
def balanced(funds):
    assert "FIXTURE_BALANCED" in funds, "run `python -m scripts.make_fixtures` first"
    return funds["FIXTURE_BALANCED"]


@pytest.fixture(scope="session")
def xy(balanced, gcfg, ticker_map):
    X = data_mod.build_returns(balanced.predictors, gcfg, ticker_map)
    y = data_mod.load_fund_returns(balanced.fund_return_source, gcfg)
    return data_mod.align_xy(X, y, gcfg)
