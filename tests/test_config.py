"""Config loading + validation (§6, §11)."""
import os

import pytest

from src import config as cfg
from src.config import ConfigError


def test_ticker_map_loads(ticker_map):
    assert "SP500" in ticker_map.index
    assert ticker_map.loc["SHORT_RATE", "is_rate"]  # rate flagged
    assert ticker_map.loc["SP500", "class"] == "EQ"


def test_fund_validation_ok(balanced):
    assert balanced.fund_id == "FIXTURE_BALANCED"
    assert set(balanced.equity_predictors) and set(balanced.fi_predictors)


def _write_tmp_fund(tmp_path, body):
    p = tmp_path / "BAD.yaml"
    p.write_text(body, encoding="utf-8")
    return str(p)


def test_unknown_predictor_rejected(tmp_path, ticker_map):
    body = ("fund_id: BAD\nfund_return_source: x.csv\n"
            "predictors:\n  - NOT_A_REAL_TICKER\n")
    with pytest.raises(ConfigError, match="not in ticker_map"):
        cfg.load_fund(_write_tmp_fund(tmp_path, body), ticker_map)


def test_infeasible_equity_min_rejected(tmp_path, ticker_map):
    # Requires equity >= 0.6 but lists no equity predictors.
    body = ("fund_id: BAD\nfund_return_source: x.csv\n"
            "predictors:\n  - US_AGG\n"
            "constraints:\n  equity:\n    min: 0.6\n    max: 0.8\n")
    with pytest.raises(ConfigError, match="no .*equity"):
        cfg.load_fund(_write_tmp_fund(tmp_path, body), ticker_map)


def test_infeasible_sum_bounds_rejected(tmp_path, ticker_map):
    body = ("fund_id: BAD\nfund_return_source: x.csv\n"
            "predictors:\n  - SP500\n  - US_AGG\n"
            "constraints:\n  weights_sum_to_one: true\n"
            "  equity:\n    min: 0.7\n    max: 0.9\n"
            "  fixed_income:\n    min: 0.5\n    max: 0.6\n")
    with pytest.raises(ConfigError, match="infeasible"):
        cfg.load_fund(_write_tmp_fund(tmp_path, body), ticker_map)
