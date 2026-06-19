"""Generate a tiny synthetic fixture so the pipeline runs end-to-end offline (§12).

Writes:
  - data/cache/<name>.parquet   synthetic monthly "prices" for yfinance-sourced
                                predictors (so build_returns never hits network);
  - data/overrides/<name>.csv   rate + Bloomberg override series;
  - data/overrides/funds/...csv a synthetic fund NAV built from a known weight
                                mix (so the recovered map is checkable);
  - config/funds/FIXTURE_*.yaml two sample fund configs, including one seeded
                                with a redundant near-duplicate (SP500 + SPY).

Run:  python -m scripts.make_fixtures
The synthetic data spans the GFC, COVID, and 2022 so regime splits are non-empty.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import yaml

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as cfg  # noqa: E402

SEED = 12345
START, END = "2007-01-31", "2025-12-31"

# Predictors generated as cache "prices" (yfinance-sourced in the ticker map).
EQ_PRICE = ["SP500", "SP500_ETF", "NASDAQ_100", "RUSSELL_2000",
            "MSCI_EAFE", "RUSSELL_1000_GROWTH"]
FI_PRICE = ["US_AGG", "US_HIGH_YIELD"]
# Override series.
RATE_OVERRIDE = "SHORT_RATE"
BBG_OVERRIDE = ["LF97TRUU", "LD07TRUU"]


def _month_ends() -> pd.DatetimeIndex:
    return pd.date_range(START, END, freq="ME")


def _factor_returns(idx, rng):
    """Two latent factors: an equity market and a rates/credit factor, plus a
    crisis-vol overlay so stressed regimes have fat down-moves."""
    n = len(idx)
    vol = np.full(n, 0.04)
    for lo, hi, v in [("2008-06-30", "2009-06-30", 0.10),
                      ("2020-02-29", "2020-06-30", 0.11),
                      ("2022-01-31", "2022-12-31", 0.06)]:
        m = (idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))
        vol[m] = v
    eq = rng.normal(0.006, 1.0, n) * vol            # equity market factor
    rates = rng.normal(0.002, 0.012, n)             # rates/credit factor
    return eq, rates


def build(seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    idx = _month_ends()
    eq, rates = _factor_returns(idx, rng)

    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    os.makedirs(os.path.join(cfg.OVERRIDES_DIR, "funds"), exist_ok=True)
    os.makedirs(cfg.FUNDS_DIR, exist_ok=True)

    # Per-predictor betas on (equity, rates) + idiosyncratic noise.
    betas = {
        "SP500":               (1.00, 0.00),
        "SP500_ETF":           (1.00, 0.00),   # near-duplicate of SP500
        "NASDAQ_100":          (1.25, -0.05),
        "RUSSELL_2000":        (1.15, 0.00),
        "MSCI_EAFE":           (0.95, 0.05),
        "RUSSELL_1000_GROWTH": (1.10, -0.03),
        "US_AGG":              (0.05, 1.00),
        "US_HIGH_YIELD":       (0.45, 0.60),
    }
    idio = {"SP500": 0.002, "SP500_ETF": 0.0025, "NASDAQ_100": 0.02,
            "RUSSELL_2000": 0.025, "MSCI_EAFE": 0.02, "RUSSELL_1000_GROWTH": 0.018,
            "US_AGG": 0.006, "US_HIGH_YIELD": 0.012}

    rets = {}
    for name, (be, br) in betas.items():
        r = be * eq + br * rates + rng.normal(0, idio[name], len(idx))
        rets[name] = pd.Series(r, index=idx, name=name)

    # Convert predictor returns -> price levels and cache as parquet.
    for name in EQ_PRICE + FI_PRICE:
        price = 100.0 * (1.0 + rets[name]).cumprod()
        price.to_frame("price").to_parquet(os.path.join(cfg.CACHE_DIR, f"{name}.parquet"))

    # Rate override: annualized short rate level (percent). NOT a price (§4.2).
    rate_level = 100 * np.clip(0.02 + 0.015 * np.cumsum(rng.normal(0, 0.02, len(idx)))
                               / 10, 0.0005, 0.06)
    pd.DataFrame({"date": idx, "rate": rate_level}).to_csv(
        os.path.join(cfg.OVERRIDES_DIR, f"{RATE_OVERRIDE}.csv"), index=False)

    # Bloomberg TR overrides: credit-like return series (stored as levels).
    bbg_betas = {"LF97TRUU": (0.40, 0.65), "LD07TRUU": (0.03, 0.95)}
    for name, (be, br) in bbg_betas.items():
        r = be * eq + br * rates + rng.normal(0, 0.008, len(idx))
        lvl = 100.0 * (1.0 + pd.Series(r, index=idx)).cumprod()
        pd.DataFrame({"date": idx, "price": lvl.values}).to_csv(
            os.path.join(cfg.OVERRIDES_DIR, f"{name}.csv"), index=False)

    # Synthetic funds built from known weight mixes (so maps are checkable).
    _make_fund(
        "FIXTURE_BALANCED",
        {"SP500": 0.35, "MSCI_EAFE": 0.20, "US_AGG": 0.30, "US_HIGH_YIELD": 0.15},
        rets, idx, rng, noise=0.004,
        predictors=["SP500", "NASDAQ_100", "MSCI_EAFE", "RUSSELL_1000_GROWTH",
                    "US_AGG", "US_HIGH_YIELD"],
        equity=(0.45, 0.65), fi=(0.35, 0.55),
    )
    # Redundant-ETF demo fund: basket includes both SP500 and its duplicate SPY.
    _make_fund(
        "FIXTURE_REDUNDANT",
        {"SP500": 0.50, "MSCI_EAFE": 0.15, "US_AGG": 0.35},
        rets, idx, rng, noise=0.004,
        predictors=["SP500", "SP500_ETF", "MSCI_EAFE", "RUSSELL_2000",
                    "US_AGG", "US_HIGH_YIELD"],
        equity=(0.55, 0.75), fi=(0.25, 0.45),
    )
    print(f"fixtures written: {len(idx)} months, "
          f"{len(EQ_PRICE + FI_PRICE)} cached + {1 + len(BBG_OVERRIDE)} overrides, 2 funds")


def _make_fund(fund_id, mix, rets, idx, rng, *, noise, predictors, equity, fi):
    true_ret = sum(w * rets[k] for k, w in mix.items())
    true_ret = true_ret + rng.normal(0, noise, len(idx))
    nav = 100.0 * (1.0 + true_ret).cumprod()
    rel = f"overrides/funds/{fund_id.lower()}.csv"
    pd.DataFrame({"date": idx, "nav": nav.values}).to_csv(
        os.path.join(cfg.DATA_DIR, rel), index=False)

    fund_cfg = {
        "fund_id": fund_id,
        "fund_return_source": rel,
        "predictors": predictors,
        "constraints": {
            "weights_nonneg": True,
            "weights_sum_to_one": True,
            "equity": {"min": equity[0], "max": equity[1]},
            "fixed_income": {"min": fi[0], "max": fi[1]},
        },
        "selection": {"method": "weight_floor", "weight_floor": 0.01,
                      "min_selection_freq": 0.6},
        "incumbent": {"t_threshold": 1.67},
    }
    with open(os.path.join(cfg.FUNDS_DIR, f"{fund_id}.yaml"), "w") as fh:
        yaml.safe_dump(fund_cfg, fh, sort_keys=False)


if __name__ == "__main__":
    build()
