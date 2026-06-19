"""Data layer: download, cache, ticker map, overrides, returns, FX, rates (§4).

Design rules from CLAUDE.md:
  - Batch-download from yfinance once, cache to data/cache/*.parquet, recompute
    returns from cache. Never re-pull per fund.
  - Use auto-adjusted close (approximates total return; includes distributions).
  - Returns frequency configurable (default monthly); simple or log returns.
  - Align all series on a common calendar; ffill/drop per config policy.
  - FX: GBP series (^FTSE) converted to USD via GBPUSD when fx.convert_to_usd.
  - Rates (3M short rate): NOT a price — never pct_change. Convert the annualized
    rate level to a per-period cash return (rate/100/periods_per_year) (§4.2).
  - Funds (y) and Bloomberg/LIBOR series come from user override CSVs, not yfinance.
"""
from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd

from . import config as cfg

# Pandas period-end resample aliases.
_RESAMPLE_ALIAS = {"daily": None, "weekly": "W-FRI", "monthly": "ME"}


# --------------------------------------------------------------------------- #
# yfinance download + cache
# --------------------------------------------------------------------------- #
def _cache_path(name: str) -> str:
    return os.path.join(cfg.CACHE_DIR, f"{name}.parquet")


def download_prices(tickers: dict[str, str], gcfg: dict,
                    force: bool = False) -> pd.DataFrame:
    """Batch-download auto-adjusted close for a {name: yf_ticker} map.

    Caches per-name parquet under data/cache/. Returns a wide DataFrame of
    daily close prices indexed by date, columns = canonical predictor names.
    Names already cached (and not `force`) are read from disk; only the
    missing ones hit the network, and they are fetched in a single batch.
    """
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    out: dict[str, pd.Series] = {}
    to_fetch: dict[str, str] = {}

    for name, tkr in tickers.items():
        cp = _cache_path(name)
        if (not force) and os.path.exists(cp):
            s = pd.read_parquet(cp)["price"]
            s.name = name
            out[name] = s
        else:
            to_fetch[name] = tkr

    if to_fetch:
        fetched = _yf_batch(list(to_fetch.values()), gcfg)
        for name, tkr in to_fetch.items():
            if tkr not in fetched.columns:
                raise RuntimeError(f"yfinance returned no data for {name} ({tkr})")
            s = fetched[tkr].dropna()
            s.name = name
            s.to_frame("price").to_parquet(_cache_path(name))
            out[name] = s

    df = pd.DataFrame(out).sort_index()
    df.index = pd.to_datetime(df.index)
    return df


def _yf_batch(yf_tickers: list[str], gcfg: dict) -> pd.DataFrame:
    """Single batched yfinance download returning a {ticker: close} frame."""
    import yfinance as yf

    data = yf.download(
        yf_tickers,
        start=gcfg.get("start"),
        end=gcfg.get("end"),
        auto_adjust=True,      # adjusted close approximates total return (§4)
        progress=False,
        group_by="column",
    )
    # yfinance returns a column MultiIndex (field, ticker) for multiple tickers,
    # or a flat frame for a single ticker.
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"].copy()
    else:
        close = data[["Close"]].copy()
        close.columns = yf_tickers[:1]
    return close


# --------------------------------------------------------------------------- #
# Overrides (funds, Bloomberg codes, rates) (§4.1)
# --------------------------------------------------------------------------- #
def load_override_series(name: str, *, is_rate: bool = False,
                         base_dir: str | None = None) -> pd.Series:
    """Load a user-supplied override series from data/overrides/<name>.csv.

    CSV must have a date column (first column or named 'date') and a value
    column (second column or named 'value'/'price'/'rate'). Rate overrides hold
    annualized rate *levels* (percent), not prices.
    """
    base_dir = base_dir or cfg.OVERRIDES_DIR
    path = os.path.join(base_dir, f"{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"override series '{name}' expected at {path} (user must supply it)"
        )
    return _read_dated_csv(path, name)


def load_fund_returns(source: str, gcfg: dict) -> pd.Series:
    """Load a fund's return (y) series from an override file (§4.2).

    `source` is resolved relative to data/overrides/ (e.g.
    'overrides/funds/ab_...csv' or 'funds/ab_...csv'). The file may contain
    either a price/NAV level or a return series; we detect and normalise to
    period returns at the configured frequency.
    """
    path = source
    if not os.path.isabs(path):
        # Allow paths written relative to data/ or data/overrides/.
        cand = [
            os.path.join(cfg.DATA_DIR, source),
            os.path.join(cfg.OVERRIDES_DIR, source),
        ]
        path = next((c for c in cand if os.path.exists(c)), cand[0])
    if not os.path.exists(path):
        raise FileNotFoundError(f"fund return source not found: {source} ({path})")

    raw = _read_dated_csv(path, "fund")
    return _to_returns(raw, gcfg, is_rate=False, is_return_series=_looks_like_returns(raw))


def _read_dated_csv(path: str, name: str) -> pd.Series:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date", df.columns[0])
    val_candidates = [cols.get(k) for k in ("value", "price", "rate", "nav", "return")]
    val_col = next((c for c in val_candidates if c), None)
    if val_col is None:
        val_col = [c for c in df.columns if c != date_col][0]
    s = pd.Series(
        pd.to_numeric(df[val_col], errors="coerce").values,
        index=pd.to_datetime(df[date_col]),
        name=name,
    ).dropna().sort_index()
    return s


def _looks_like_returns(s: pd.Series) -> bool:
    """Heuristic: a return series sits near 0 with small dispersion; a price/NAV
    level does not. Used only for fund (y) override auto-detection."""
    return bool(s.abs().median() < 0.5 and s.mean() < 0.5)


# --------------------------------------------------------------------------- #
# Returns construction
# --------------------------------------------------------------------------- #
def _resample(s: pd.Series, frequency: str) -> pd.Series:
    alias = _RESAMPLE_ALIAS.get(frequency)
    if alias is None:
        return s
    return s.resample(alias).last()


def _periods_per_year(gcfg: dict) -> int:
    freq = gcfg.get("frequency", "monthly")
    return int(gcfg["rate_leg"]["periods_per_year"][freq])


def _to_returns(level: pd.Series, gcfg: dict, *, is_rate: bool,
                is_return_series: bool = False) -> pd.Series:
    """Convert a level (price or rate) or an already-return series to period
    returns at the configured frequency."""
    freq = gcfg.get("frequency", "monthly")
    if is_rate:
        # Cash leg: annualized rate level -> per-period return (§4.2). Resample
        # the rate by period-end, then divide; never pct_change a rate.
        r = _resample(level, freq)
        return (r / 100.0 / _periods_per_year(gcfg)).rename(level.name)
    if is_return_series:
        # Already returns: just align to the period grid by compounding within.
        if _RESAMPLE_ALIAS.get(freq) is None:
            return level
        return (1.0 + level).resample(_RESAMPLE_ALIAS[freq]).prod() - 1.0
    # Price level -> returns.
    px = _resample(level, freq)
    if gcfg.get("return_type", "simple") == "log":
        return np.log(px).diff().rename(level.name)
    return px.pct_change().rename(level.name)


def build_returns(predictors: Iterable[str], gcfg: dict,
                  ticker_map: pd.DataFrame | None = None,
                  *, force_download: bool = False) -> pd.DataFrame:
    """Build the aligned period-return matrix X for the requested predictors.

    Handles source routing (yfinance vs override), FX conversion of local-
    currency series, the rate/cash leg, and the missing-data policy.
    """
    if ticker_map is None:
        ticker_map = cfg.load_ticker_map()
    predictors = list(predictors)
    unknown = [p for p in predictors if p not in ticker_map.index]
    if unknown:
        raise KeyError(f"unknown predictors (not in ticker_map): {unknown}")

    # --- gather yfinance price-level series (incl. FX helper if needed) ---
    yf_needed: dict[str, str] = {}
    need_fx = False
    for p in predictors:
        row = ticker_map.loc[p]
        if row["is_rate"]:
            continue
        if row["source"] == "yfinance":
            yf_needed[p] = row["ticker"]
            if gcfg["fx"]["convert_to_usd"] and row["currency"] != gcfg["fx"]["base_currency"]:
                need_fx = True
    if need_fx and "GBPUSD" in ticker_map.index:
        yf_needed["GBPUSD"] = ticker_map.loc["GBPUSD", "ticker"]

    prices = (download_prices(yf_needed, gcfg, force=force_download)
              if yf_needed else pd.DataFrame())

    # --- FX-convert local-currency price levels to USD (§4.2) ---
    if need_fx and "GBPUSD" in prices.columns:
        fx = prices["GBPUSD"].reindex(prices.index).ffill()
        for p in predictors:
            row = ticker_map.loc[p]
            if (row["source"] == "yfinance" and not row["is_rate"]
                    and row["currency"] == "GBP" and p in prices.columns):
                prices[p] = prices[p] * fx

    # --- compute returns per predictor ---
    series: dict[str, pd.Series] = {}
    for p in predictors:
        row = ticker_map.loc[p]
        if row["is_rate"]:
            lvl = load_override_series(p, is_rate=True)
            series[p] = _to_returns(lvl, gcfg, is_rate=True)
        elif row["source"] == "override":
            lvl = load_override_series(p)
            series[p] = _to_returns(lvl, gcfg, is_rate=False,
                                    is_return_series=_looks_like_returns(lvl))
        else:
            if p not in prices.columns:
                raise RuntimeError(f"no price data for {p}")
            series[p] = _to_returns(prices[p], gcfg, is_rate=False)

    X = pd.DataFrame(series)[predictors]
    return _apply_missing_policy(X, gcfg)


def _apply_missing_policy(df: pd.DataFrame, gcfg: dict) -> pd.DataFrame:
    pol = gcfg.get("missing_policy", {})
    method = pol.get("method", "ffill")
    if method == "ffill":
        df = df.ffill(limit=int(pol.get("max_ffill", 2)))
    return df.dropna(how="any")


def align_xy(X: pd.DataFrame, y: pd.Series, gcfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Inner-join X and y on the common calendar; enforce min_obs."""
    df = X.join(y.rename("__y__"), how="inner").dropna(how="any")
    min_obs = int(gcfg.get("missing_policy", {}).get("min_obs", 24))
    if len(df) < min_obs:
        raise ValueError(
            f"only {len(df)} aligned observations (< min_obs={min_obs}); "
            "check calendars / overrides"
        )
    y_out = df.pop("__y__")
    return df, y_out
