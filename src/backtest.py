"""Walk-forward backtest engine (§8, §9).

Rolls/expands the training window, estimates weights, maps the next OOS block,
rolls, repeats. Hyperparameters (Model C) are selected *inside each window only*
(no look-ahead). Supports warm starts across adjacent windows and caches fitted
weights per (fund, window, model) so re-runs of the reporting layer are instant.

Note on repo layout: CLAUDE.md's tree lists backtest/metrics as .ipynb. They are
implemented as importable .py engine modules so runner.py can call them and the
test suite can exercise them; notebooks cannot be imported. This is the only
structural deviation from §10.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as cfg
from .config import FundConfig
from .models.constrained import fit_constrained_ls
from .models.elastic_net import fit_elastic_net
from .models.incumbent import fit_incumbent
from .tuning import expanding_splits, tune_elastic_net


@dataclass
class WalkForwardResult:
    fund_id: str
    model: str
    oos_pred: pd.Series                  # stitched OOS predictions, indexed by date
    oos_true: pd.Series                  # aligned fund returns over OOS periods
    weights_by_window: list[dict] = field(default_factory=list)
    window_dates: list = field(default_factory=list)   # OOS start date per window
    hyperparams: list[dict] = field(default_factory=list)
    n_windows: int = 0


def _windows(n: int, bt: dict):
    """Yield (train_idx, test_idx) per walk-forward step."""
    scheme = bt.get("scheme", "expanding")
    train_min = int(bt["train_min"])
    train_window = int(bt.get("train_window", train_min))
    test_size = int(bt["test_size"])
    step = int(bt["step"])
    origin = train_min
    while origin + 1 <= n:
        test_end = min(origin + test_size, n)
        if test_end <= origin:
            break
        if scheme == "rolling":
            tr_start = max(origin - train_window, 0)
        else:
            tr_start = 0
        train = np.arange(tr_start, origin)
        test = np.arange(origin, test_end)
        if len(train) >= train_min and len(test) >= 1:
            yield train, test
        origin += step


def _cache_key(fund_id: str, model: str, gcfg: dict) -> str:
    payload = json.dumps({"fund": fund_id, "model": model,
                          "bt": gcfg["backtest"], "freq": gcfg["frequency"]},
                         sort_keys=True)
    return hashlib.md5(payload.encode()).hexdigest()[:12]


def walk_forward(X: pd.DataFrame, y: pd.Series, fund: FundConfig, gcfg: dict,
                 model: str, *, use_cache: bool = True) -> WalkForwardResult:
    """Run a walk-forward backtest of `model` ('A'|'B'|'C') for one fund."""
    bt = gcfg["backtest"]
    predictors = list(X.columns)
    Xv, yv = X.values, y.values
    dates = X.index
    solver = gcfg["solver"]["name"]
    relaxed = bool(gcfg["elastic_net"].get("relaxed_simplex", False))

    cache_path = os.path.join(cfg.CACHE_DIR,
                              f"wf_{fund.fund_id}_{model}_{_cache_key(fund.fund_id, model, gcfg)}.parquet")
    if use_cache and gcfg.get("cache", {}).get("weights", True) and os.path.exists(cache_path):
        return _load_cached(cache_path, fund.fund_id, model, X, y)

    preds, trues, win_w, win_dates, hyper = [], [], [], [], []
    prev_w = None

    for train, test in _windows(len(yv), bt):
        Xtr, ytr = Xv[train], yv[train]

        if model == "A":
            res = fit_incumbent(Xtr, ytr, predictors, fund.classes,
                                fund.constraints,
                                t_threshold=fund.incumbent["t_threshold"],
                                solver=solver)
            w = res.weights
            hp = {"active": res.active, "dropped": res.dropped}
        elif model == "B":
            res = fit_constrained_ls(Xtr, ytr, predictors, fund.constraints,
                                     solver=solver,
                                     warm_start=_warm(prev_w, predictors))
            w = res.weights
            hp = {}
        elif model == "C":
            tr = tune_elastic_net(Xtr, ytr, predictors, fund.classes,
                                  fund.constraints, gcfg,
                                  selection=fund.selection)
            cv_splits = [s[0] for s in expanding_splits(
                len(ytr), gcfg["cv"]["n_splits"], embargo=gcfg["cv"]["embargo"])]
            res = fit_elastic_net(Xtr, ytr, predictors, fund.classes,
                                  fund.constraints, lam=tr.lam, alpha=tr.alpha,
                                  selection=fund.selection,
                                  cv_splits=cv_splits, relaxed_simplex=relaxed,
                                  solver=solver,
                                  warm_start=_warm(prev_w, predictors))
            w = res.weights
            hp = {"alpha": tr.alpha, "lam": tr.lam,
                  "best_alpha": tr.best_alpha, "best_lam": tr.best_lam,
                  "active": res.active, "dropped": res.dropped}
        else:
            raise ValueError(f"unknown model {model!r} (use 'A','B','C')")

        wv = np.array([w[p] for p in predictors])
        preds.append(pd.Series(Xv[test] @ wv, index=dates[test]))
        trues.append(pd.Series(yv[test], index=dates[test]))
        win_w.append(w)
        win_dates.append(dates[test][0])
        hyper.append(hp)
        prev_w = w

    oos_pred = pd.concat(preds) if preds else pd.Series(dtype=float)
    oos_true = pd.concat(trues) if trues else pd.Series(dtype=float)
    result = WalkForwardResult(
        fund_id=fund.fund_id, model=model, oos_pred=oos_pred, oos_true=oos_true,
        weights_by_window=win_w, window_dates=win_dates, hyperparams=hyper,
        n_windows=len(win_w),
    )
    if use_cache and gcfg.get("cache", {}).get("weights", True):
        _save_cached(cache_path, result, predictors)
    return result


def _warm(prev_w: dict | None, predictors: list[str]) -> np.ndarray | None:
    if prev_w is None:
        return None
    return np.array([prev_w.get(p, 0.0) for p in predictors])


def _save_cached(path: str, res: WalkForwardResult, predictors: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    for i, (d, w) in enumerate(zip(res.window_dates, res.weights_by_window)):
        row = {"window": i, "oos_start": pd.Timestamp(d)}
        row.update({f"w_{p}": w.get(p, 0.0) for p in predictors})
        row["hyper"] = json.dumps(res.hyperparams[i], default=str)
        rows.append(row)
    meta = pd.DataFrame(rows)
    pred = res.oos_pred.rename("pred").to_frame()
    pred["true"] = res.oos_true.values
    # Store both frames; meta in attrs via separate keys.
    meta.to_parquet(path)
    pred.to_parquet(path.replace(".parquet", "_pred.parquet"))


def _load_cached(path: str, fund_id: str, model: str,
                 X: pd.DataFrame, y: pd.Series) -> WalkForwardResult:
    meta = pd.read_parquet(path)
    pred = pd.read_parquet(path.replace(".parquet", "_pred.parquet"))
    predictors = list(X.columns)
    win_w, win_dates, hyper = [], [], []
    for _, r in meta.iterrows():
        win_w.append({p: float(r[f"w_{p}"]) for p in predictors})
        win_dates.append(r["oos_start"])
        hyper.append(json.loads(r["hyper"]))
    return WalkForwardResult(
        fund_id=fund_id, model=model,
        oos_pred=pred["pred"], oos_true=pred["true"],
        weights_by_window=win_w, window_dates=win_dates, hyperparams=hyper,
        n_windows=len(win_w),
    )


def tag_regimes(index: pd.DatetimeIndex) -> pd.Series:
    """Tag OOS periods into calm / covid / selloff_2022 regimes (§8)."""
    labels = []
    for d in index:
        d = pd.Timestamp(d)
        if pd.Timestamp("2020-02-01") <= d <= pd.Timestamp("2020-06-30"):
            labels.append("covid_2020")
        elif pd.Timestamp("2022-01-01") <= d <= pd.Timestamp("2022-12-31"):
            labels.append("selloff_2022")
        elif pd.Timestamp("2008-06-01") <= d <= pd.Timestamp("2009-06-30"):
            labels.append("gfc_2008")
        else:
            labels.append("calm")
    return pd.Series(labels, index=index)
