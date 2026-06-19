"""Batch runner: iterate config/funds/*, run the A/B/C ablation, write results (§6, §8).

Funds are independent, so the per-fund work is parallelized with joblib. Each
fund produces an OOS metrics table (A/B/C), stability metrics, collinearity
diagnostics, and DM significance tests vs. Model C.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd

from . import config as cfg
from . import data as data_mod
from . import metrics as M
from .backtest import tag_regimes, walk_forward

MODELS = ("A", "B", "C")
MODEL_NAMES = {"A": "Incumbent (OLS+t)", "B": "Constrained LS", "C": "Constrained EN"}


def run_fund(fund, gcfg, ticker_map, *, models=MODELS, use_cache=True) -> dict:
    """Run the full ablation for a single fund and return a results dict."""
    X = data_mod.build_returns(fund.predictors, gcfg, ticker_map)
    y = data_mod.load_fund_returns(fund.fund_return_source, gcfg)
    X, y = data_mod.align_xy(X, y, gcfg)

    freq = gcfg["frequency"]
    dq = gcfg["cv"]["downside_quantile"]
    diagnostics = {
        "condition_number": M.condition_number(X),
        "vif": M.vif(X).to_dict(),
        "n_obs": int(len(X)),
    }

    wf, rows = {}, []
    for m in models:
        res = walk_forward(X, y, fund, gcfg, m, use_cache=use_cache)
        wf[m] = res
        yt, yp = res.oos_true.values, res.oos_pred.values
        regimes = tag_regimes(res.oos_true.index)
        rows.append({
            "model": m, "name": MODEL_NAMES[m],
            "oos_r2": M.oos_r2(yt, yp),
            "te_ann": M.tracking_error(yt, yp, freq),
            "rmse": M.rmse(yt, yp),
            "downside_te": M.downside_tracking_error(yt, yp, quantile=dq, frequency=freq),
            "turnover": M.turnover(res.weights_by_window, fund.predictors),
            "weight_std_mean": float(M.weight_std(res.weights_by_window, fund.predictors).mean()),
            "sign_flips": M.sign_flips(res.weights_by_window, fund.predictors),
            "hhi_stability": M.hhi_stability(res.weights_by_window, fund.predictors),
            "n_windows": res.n_windows,
            "regime_te": M.regime_conditional_te(yt, yp, regimes.values, freq),
        })
    metrics_df = pd.DataFrame(rows).set_index("model")

    # Significance vs. Model C (paired OOS errors) on the common OOS span.
    significance = {}
    if "C" in wf:
        c = wf["C"]
        for m in ("A", "B"):
            if m not in wf:
                continue
            common = c.oos_true.index.intersection(wf[m].oos_true.index)
            if len(common) >= 3:
                yt = c.oos_true.reindex(common).values
                pa = wf[m].oos_pred.reindex(common).values
                pc = c.oos_pred.reindex(common).values
                significance[f"{m}_vs_C"] = {
                    "dm": M.diebold_mariano(yt, pa, pc),
                    "te_diff_ci": M.bootstrap_te_diff_ci(yt, pa, pc),
                }

    return {
        "fund_id": fund.fund_id,
        "predictors": fund.predictors,
        "metrics": metrics_df,
        "diagnostics": diagnostics,
        "significance": significance,
        "wf": wf,
        "X": X, "y": y,
    }


def run_all(models=MODELS, *, n_jobs=None, use_cache=True,
            global_path=None, write=True) -> dict:
    """Run every fund in config/funds/ and write per-fund + summary outputs."""
    gcfg = cfg.load_global(global_path)
    ticker_map = cfg.load_ticker_map()
    funds = cfg.load_all_funds(ticker_map=ticker_map)
    if not funds:
        raise RuntimeError("no fund configs found under config/funds/")
    if n_jobs is None:
        n_jobs = gcfg.get("parallel", {}).get("n_jobs", -1)

    def _safe(fund):
        try:
            return run_fund(fund, gcfg, ticker_map, models=models, use_cache=use_cache)
        except Exception as exc:  # keep the batch alive; report per-fund failure
            warnings.warn(f"fund {fund.fund_id} failed: {exc}")
            return {"fund_id": fund.fund_id, "error": str(exc)}

    if n_jobs == 1 or len(funds) == 1:
        results = [_safe(f) for f in funds]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs)(delayed(_safe)(f) for f in funds)

    out = {r["fund_id"]: r for r in results}
    if write:
        _write_outputs(out)
    return out


def _write_outputs(results: dict) -> None:
    os.makedirs(cfg.OUTPUTS_DIR, exist_ok=True)
    summary_rows = []
    for fid, r in results.items():
        if "error" in r:
            summary_rows.append({"fund_id": fid, "error": r["error"]})
            continue
        fdir = os.path.join(cfg.OUTPUTS_DIR, fid)
        os.makedirs(fdir, exist_ok=True)
        r["metrics"].to_csv(os.path.join(fdir, "metrics.csv"))
        with open(os.path.join(fdir, "diagnostics.json"), "w") as fh:
            json.dump(r["diagnostics"], fh, indent=2, default=str)
        with open(os.path.join(fdir, "significance.json"), "w") as fh:
            json.dump(r["significance"], fh, indent=2, default=str)
        for m, wfr in r["wf"].items():
            wp = M.weight_paths_frame(wfr.weights_by_window, r["predictors"])
            wp.insert(0, "oos_start", [pd.Timestamp(d) for d in wfr.window_dates])
            wp.to_csv(os.path.join(fdir, f"weights_{m}.csv"), index=False)
        mc = r["metrics"]
        summary_rows.append({
            "fund_id": fid,
            "te_A": mc.loc["A", "te_ann"] if "A" in mc.index else np.nan,
            "te_C": mc.loc["C", "te_ann"] if "C" in mc.index else np.nan,
            "downside_te_A": mc.loc["A", "downside_te"] if "A" in mc.index else np.nan,
            "downside_te_C": mc.loc["C", "downside_te"] if "C" in mc.index else np.nan,
            "turnover_A": mc.loc["A", "turnover"] if "A" in mc.index else np.nan,
            "turnover_C": mc.loc["C", "turnover"] if "C" in mc.index else np.nan,
            "cond_number": r["diagnostics"]["condition_number"],
        })
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(cfg.OUTPUTS_DIR, "summary.csv"), index=False)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run the VA fund-mapping ablation.")
    ap.add_argument("--models", default="A,B,C")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--global", dest="global_path", default=None)
    args = ap.parse_args()
    res = run_all(models=tuple(args.models.split(",")), n_jobs=args.n_jobs,
                  use_cache=not args.no_cache, global_path=args.global_path)
    print(f"ran {len(res)} fund(s); outputs in {cfg.OUTPUTS_DIR}")
