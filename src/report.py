"""Reporting: ablation tables + plots, incl. the redundant-ETF and regime demos (§8).

matplotlib only (no seaborn). Figures are written to outputs/<fund>/ or a
supplied directory. The redundant-ETF demo is the headline chart: it shows OLS
weight paths swinging (offsetting spaghetti) vs. Model C's stable paths.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics as M


def ablation_table(result: dict) -> pd.DataFrame:
    """Tidy A/B/C comparison table for one fund (headline OOS + stability cols)."""
    cols = ["name", "oos_r2", "te_ann", "downside_te", "turnover",
            "weight_std_mean", "sign_flips", "hhi_stability", "n_windows"]
    return result["metrics"][cols].copy()


def plot_weight_paths(wf_result, predictors, ax=None, title=None):
    """Spaghetti plot of per-predictor weight paths across walk-forward windows."""
    wf = M.weight_paths_frame(wf_result.weights_by_window, predictors)
    wf.index = [pd.Timestamp(d) for d in wf_result.window_dates]
    ax = ax or plt.gca()
    for p in predictors:
        ax.plot(wf.index, wf[p], marker="o", ms=3, lw=1.2, label=p)
    ax.set_ylabel("weight")
    ax.set_title(title or f"Weight paths — {wf_result.model}")
    ax.axhline(0, color="0.7", lw=0.8)
    ax.legend(fontsize=6, ncol=2, loc="upper right")
    return ax


def plot_redundant_etf_demo(results_by_model: dict, predictors, out_path=None):
    """Headline chart: OLS (A) weight spaghetti vs. Model C stability (§8).

    Pass a dict {'A': wf_A, 'C': wf_C}. Best run on a basket seeded with a
    near-duplicate predictor (e.g. SP500 + an S&P 500 ETF)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    plot_weight_paths(results_by_model["A"], predictors, ax=axes[0],
                      title="Model A (incumbent): unstable weights")
    plot_weight_paths(results_by_model["C"], predictors, ax=axes[1],
                      title="Model C (constrained EN): stable weights")
    fig.suptitle("Redundant-predictor stress: weight-path stability", fontweight="bold")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_oos_tracking(wf_result, out_path=None):
    """Cumulative OOS fund vs. mapped proxy."""
    fig, ax = plt.subplots(figsize=(10, 4))
    cum_t = (1 + wf_result.oos_true).cumprod()
    cum_p = (1 + wf_result.oos_pred).cumprod()
    ax.plot(cum_t.index, cum_t, label="fund (actual)", lw=1.5)
    ax.plot(cum_p.index, cum_p, label=f"proxy map ({wf_result.model})", lw=1.5, ls="--")
    ax.set_title(f"OOS cumulative tracking — {wf_result.fund_id} / {wf_result.model}")
    ax.legend()
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


def regime_table(result: dict) -> pd.DataFrame:
    """Per-regime tracking error for each model."""
    rows = {}
    for m, row in result["metrics"].iterrows():
        rows[m] = row["regime_te"]
    return pd.DataFrame(rows).T


def write_fund_report(result: dict, out_dir=None) -> dict:
    """Write the standard figure set for one fund; returns paths."""
    from . import config as cfg
    out_dir = out_dir or os.path.join(cfg.OUTPUTS_DIR, result["fund_id"])
    os.makedirs(out_dir, exist_ok=True)
    preds = result["predictors"]
    paths = {}

    if {"A", "C"} <= set(result["wf"]):
        p = os.path.join(out_dir, "redundant_etf_demo.png")
        plot_redundant_etf_demo({k: result["wf"][k] for k in ("A", "C")}, preds, p)
        paths["redundant_demo"] = p
    for m, wfr in result["wf"].items():
        p = os.path.join(out_dir, f"oos_tracking_{m}.png")
        plot_oos_tracking(wfr, p)
        paths[f"tracking_{m}"] = p

    ablation_table(result).to_csv(os.path.join(out_dir, "ablation_table.csv"))
    regime_table(result).to_csv(os.path.join(out_dir, "regime_te.csv"))
    return paths
