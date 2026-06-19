"""Evaluation metrics (§8): accuracy, hedging-specific, stability, diagnostics.

The case lives out-of-sample and in weight stability — never in in-sample fit.
All accuracy/hedging metrics here operate on OOS predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_PPY = {"daily": 252, "weekly": 52, "monthly": 12}


def _ppy(frequency: str) -> int:
    return _PPY.get(frequency, 12)


# --------------------------------------------------------------------------- #
# Accuracy
# --------------------------------------------------------------------------- #
def oos_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def tracking_error(y_true: np.ndarray, y_pred: np.ndarray,
                   frequency: str = "monthly", annualize: bool = True) -> float:
    """Std of the tracking difference (fund - proxy), optionally annualized."""
    diff = np.asarray(y_true) - np.asarray(y_pred)
    te = float(np.std(diff, ddof=1)) if len(diff) > 1 else float("nan")
    return te * np.sqrt(_ppy(frequency)) if annualize else te


# --------------------------------------------------------------------------- #
# Hedging-specific (headline)
# --------------------------------------------------------------------------- #
def downside_tracking_error(y_true: np.ndarray, y_pred: np.ndarray, *,
                            quantile: float = 0.10, frequency: str = "monthly",
                            annualize: bool = True) -> float:
    """Tracking-error RMS over the fund's worst `quantile` of periods (§8)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return float("nan")
    thr = np.quantile(y_true, quantile)
    mask = y_true <= thr
    if not mask.any():
        return float("nan")
    rms = float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))
    return rms * np.sqrt(_ppy(frequency)) if annualize else rms


def regime_conditional_te(y_true: np.ndarray, y_pred: np.ndarray,
                          regimes: np.ndarray, frequency: str = "monthly") -> dict:
    """Tracking error within each regime label (e.g. calm / covid / 2022)."""
    y_true, y_pred, regimes = map(np.asarray, (y_true, y_pred, regimes))
    out = {}
    for r in pd.unique(regimes):
        m = regimes == r
        if m.sum() >= 2:
            out[str(r)] = tracking_error(y_true[m], y_pred[m], frequency)
    return out


# --------------------------------------------------------------------------- #
# Stability (the payoff)
# --------------------------------------------------------------------------- #
def weight_paths_frame(weights_by_window: list[dict], predictors: list[str]) -> pd.DataFrame:
    """Stack per-window weight dicts into a (window x predictor) frame."""
    return pd.DataFrame(
        [[w.get(p, 0.0) for p in predictors] for w in weights_by_window],
        columns=predictors,
    )


def weight_std(weights_by_window: list[dict], predictors: list[str]) -> pd.Series:
    """Per-predictor std of weight across windows."""
    return weight_paths_frame(weights_by_window, predictors).std(ddof=1)


def turnover(weights_by_window: list[dict], predictors: list[str]) -> float:
    """Mean per-step turnover Σ_i |w_{t,i} - w_{t-1,i}| across windows."""
    wf = weight_paths_frame(weights_by_window, predictors).values
    if len(wf) < 2:
        return 0.0
    return float(np.mean(np.sum(np.abs(np.diff(wf, axis=0)), axis=1)))


def sign_flips(weights_by_window: list[dict], predictors: list[str],
               tol: float = 1e-6) -> int:
    """Count of sign changes across windows (active<->zero counts as a flip)."""
    wf = weight_paths_frame(weights_by_window, predictors).values
    if len(wf) < 2:
        return 0
    active = (wf > tol).astype(int)
    return int(np.sum(np.abs(np.diff(active, axis=0))))


def hhi(weights: dict, predictors: list[str] | None = None) -> float:
    """Herfindahl concentration of a weight vector (Σ w_i^2)."""
    vals = np.array(list(weights.values()) if predictors is None
                    else [weights.get(p, 0.0) for p in predictors])
    return float(np.sum(vals ** 2))


def hhi_stability(weights_by_window: list[dict], predictors: list[str]) -> float:
    """Std of HHI across windows (lower = more stable concentration)."""
    series = [hhi(w, predictors) for w in weights_by_window]
    return float(np.std(series, ddof=1)) if len(series) > 1 else 0.0


# --------------------------------------------------------------------------- #
# Collinearity diagnostics (motivation)
# --------------------------------------------------------------------------- #
def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor per predictor."""
    cols = list(X.columns)
    out = {}
    Xv = X.values
    for i, c in enumerate(cols):
        others = np.delete(Xv, i, axis=1)
        if others.shape[1] == 0:
            out[c] = 1.0
            continue
        A = np.column_stack([np.ones(len(Xv)), others])
        beta, *_ = np.linalg.lstsq(A, Xv[:, i], rcond=None)
        resid = Xv[:, i] - A @ beta
        ss_res = float(resid @ resid)
        ss_tot = float(np.sum((Xv[:, i] - Xv[:, i].mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        out[c] = 1.0 / (1.0 - r2) if r2 < 1 - 1e-12 else np.inf
    return pd.Series(out)


def condition_number(X: pd.DataFrame) -> float:
    """Condition number of XᵀX (large => severe multicollinearity)."""
    XtX = X.values.T @ X.values
    return float(np.linalg.cond(XtX))


# --------------------------------------------------------------------------- #
# Significance: Diebold-Mariano on OOS squared errors (§8)
# --------------------------------------------------------------------------- #
def diebold_mariano(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                    h: int = 1) -> dict:
    """DM test on squared-error loss. Positive stat => model B more accurate
    than A (loss_a > loss_b). Returns stat and two-sided p-value.

    Uses a small-sample (Harvey-Leybourne-Newbold) correction.
    """
    from scipy import stats

    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    d = (y_true - pred_a) ** 2 - (y_true - pred_b) ** 2
    n = len(d)
    if n < 3:
        return {"stat": float("nan"), "pvalue": float("nan"), "n": n}
    dbar = float(d.mean())
    # Newey-West long-run variance with (h-1) lags.
    gamma0 = float(np.mean((d - dbar) ** 2))
    lrv = gamma0
    for k in range(1, h):
        if k >= n:
            break
        cov = float(np.mean((d[k:] - dbar) * (d[:-k] - dbar)))
        lrv += 2 * (1 - k / h) * cov
    var_dbar = lrv / n
    if var_dbar <= 0:
        return {"stat": float("nan"), "pvalue": float("nan"), "n": n}
    stat = dbar / np.sqrt(var_dbar)
    # HLN small-sample correction.
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= corr
    pval = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return {"stat": float(stat), "pvalue": float(pval), "n": n, "dbar": dbar}


def bootstrap_te_diff_ci(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                         n_boot: int = 2000, alpha: float = 0.05,
                         seed: int = 12345) -> dict:
    """Bootstrap CI for TE(A) - TE(B) on OOS data (positive => B tracks tighter)."""
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(y_true)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        te_a = np.std(y_true[idx] - pred_a[idx], ddof=1)
        te_b = np.std(y_true[idx] - pred_b[idx], ddof=1)
        diffs[b] = te_a - te_b
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(diffs.mean()), "lo": float(lo), "hi": float(hi)}
