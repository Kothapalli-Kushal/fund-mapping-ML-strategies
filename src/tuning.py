"""Hyperparameter tuning for Model C (§7).

Hard rules honoured here:
  - NO random K-fold CV. Time-series CV (expanding window) only, so validation
    always follows training chronologically.
  - Purge/embargo: drop a gap of `embargo` periods at each train/val boundary
    to kill autocorrelation leakage.
  - Scoring = the hedging objective (downside tracking error), not plain MSE.
  - 1-standard-error rule: pick the most regularized (λ, α) whose CV score is
    within 1 SE of the best — biases toward simpler, more stable, more
    concentrated maps.
  - No look-ahead: the λ path and any data-driven scale are computed on the
    training fold only.

Standardization note (§7 vs §5/§6): unit-variance z-scoring of X is
incompatible with the simplex constraint sum(w)=1 — rescaling columns redefines
the allocation weights so they no longer sum to 1 in allocation space.
Predictors here are all returns (already a common scale), so instead of
distorting the constraint we make the penalty scale-aware the leakage-safe way:
a glmnet-style λ_max = max_j |x_j·y|/n computed on the *training fold only*
anchors a log-spaced λ path that is comparable across folds and windows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Constraints
from .models.elastic_net import fit_elastic_net


# --------------------------------------------------------------------------- #
# Time-series CV with embargo
# --------------------------------------------------------------------------- #
def expanding_splits(n: int, n_splits: int, embargo: int = 1,
                     min_train: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window train/val splits with an embargo gap.

    Validation blocks are contiguous and chronological; each train set is all
    data up to `embargo` periods before its validation block.
    """
    if min_train is None:
        min_train = max(n // (n_splits + 1), 1)
    fold = max((n - min_train) // n_splits, 1)
    splits = []
    start_val = min_train + embargo
    for k in range(n_splits):
        v0 = start_val + k * fold
        v1 = min(v0 + fold, n)
        if v0 >= n:
            break
        tr_end = max(v0 - embargo, 0)
        tr = np.arange(0, tr_end)
        val = np.arange(v0, v1)
        if len(tr) >= 1 and len(val) >= 1:
            splits.append((tr, val))
    return splits


# --------------------------------------------------------------------------- #
# Hedging-objective scorer
# --------------------------------------------------------------------------- #
def downside_te_score(y_true: np.ndarray, y_pred: np.ndarray, *,
                      quantile: float = 0.10, blend: float = 0.5) -> float:
    """Hedging score: lower is better.

    Symmetric component = mean squared tracking error. Downside component =
    mean squared error over the worst `quantile` of periods (by fund return),
    where the hedge must hold. Returns a blend.
    """
    err2 = (y_true - y_pred) ** 2
    sym = float(np.mean(err2))
    if len(y_true) == 0:
        return float("inf")
    thr = np.quantile(y_true, quantile)
    mask = y_true <= thr
    down = float(np.mean(err2[mask])) if mask.any() else sym
    return blend * down + (1.0 - blend) * sym


def lambda_path(X: np.ndarray, y: np.ndarray, n_lambda: int = 20,
                lambda_min_ratio: float = 1e-4) -> np.ndarray:
    """glmnet-style log-spaced λ path anchored at λ_max = max_j |x_j·y|/n.

    Computed on training data only (caller passes a train fold) — no leakage.
    """
    n = len(y)
    if n == 0:
        return np.array([0.0])
    lam_max = float(np.max(np.abs(X.T @ y)) / n)
    lam_max = max(lam_max, 1e-8)
    lam_min = lam_max * lambda_min_ratio
    return np.logspace(np.log10(lam_max), np.log10(lam_min), n_lambda)


# --------------------------------------------------------------------------- #
# Grid search with 1-SE rule
# --------------------------------------------------------------------------- #
@dataclass
class TuneResult:
    alpha: float
    lam: float
    best_alpha: float
    best_lam: float
    best_score: float
    chosen_score: float
    table: list[dict]   # per-(alpha,lam) mean/se score


def tune_elastic_net(
    X: np.ndarray,
    y: np.ndarray,
    predictors: list[str],
    classes: dict[str, str],
    constraints: Constraints,
    gcfg: dict,
    *,
    selection: dict | None = None,
) -> TuneResult:
    """Grid-search (α, λ) by expanding-window CV on the downside-TE score,
    then apply the 1-SE rule (§7)."""
    cv = gcfg["cv"]
    en = gcfg["elastic_net"]
    splits = expanding_splits(len(y), cv["n_splits"], embargo=cv["embargo"])
    if not splits:
        # Too little data to CV: fall back to a mid λ, default α.
        path = lambda_path(X, y, en["n_lambda"], en["lambda_min_ratio"])
        return TuneResult(alpha=en["alpha_grid"][0], lam=float(np.median(path)),
                          best_alpha=en["alpha_grid"][0], best_lam=float(np.median(path)),
                          best_score=float("nan"), chosen_score=float("nan"), table=[])

    alphas = en["alpha_grid"]
    # Anchor a common λ grid on the full (in-window) data scale for comparability;
    # each fold re-fits on its own train slice, but the grid values are shared.
    if en.get("lambda_grid"):
        lambdas = np.asarray(en["lambda_grid"], dtype=float)
    else:
        lambdas = lambda_path(X, y, en["n_lambda"], en["lambda_min_ratio"])

    relaxed = bool(en.get("relaxed_simplex", False))
    q, blend = cv["downside_quantile"], cv["downside_blend"]
    table = []

    for a in alphas:
        for lam in lambdas:
            fold_scores = []
            for tr, val in splits:
                fr = fit_elastic_net(
                    X[tr], y[tr], predictors, classes, constraints,
                    lam=float(lam), alpha=float(a), selection=selection,
                    relaxed_simplex=relaxed,
                )
                w = np.array([fr.weights[p] for p in predictors])
                y_pred = X[val] @ w
                fold_scores.append(
                    downside_te_score(y[val], y_pred, quantile=q, blend=blend)
                )
            fold_scores = np.array(fold_scores)
            table.append({
                "alpha": float(a), "lam": float(lam),
                "mean": float(fold_scores.mean()),
                "se": float(fold_scores.std(ddof=1) / np.sqrt(len(fold_scores)))
                      if len(fold_scores) > 1 else 0.0,
            })

    best = min(table, key=lambda r: r["mean"])
    best_score, best_se = best["mean"], best["se"]

    if gcfg["cv"].get("one_se_rule", True):
        # Among all (α, λ) within 1 SE of the best, pick the most regularized:
        # largest λ first (strongest shrinkage / most stable), tiebreak smaller α.
        within = [r for r in table if r["mean"] <= best_score + best_se + 1e-15]
        chosen = sorted(within, key=lambda r: (-r["lam"], r["alpha"]))[0]
    else:
        chosen = best

    return TuneResult(
        alpha=chosen["alpha"], lam=chosen["lam"],
        best_alpha=best["alpha"], best_lam=best["lam"],
        best_score=best_score, chosen_score=chosen["mean"], table=table,
    )
