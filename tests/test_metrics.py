"""Metrics: accuracy, stability, diagnostics, DM test (§8)."""
import numpy as np
import pandas as pd

from src import metrics as M


def test_accuracy_metrics():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.04, 120)
    assert abs(M.oos_r2(y, y) - 1.0) < 1e-12
    assert M.rmse(y, y) < 1e-12
    assert M.tracking_error(y, y) < 1e-12


def test_stability_metrics():
    w1 = {"a": 0.5, "b": 0.5}
    w2 = {"a": 0.6, "b": 0.4}
    preds = ["a", "b"]
    assert M.turnover([w1, w2], preds) > 0
    assert M.turnover([w1, w1], preds) == 0
    assert M.sign_flips([{"a": 0.0, "b": 1.0}, {"a": 0.5, "b": 0.5}], preds) == 1
    assert abs(M.hhi({"a": 1.0, "b": 0.0}) - 1.0) < 1e-12


def test_vif_and_condition_number_flag_collinearity():
    rng = np.random.default_rng(1)
    x1 = rng.normal(0, 1, 200)
    df = pd.DataFrame({"x1": x1, "x1_dup": x1 + rng.normal(0, 1e-3, 200),
                       "x2": rng.normal(0, 1, 200)})
    v = M.vif(df)
    assert v["x1"] > 10 and v["x1_dup"] > 10  # collinear pair => high VIF
    assert M.condition_number(df) > 50


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 0.04, 200)
    good = y + rng.normal(0, 0.005, 200)   # tight
    bad = y + rng.normal(0, 0.03, 200)     # loose
    dm = M.diebold_mariano(y, bad, good)   # A=bad, B=good
    assert dm["stat"] > 0                  # positive => B (good) more accurate
    assert dm["pvalue"] < 0.05
