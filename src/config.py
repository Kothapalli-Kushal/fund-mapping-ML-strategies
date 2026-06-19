"""Configuration loading and validation (§6, §11).

Loads the global config, the ticker map, and per-fund configs, and validates
each fund config on load:
  - every predictor exists in the ticker map;
  - equity/FI group bounds are feasible given the fund's predictor classes
    (don't require 60% equity if no equity predictors are listed);
  - all bounds within [0, 1] and eq.min + fi.min <= 1 <= eq.max + fi.max.

Validation is strict and fails loudly: we never silently change a fund's
client-specified predictor set or constraints (§11).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import yaml

# Repo root = parent of this file's directory (src/).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, "config")
FUNDS_DIR = os.path.join(CONFIG_DIR, "funds")
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
OVERRIDES_DIR = os.path.join(DATA_DIR, "overrides")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")


class ConfigError(ValueError):
    """Raised when a config file is missing, malformed, or infeasible."""


def load_global(path: str | None = None) -> dict[str, Any]:
    """Load config/global.yaml."""
    path = path or os.path.join(CONFIG_DIR, "global.yaml")
    if not os.path.exists(path):
        raise ConfigError(f"global config not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_ticker_map(path: str | None = None) -> pd.DataFrame:
    """Load config/ticker_map.csv indexed by canonical predictor `name`.

    Required columns: name, class, source, ticker, currency, is_rate.
    `class` is one of EQ / FI / FX (FX rows are FX helpers, not predictors).
    """
    path = path or os.path.join(CONFIG_DIR, "ticker_map.csv")
    if not os.path.exists(path):
        raise ConfigError(f"ticker map not found: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    required = {"name", "class", "source", "ticker", "currency", "is_rate"}
    missing = required - set(df.columns)
    if missing:
        raise ConfigError(f"ticker_map.csv missing columns: {sorted(missing)}")
    df["is_rate"] = df["is_rate"].str.strip().str.lower().isin({"true", "1", "yes"})
    df["class"] = df["class"].str.strip().str.upper()
    df["source"] = df["source"].str.strip().str.lower()
    df = df.set_index("name", drop=False)
    if df.index.duplicated().any():
        dups = df.index[df.index.duplicated()].tolist()
        raise ConfigError(f"duplicate predictor names in ticker_map.csv: {dups}")
    return df


@dataclass
class GroupBound:
    """An aggregate weight bound over a class of predictors (e.g. equity)."""

    members: list[str]          # predictor names in this group (within the fund)
    min: float
    max: float


@dataclass
class Constraints:
    """Per-fund constraint set (§6)."""

    weights_nonneg: bool = True
    weights_sum_to_one: bool = True
    groups: dict[str, GroupBound] = field(default_factory=dict)


@dataclass
class FundConfig:
    """Resolved, validated configuration for a single fund run."""

    fund_id: str
    fund_return_source: str           # path (relative to data/overrides or absolute)
    predictors: list[str]
    classes: dict[str, str]           # predictor -> EQ/FI
    constraints: Constraints
    selection: dict[str, Any]
    incumbent: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def equity_predictors(self) -> list[str]:
        return [p for p in self.predictors if self.classes[p] == "EQ"]

    @property
    def fi_predictors(self) -> list[str]:
        return [p for p in self.predictors if self.classes[p] == "FI"]


def _validate_group(name: str, spec: dict, members: list[str]) -> GroupBound:
    lo = float(spec.get("min", 0.0))
    hi = float(spec.get("max", 1.0))
    if not (0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0):
        raise ConfigError(f"{name} bounds must be within [0,1], got [{lo},{hi}]")
    if lo > hi:
        raise ConfigError(f"{name} min ({lo}) > max ({hi})")
    if not members and (lo > 0):
        raise ConfigError(
            f"{name} requires min weight {lo} but the fund lists no {name} predictors"
        )
    if members and hi == 0:
        raise ConfigError(
            f"{name} max is 0 but the fund lists {name} predictors {members}"
        )
    return GroupBound(members=members, min=lo, max=hi)


def load_fund(path: str, ticker_map: pd.DataFrame | None = None) -> FundConfig:
    """Load and validate a single config/funds/<fund_id>.yaml file."""
    if ticker_map is None:
        ticker_map = load_ticker_map()
    if not os.path.exists(path):
        raise ConfigError(f"fund config not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    fund_id = raw.get("fund_id")
    if not fund_id:
        raise ConfigError(f"{path}: missing fund_id")
    predictors = raw.get("predictors") or []
    if not predictors:
        raise ConfigError(f"{fund_id}: no predictors listed")

    # Predictors must exist in the ticker map.
    unknown = [p for p in predictors if p not in ticker_map.index]
    if unknown:
        raise ConfigError(f"{fund_id}: predictors not in ticker_map: {unknown}")

    classes = {p: ticker_map.loc[p, "class"] for p in predictors}
    bad_class = {p: c for p, c in classes.items() if c not in ("EQ", "FI")}
    if bad_class:
        raise ConfigError(
            f"{fund_id}: predictors must be class EQ or FI, got {bad_class}"
        )

    c = raw.get("constraints", {}) or {}
    groups: dict[str, GroupBound] = {}
    eq_lo = fi_lo = 0.0
    eq_hi = fi_hi = 1.0
    if "equity" in c:
        gb = _validate_group("equity", c["equity"],
                             [p for p in predictors if classes[p] == "EQ"])
        groups["equity"] = gb
        eq_lo, eq_hi = gb.min, gb.max
    if "fixed_income" in c:
        gb = _validate_group("fixed_income", c["fixed_income"],
                             [p for p in predictors if classes[p] == "FI"])
        groups["fixed_income"] = gb
        fi_lo, fi_hi = gb.min, gb.max

    # Joint feasibility with sum(w) == 1 (§6): eq.min+fi.min <= 1 <= eq.max+fi.max.
    if c.get("weights_sum_to_one", True) and ("equity" in c and "fixed_income" in c):
        if eq_lo + fi_lo > 1.0 + 1e-9:
            raise ConfigError(
                f"{fund_id}: equity.min+fi.min = {eq_lo + fi_lo} > 1 (infeasible)"
            )
        if eq_hi + fi_hi < 1.0 - 1e-9:
            raise ConfigError(
                f"{fund_id}: equity.max+fi.max = {eq_hi + fi_hi} < 1 (infeasible)"
            )

    constraints = Constraints(
        weights_nonneg=bool(c.get("weights_nonneg", True)),
        weights_sum_to_one=bool(c.get("weights_sum_to_one", True)),
        groups=groups,
    )

    selection = raw.get("selection", {}) or {}
    selection.setdefault("method", "weight_floor")
    selection.setdefault("weight_floor", 0.01)
    selection.setdefault("min_selection_freq", 0.6)

    incumbent = raw.get("incumbent", {}) or {}
    incumbent.setdefault("t_threshold", 1.67)

    return FundConfig(
        fund_id=fund_id,
        fund_return_source=raw.get("fund_return_source", ""),
        predictors=list(predictors),
        classes=classes,
        constraints=constraints,
        selection=selection,
        incumbent=incumbent,
        raw=raw,
    )


def load_all_funds(funds_dir: str | None = None,
                   ticker_map: pd.DataFrame | None = None) -> list[FundConfig]:
    """Load every config/funds/*.yaml."""
    funds_dir = funds_dir or FUNDS_DIR
    if ticker_map is None:
        ticker_map = load_ticker_map()
    paths = sorted(
        os.path.join(funds_dir, f)
        for f in os.listdir(funds_dir)
        if f.endswith((".yaml", ".yml"))
    )
    return [load_fund(p, ticker_map) for p in paths]
