# VA Subaccount Fund Mapping — Hedging-Oriented Index Maps

Maps client variable-annuity (VA) subaccount funds onto a basket of investable
index proxies so the hedging desk can neutralize the market exposures driving
GMxB liabilities. This is a **hedging** model — the objective is low *out-of-
sample* basis risk in **stressed regimes** and **stable weights**, not best
in-sample fit. See [`CLAUDE.md`](CLAUDE.md) for the full specification.

## The three models (ablation ladder)

| Model | What | Why |
|-------|------|-----|
| **A** | Incumbent: constrained OLS + `|t|<1.67` backward elimination | baseline we benchmark against |
| **B** | Constrained LS (Sharpe-style RBSA), no penalty | isolates the effect of constraints |
| **C** | Constrained + Elastic-Net penalty (QP) + elimination loop | the new model — stabilizes weights under collinearity |

All three carry the same business constraints: `w >= 0`, `sum(w) = 1`, and
equity / fixed-income aggregate bounds.

### Why ridge, not lasso (§5)
Because `w >= 0` and `sum(w) = 1`, we always have `||w||_1 = 1`, so the L1 term
is a **constant** inside the feasible region and does no selection. Only the L2
term works — and L2's grouping effect is exactly the fix for multicollinearity.
Selection comes from the **elimination loop**, not from L1.

## Quick start (offline)

```bash
pip install -r requirements.txt
python -m scripts.make_fixtures      # synthetic data + 2 sample fund configs
python -m src.runner                 # run the A/B/C ablation over all funds
pytest -q                            # full test suite
```

Outputs land in `outputs/`:
- `summary.csv` — cross-fund headline (TE, downside TE, turnover, condition #)
- `outputs/<fund_id>/` — per-fund `metrics.csv`, `weights_{A,B,C}.csv`,
  `diagnostics.json`, `significance.json`, and figures (incl. the
  redundant-ETF stability demo).

## Dropping in real data

1. **Predictors** — confirm/adjust [`config/ticker_map.csv`](config/ticker_map.csv).
   Several series are **not on yfinance** (Bloomberg `*TRUU` codes, the short
   rate); supply those as `data/overrides/<name>.csv` (`source = override`).
2. **Fund (y) series** — insurance-dedicated subaccounts have no public ticker;
   supply each as a CSV referenced by `fund_return_source` (date + NAV/return).
3. **Per-fund configs** — one `config/funds/<fund_id>.yaml` each, with the
   client-specified predictor subset and constraints (§6).
4. Delete `data/cache/*.parquet` (the synthetic fixtures) so real prices pull.

### Special data handling (§4.2)
- **FX**: `^FTSE` is GBP; converted to USD via `GBPUSD` when `fx.convert_to_usd`.
- **Rates**: the short-rate leg is a *rate*, not a price — converted to a
  per-period cash return (`rate/100/periods_per_year`), never `pct_change`d.
  LIBOR is discontinued; default the override to SOFR / T-bill.
- **TR vs price**: ETF Adj Close approximates total return but isn't identical
  to Bloomberg `*TRUU` — a known basis source.

## Validation methodology (§8)
Everything is judged **out-of-sample** and on **weight stability** — never on
in-sample fit (OLS wins there by construction). Walk-forward backtest with
per-window hyperparameter tuning; time-series CV with embargo (no random
K-fold); downside/regime-conditional tracking error; turnover / sign-flip /
HHI stability; VIF + condition number; Diebold-Mariano + bootstrap CI for
significance vs. Model C.

## Repo layout
```
config/   global.yaml, ticker_map.csv, funds/<fund_id>.yaml
data/     cache/ (parquet), overrides/ (user series + funds/)
src/      data, config, constraints, models/{incumbent,constrained,elastic_net},
          tuning, backtest, metrics, runner, report
scripts/  make_fixtures.py
tests/    pytest suite
outputs/  per-fund results + comparison report
```

> **Note on layout:** `CLAUDE.md` §10 lists `backtest`/`metrics` as `.ipynb`.
> They are implemented as importable `.py` engine modules (notebooks can't be
> imported by `runner.py` or tested) — the only structural deviation from §10.
