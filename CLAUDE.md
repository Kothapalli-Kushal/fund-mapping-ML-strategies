1. Purpose & objective

This project maps client variable-annuity (VA) subaccount funds onto a basket of
investable index proxies, so the hedging desk can neutralize the market exposures
that drive GMxB liabilities.

This is a hedging model, not a return-seeking model. The objective is to
minimize basis risk between the mapped proxy and the actual fund — with explicit
priority on downside / stressed-regime tracking and weight stability, even at
the cost of a little average in-sample fit. A map that tracks well in calm markets but
decouples in a crash is a failure, because that is exactly when the guarantee is
in-the-money and the hedge must hold.

Concretely, "less risky, not more returns" means, in priority order:


Low out-of-sample tracking error in down / stressed regimes (asymmetric basis risk).
Stable weights over time (low turnover → lower hedge rebalancing cost and operational risk).
Low average out-of-sample tracking error.



2. What's changing and why

The incumbent model is OLS with constraints and a t-stat backward-elimination loop.
With overlapping index predictors it suffers multicollinearity: coefficients/weights
are unstable, flip signs, and swing across re-estimation windows. The fit is fine; the
weights are not trustworthy, which is a real problem because they feed the hedge.

The new model keeps every business constraint but replaces the OLS core with a
constrained, L2-penalized (ridge / Elastic-Net) solver to stabilize weights under
collinearity. See §5 for the important note on why L2 — not L1 — does the work here.

We build both models in the same codebase so they can be compared head-to-head (§8).


3. Two models to implement

Both are solved per fund, using only that fund's client-specified predictor subset
and that fund's constraints (§6).

Model A — Incumbent (baseline, reproduce faithfully)


OLS regression: y = Xw (y = fund return, X = index-proxy returns).
Constraints: w >= 0, sum(w) = 1, plus equity/fixed-income aggregate bounds (§6).
Backward elimination loop: fit, compute each predictor's t-stat; if any retained
predictor has |t| < 1.67 (one-sided ~5% threshold), drop the single least-significant
predictor and re-run the whole fit. Repeat until all retained predictors have |t| >= 1.67.

Keep this loop exactly — it is the incumbent behavior we are benchmarking against.





Model B — Constrained, no penalty (ablation rung)


Same constraints as A, but no t-stat elimination and no penalty. Pure constrained
least squares (Sharpe-style RBSA). Isolates the effect of constraints alone.


Model C — New model: Constrained + Elastic-Net penalty


Minimize (1/2n)·‖y − Xw‖²₂ + λ·( α·‖w‖₁ + ((1−α)/2)·‖w‖²₂ )
Subject to: w >= 0, sum(w) = 1, equity/FI aggregate bounds (§6).
Selection (replacing the t < 1.67 drop): Elastic-Net elimination loop — solve, drop
predictors whose weight is below weight_floor (default 0.01) and unstable across CV
folds, re-solve; repeat until stable. Configurable; see §6 selection.
α, λ tuned per §7.



The three models form an ablation ladder (A → B → C) so we can attribute any
improvement to the constraints vs. the penalty, not just assert it.




4. Data layer (yfinance) — read this carefully


Pull with yfinance, batch-download once, cache to data/cache/*.parquet,
recompute returns from cache. Never re-pull per fund.
Use Adj Close (approximates total return for ETF proxies; includes distributions).
Returns frequency is configurable (config/global.yaml: frequency). Default: monthly
(common for VA fund mapping). Daily/weekly supported.
Align all series on a common calendar, drop/forward-fill per config policy, and
compute simple or log returns per config (default: simple).


4.1 Ticker mapping — several predictors are NOT on yfinance

The predictor list mixes index quotes (fine), ETF proxies (fine), and Bloomberg index
codes + a rate, which yfinance cannot serve. Use config/ticker_map.csv with an
override mechanism: if a series has source = override, load it from
data/overrides/<name>.csv (user supplies) instead of yfinance.

Proposed default mapping (USER MUST CONFIRM — proxies are choices, not facts):

PredictorClassyfinanceNoteS&P 500EQ^GSPCdirectS&P MidCap 400EQ^MIDdirectNasdaq 100EQ^NDXdirectRussell 2000EQ^RUTdirectFTSE 100EQ^FTSEdirect (note GBP — see below)MSCI Emerging MarketsEQEEMETF proxyMSCI EAFEEQEFAETF proxyRussell 1000 GrowthEQIWFETF proxyDJ US Real Estate TR (DJUSRET)EQIYRETF proxyUS Agg BondFIAGGETF proxyUS High YieldFIHYGETF proxyLF97TRUU (Bloomberg)FIoverridenot on yfinance; HYG/JNK as fallback proxyLD07TRUU (Bloomberg)FIoverridenot on yfinance3M LIBORFIoverrideit's a rate, not a price — see §4.2; LIBOR is discontinued

4.2 Special handling


FX: ^FTSE is in GBP; either convert to USD (multiply by GBPUSD) or document that
it's a local-currency proxy. Flag in config.
3M LIBOR is a rate, not a price. Do not pct_change a rate level. Treat it as
the cash / short-rate leg: convert the annualized rate to a per-period return
(rate/100/periods_per_year), or treat as the risk-free floor. LIBOR is discontinued —
default to a SOFR-based or T-bill (BIL) override and document the choice.
TR vs price: Bloomberg *TRUU codes are total-return; ETF Adj Close approximates TR
but is not identical. Note this as a known basis source.
The funds themselves (AB VPS subaccounts, etc.) are insurance-dedicated and usually
have no public ticker — fund return series (y) must come from user override files
in data/overrides/funds/. Do not assume they're on yfinance.



5. ⚠ Core mathematical note: why ridge, not lasso, on the simplex

Because the constraints force w >= 0 and sum(w) = 1, we always have
‖w‖₁ = Σwᵢ = 1. The L1 term is therefore a constant and performs no selection or
shrinkage inside the feasible region. Only the L2 term does real work, and L2 is
exactly the right tool here: it shrinks correlated predictors together (grouping effect),
which is the direct fix for the multicollinearity instability.

Consequences for the build:


Keep α as a tunable knob for generality, but expect its effect to be muted under
the active constraints; the meaningful penalty is (1−α)·L2. Default α low (≈0.1–0.3).
Sparsity / selection must come from the elimination loop (§3 Model C), not from L1.
Optionally offer a relaxed mode that drops the hard sum(w)=1 (renormalize post-hoc)
so L1 becomes active — only if the user wants genuine Lasso selection. Default: off.


Do not write code that assumes Lasso will zero out weights under the simplex. It won't.


6. Per-fund configuration system

Each fund is one run with its own predictor subset and constraints, specified by the
client up front. Store one file per fund in config/funds/<fund_id>.yaml:

yamlfund_id: AB_VPS_DISCOVERY_VALUE_A
fund_return_source: overrides/funds/ab_vps_discovery_value_a.csv   # y series
predictors:                      # client-specified X subset (subset of ticker_map)
  - SP500
  - RUSSELL_1000_GROWTH
  - MSCI_EAFE
  - US_AGG
constraints:
  weights_nonneg: true           # w >= 0
  weights_sum_to_one: true       # sum(w) = 1
  equity:                        # aggregate equity weight bound
    min: 0.55
    max: 0.75                    # use min==max for an equality constraint
  fixed_income:
    min: 0.25
    max: 0.45
selection:                       # Model C elimination loop
  method: weight_floor           # weight_floor | stability | none
  weight_floor: 0.01
  min_selection_freq: 0.6        # for stability method (fraction of CV folds)
incumbent:                       # Model A
  t_threshold: 1.67


Equity/FI membership of each predictor comes from the class column in ticker_map.csv
(EQ/FI). The equity/FI constraints are group-sum bounds over those memberships.
A batch runner iterates all config/funds/*.yaml, runs the requested models, and
writes results per fund. Parallelize across funds (see §9).
Validate each config on load: predictors exist in ticker_map; equity/FI bounds are
feasible with the chosen predictor classes (e.g. don't require 60% equity if no equity
predictors are listed); bounds within [0,1] and eq.min + fi.min <= 1 <= eq.max + fi.max.



7. Hyperparameter tuning (Model C)

Hard rule: no random K-fold CV. Returns are serially dependent; random folds leak
future into past. Any reviewer will reject results built that way.


Splitter: time-series CV (TimeSeriesSplit or custom expanding-window) so validation
always follows training chronologically.
Purge/embargo: drop a small gap (embargo periods, default 1–3) at each train/val
boundary to kill autocorrelation leakage across the split.
Grid: α ∈ {0.1, 0.3, 0.5, 0.7, 0.9} (biased low per §5), λ log-spaced path.
Scoring = the hedging objective, not plain MSE. Score folds on downside tracking
error (squared error conditional on the fund being in its left tail, e.g. worst 10% of
periods) — optionally a blend with symmetric TE. Custom scorer required.
One-standard-error rule: pick the most regularized (λ, α) whose CV score is within
1 SE of the best. Deliberately biases toward simpler, more stable, more concentrated maps
— the right bias for hedging.
Standardize inside the fold (fit scaler on train only) via a Pipeline, so no leakage.
Penalty is scale-sensitive, so this matters.
Re-tune per walk-forward window (most honest) and log chosen (α, λ) over time.
Large drift in chosen hyperparameters is a red flag about basket/window choice.


Implementation note: the constrained + penalized solve is a small QP (use cvxpy),
not stock sklearn.ElasticNet (which gives positive=True but not sum(w)=1 or group
bounds). Use sklearn only for fast λ-path scaffolding if helpful; the production solve is QP.


8. Testing & validation methodology

The whole case lives out-of-sample and in weight stability — never compare in-sample
fit (OLS wins there by construction; it proves nothing).


Ablation ladder: evaluate A, B, C on identical data/windows/baskets. Show where value
comes from (constraints vs. penalty), so "the penalty does nothing" can't be argued.
Walk-forward: roll/expand training window; estimate weights, map the next OOS block,
roll, repeat. Hyperparameters selected inside each window only.
Metrics, three buckets:

Accuracy: OOS R², annualized tracking error, RMSE.
Hedging-specific (headline): downside/asymmetric tracking error (error in fund's
worst 5–10% of periods); regime-conditional TE.
Stability (the payoff): per-weight std across windows, turnover Σ|wₜ − wₜ₋₁|,
sign-flip counts, HHI concentration stability.
Collinearity diagnostics (motivation): VIF per predictor, condition number of XᵀX.



Significance, don't eyeball: Diebold-Mariano test on OOS squared errors (A vs C,
B vs C); bootstrap CI on the tracking-error difference. Across funds, treat as paired
and watch multiple-comparisons inflation.
Redundant-ETF injection (most persuasive demo): add a near-duplicate (e.g. SPY + IVV)
to a basket; plot OLS weight paths (spaghetti, offsetting swings) vs. Model C (stable).
One chart sells this to non-technical stakeholders.
Regime splits: tag OOS periods (calm / 2020 COVID / 2022 selloff); report every metric
per regime. The new model's margin is usually largest in stress — which is what hedging
cares about.


Fairness: the true incumbent is A (constrained + t-drop). Compare against A honestly;
don't strawman with unconstrained OLS. Name the fit-vs-stability tradeoff explicitly.


9. Performance / speed


Download once, cache to parquet, reuse. Compute the returns matrix once.
Per-fund QP is small (≤ ~15 predictors) → fast. The cost is funds × walk-forward windows
× CV grid. Mitigate: coarse α grid, log-spaced λ path, warm-start QP across adjacent
windows, and parallelize across funds (joblib.Parallel). Funds are independent.
Cache fitted weights per (fund, window) so re-runs of just the reporting layer are instant.
Target: a full multi-fund walk-forward should run in minutes, not hours, on a laptop.



10. Suggested repo structure

.
├── CLAUDE.md
├── config/
│   ├── global.yaml            # frequency, return type, windows, embargo, FX policy
│   ├── ticker_map.csv         # predictor -> source/ticker + class (EQ/FI)
│   └── funds/<fund_id>.yaml    # one per fund (§6)
├── data/
│   ├── cache/                  # parquet price/return cache
│   └── overrides/              # user-supplied series yfinance can't provide
│       └── funds/              # fund (y) return series
├── src/
│   ├── data.py                 # download, cache, ticker map, overrides, returns, FX, rate handling
│   ├── constraints.py          # build w>=0, sum=1, equity/FI group bounds
│   ├── models/
│   │   ├── incumbent.py        # Model A (OLS + t<1.67 backward elimination)
│   │   ├── constrained.py      # Model B (constrained LS / RBSA)
│   │   └── elastic_net.py      # Model C (constrained + EN penalty QP + elimination loop)
│   ├── tuning.py               # time-series CV, purge/embargo, custom downside-TE scorer, 1-SE rule
│   ├── backtest.ipynb             # walk-forward engine, warm starts, parallel-by-fund
│   ├── metrics.ipynb              # accuracy, downside TE, stability, VIF, condition number, DM test
│   ├── runner.py               # batch over config/funds/*, ablation A/B/C
│   └── report.py               # tables + plots (incl. redundant-ETF + regime charts)
├── tests/
└── outputs/                    # per-fund results, comparison report


11. Guardrails (do NOT)


Do not use random K-fold CV on returns. Time-series CV + embargo only.
Do not select hyperparameters or scale features using the full sample (no look-ahead).
Do not compare models in-sample as evidence.
Do not expect L1 to produce sparsity under the simplex (§5).
Do not assume the funds or the Bloomberg/LIBOR series are on yfinance — use overrides.
Do not pct_change the LIBOR rate level (§4.2).
Do not silently change a fund's client-specified predictor set or constraints.



12. Build order (phased)


Data & config plumbing — ticker map, overrides, caching, returns, validation. Stub a
tiny fixture so the pipeline runs end-to-end before real data arrives.
Constraints + Model A — reproduce the incumbent exactly (t<1.67 loop); sanity-check
on fixtures.
Models B & C — constrained LS, then constrained EN QP + elimination loop.
Tuning — time-series CV, custom downside-TE scorer, 1-SE rule.
Backtest + metrics — walk-forward, stability/diagnostic/DM metrics, parallel-by-fund.
Reporting — ablation tables, regime splits, redundant-ETF demo chart.


Get steps 1–2 running on fixtures first so the user can drop in real data and immediately
benchmark the incumbent.