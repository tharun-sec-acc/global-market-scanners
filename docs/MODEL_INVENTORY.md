# Model Inventory — directive §3 coverage audit (2026-12-04)

Honest mapping of every model family the master directive lists vs what
actually exists in `apex/ml/zoo.py` + `apex/ml/statistical.py` +
`apex/ml/deep.py` + `apex/ml/foundation.py`. **Runnable** = passes
`zoo_status` deps check on this machine (torch 2.15 cpu, catboost,
lightgbm, xgboost, sklearn, statsmodels installed). Stubs return honest
errors — never fake factories.

Zoo totals: **43 registered / 27 runnable** + statistical runners
(ARIMA/SARIMA/GARCH/EGARCH/Kalman/GMM) + foundation adapters
(Chronos verified, TimesFM written).

## STATISTICAL — implemented & runnable

| directive asks | status | where |
|---|---|---|
| ARIMA, SARIMA | ✅ runnable | `statistical.run_series(model="arima"/"sarima")` |
| GARCH, EGARCH | ✅ runnable | `statistical` (arch/statsmodels) |
| Kalman Filter | ✅ runnable | `statistical` (statsmodels MLEModel) |
| Gaussian Mixture regime (HMM alt) | ✅ runnable | `statistical` `gmm` — hmmlearn lacks cp314 wheel |
| Quantile regression | ✅ runnable | `ml/quantile.py` (5 GBM quantile fits) |
| PCA / Factor analysis | ✅ via sklearn | in zoo classical path |

## STATISTICAL — listed but NOT implemented (honest gaps)

AR/MA/ARMA explicit, ARIMAX/SARIMAX, VAR/VARX/VECM, BVAR, TVP-VAR,
Kalman Smoother (only filter), full state-space, GJR/TGARCH/APARCH/
IGARCH/FIGARCH/HARCH, DCC/BEKK-GARCH, Stochastic Vol, Bayesian
Regression/BMA/BSTS, GP (sklearn GP regressor exists but not wired),
HMM/Markov-switching, PELT/CUSUM/Page-Hinkley, Fama-MacBeth, panel
regression, Engle-Granger/Johansen, OU process, Sparse PCA, ICA,
EVT/GEV/GPD, copulas, GAM/GLM/LOESS/LOWESS/Huber/Theil-Sen,
bootstrap, ADF/KPSS/PP/Ljung-Box/Hurst unit tests.

*Assessment*: the econometrics surface is the thinnest family. Highest
value additions for stock prediction: **Hurst exponent, ADF/KPSS
stationarity tests, OU half-life (pairs), EVT tail fits, DCC-GARCH
correlations** — all feasible on existing bars via statsmodels/arch.

## CLASSICAL ML — implemented & runnable

| directive asks | status |
|---|---|
| Linear/Ridge/Lasso/ElasticNet | ✅ `ridge_reg lasso_reg elastic_net bayes_ridge` |
| Logistic Regression | ✅ `logistic_reg numpy_logistic` |
| SVM/SVR | ✅ `svc_clf svr_reg` |
| RF/ExtraTrees/GBM/HistGB | ✅ `rf_* et_* hgb_*` |
| XGBoost/LightGBM/CatBoost | ✅ `xgb_* lgbm_* catboost_*` |
| LambdaMART (LTR) | ✅ `lgbm_rank` — LightGBM lambdarank via `evaluate_ranker` (per-date groups from dataset keys) |
| Isolation Forest (anomaly) | ✅ `iso_forest` |
| KNN, LDA/QDA, AdaBoost, DT, KMeans/DBSCAN/HDBSCAN, LOF, PLS, RankNet/ListNet, GP | ❌ not wired (sklearn has most; other rankers need LTR labels) |

## DEEP LEARNING — implemented & runnable

| directive asks | status |
|---|---|
| MLP, ResMLP | ✅ `mlp mlp_reg resmlp_clf resmlp_reg` (torch) |
| LSTM (+reg) | ✅ `lstm lstm_reg` via `--sequence` |
| TCN, Transformer, PatchTST, N-BEATS, DeepAR, InceptionTime, ResNet1D, Attn-LSTM, BiLSTM/GRU, RNN/GRU, iTransformer, Informer, Autoformer, FEDformer, Crossformer, TimesNet, TSMixer, N-HiTS, autoencoders/VAE/GAN/TimeGAN | ❌ honest stubs (need seq-native architectures) |
| TCN/transformer candidates | `neuralforecast`/`darts`/`gluonts` docs catalogued — install pending |

## FOUNDATION MODELS — adapters (not zoo-runnable by design)

| model | status |
|---|---|
| Chronos | ✅ installed, `foundation-eval` verified live (MSFT RMSE 0.0179 vs naive 0.0473) |
| TimesFM | ✅ installed, adapter written (unverified live) |
| Moirai, TinyTimeMixer, Lag-Llama, Chronos-Bolt, uni2ts, granite-tsfm | ❌ not installed (deps/weights) — catalogued in sources.py |

## REINFORCEMENT LEARNING — stubs only

`ppo_portfolio`, `a2c_portfolio` registered as honest stubs — need
stable_baselines3 + env/reward spec. Directive forbids live trading;
RL is allocation research only. Q-learning/DQN/DDQN/Dueling/DDPG/TD3/
SAC/A3C: not implemented.

## ALPHA DISCOVERY

- `apex/research/alphasearch.py` — bounded automated search over
  zoo × feature-blocks × tasks with walk-forward confirm + FSM
  lifecycle (`alpha_candidates`/`alpha_experiments` tables).
- Genetic programming / symbolic regression (gplearn, PySR): not
  installed — catalogued as candidate.

## META / ENSEMBLE (directive §7) — this pass

| method | status |
|---|---|
| Out-of-fold stacking | ✅ `ml/meta.py` logistic meta on OOF only |
| Dynamic model averaging | ✅ `dma_weights` — recency-decayed OOF loss |
| Bayesian model averaging | ✅ `bma_weights`/`bma_predict` — BIC-weighted subsets |
| Regime-aware weighting | ✅ `regime_meta_weights`/`regime_predict` (needs regime col in OOF) |
| Rank aggregation / LTR / correlation-aware selection | ◐ LTR ✅ (`lgbm_rank` + `evaluate_ranker`); rank aggregation/correlation-aware selection ❌ pending |
| `decide --meta-method logistic|dma|bma` + `--ablation` | ✅ wired; ablation = leave-one-member-out OOF refits |

## FEATURE FAMILIES (directive §4)

| family | status |
|---|---|
| OHLCV/price, technical, momentum, volatility, liquidity, fundamentals | ✅ 54 features in `features.py` (registry v2) |
| Macro (FRED/COT), news-attention | ✅ `ml/external.py` — opt-in `external=True` |
| Earnings revisions, ownership/institutional, derivatives, sector/industry, commodity/FX exposure, breadth, graph, alt-data | ❌ data sources absent or pending (13F, options chains, GNN graph) |

## Priority gaps (by leverage)

1. **Econometrics tests** (Hurst/ADF/OU/EVT) — cheap, honest, adds
   regime/risk features.
2. **Sequence-native DL** (TCN/PatchTST via neuralforecast or custom)
   — the deep family is MLP/LSTM only.
3. ~~**LTR/rank objectives**~~ — ✅ done: `lgbm_rank` (LambdaRank)
   routed through `zoo.evaluate_ranker` with per-date groups; metric =
   mean per-date rank IC. RankNet/ListNet still open.
4. **Graph data** — supplier/customer/ownership edges before any GNN.
5. **RL** — lowest priority; research-only per directive.
