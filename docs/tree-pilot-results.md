# XGBoost/LightGBM tree pilot results

Run date: 2026-08-22. Plan:
`39adfa4c85c1c389a9165615af5e9cb7fdf1798c423e050f6112bd379a588d07`.

## Scope and integrity

- 12/12 jobs completed, zero failed.
- Train: 104,420 rows / 20 symbols through 2024-01-08.
- Validation: 2,120 rows / the same 20 symbols, 2024-02-14 to 2024-07-17.
- Test: 756 rows / six unseen symbols (`DBC`, `EEM`, `EFA`, `QQQ`, `XLK`, `XLRE`),
  2024-08-22 to 2025-02-24.
- Six paired OOF partitions and 4,536 standardized OOF rows.
- All 12 model checksums pass; OOF keys are unique and required numeric values are finite.
- `time_final` was not accessed. Router, deep models and RL were not trained.

## Classification

| Model | Horizon | AUC | Log loss | Brier | Accuracy | ECE |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 1 | 0.532 | 0.6894 | 0.2481 | 0.532 | 0.0187 |
| LightGBM | 5 | 0.556 | 0.6909 | 0.2489 | 0.500 | 0.0659 |
| LightGBM | 20 | **0.691** | **0.6356** | **0.2228** | **0.619** | 0.0861 |
| XGBoost | 1 | 0.543 | 0.6870 | 0.2470 | 0.544 | **0.0091** |
| XGBoost | 5 | 0.571 | 0.6916 | 0.2493 | 0.496 | 0.0521 |
| XGBoost | 20 | 0.587 | 0.6786 | 0.2429 | 0.548 | 0.0607 |

All six classifiers beat the constant-prior baseline on AUC, Brier and log loss. Accuracy
does not consistently improve because it depends on a fixed 0.5 decision threshold.

Validation-only Platt scaling helped both h1 models, but degraded test calibration and loss
for both h5 models and XGBoost h20. LightGBM h20 improved log loss/Brier slightly but ECE
worsened. Calibration policy must therefore be reviewed before full OOF; this test result
must not be used to tune and then re-score the same pilot fold as if it were untouched.

## Regression

| Model | Horizon | Rank IC | Pearson IC | MAE | RMSE | R² | Direction accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 1 | -0.026 | -0.051 | 0.005884 | 0.008002 | -0.016 | 0.537 |
| LightGBM | 5 | 0.099 | 0.098 | 0.017387 | 0.022214 | 0.008 | 0.529 |
| LightGBM | 20 | 0.093 | **0.128** | 0.029327 | 0.038678 | 0.060 | **0.608** |
| XGBoost | 1 | 0.091 | 0.114 | 0.005888 | 0.007940 | -0.001 | 0.470 |
| XGBoost | 5 | 0.000 | 0.000 | 0.017507 | 0.022309 | -0.000 | 0.528 |
| XGBoost | 20 | **0.105** | 0.121 | **0.028899** | **0.038226** | **0.082** | 0.598 |

The strongest preliminary signal is h20. LightGBM h5 also shows positive cross-sectional
ranking. XGBoost h5 stopped at iteration 0 and produced a constant return forecast; it is
not a useful regression expert in this pilot. One fold is insufficient to establish stable
alpha or select a production model.

## Uncertainty

Mean predicted standard deviation is conservative relative to realized RMSE. Empirical
1.96-sigma coverage ranges from 95.1% to 97.5% across the six model/horizon pairs. This is
acceptable for an initial risk input, although calibration across more regimes is required.

## Decision

The pilot establishes that the pipeline trains and that some predictive signal exists in
this held-asset period, especially at 20 days. It does not yet prove stable alpha, trading
utility, router value or portfolio performance. No model is automatically promoted.

Before authorizing the 660-job tree OOF stage, review:

1. calibration policy for horizons 5/20;
2. XGBoost h5 regression collapse;
3. additional naive baselines (historical mean, momentum, logistic regression, random
   forest);
4. trading metrics including turnover, costs, Sharpe, Sortino, drawdown and CVaR.
