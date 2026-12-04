# Study report

## Research question and scope

This experiment forecasts observed daily sales for a fixed basket in **city 0,
first-level category 15** of FreshRetailNet-LT. It asks whether promotion plans,
historical weather and stockout information improve forecasts one and seven
days ahead.

The basket contains 240 store–product pairs, 140 stores and 20 products.
Anonymized identifiers define the scope. Sales retain the publisher's normalized
measurement scale. The full daily aggregate covers 14 April 2024–20 July 2025,
with 463 dates and 111,120 contributing pair-date observations.

The source is [Dingdong-Inc/FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT).
The exact revision and original hashes are recorded in [the data profile](data/data_profile.json).
Source attribution and transformations are documented in [DATA_LICENSE.md](DATA_LICENSE.md).

## Cohort definition and daily preparation

The fixed roster was selected using the year ending 13 April 2025. Eligibility
requires complete daily records, a positive historical mean, at most 20%
zero-sale days, at least 20 promoted and non-promoted dates, at least 20
stockout and non-stockout dates, and five distinct discount values. Official
evaluation identities restrict the candidate roster. Evaluation sales do not
enter the screening statistics.

This creates a stable surviving cohort. Interpret the results within the
selected basket, with limited support for new or intermittent items.

[prepare_daily.py](prepare_daily.py) verifies the two source hashes, keeps
the fixed identities and checks duplicate pair-date keys and daily coverage.
The same 240 pairs must contribute every day.

```python
frame["promotion"] = frame.discount.lt(1 - 1e-9) | frame.activity_flag.eq(1)
frame["discount_depth"] = 1 - frame.discount
daily = frame.groupby("dt").agg(
    observed_pairs=("sale_amount", "size"),
    total_sales=("sale_amount", "sum"),
    promotion_share=("promotion", "mean"),
    mean_discount_depth=("discount_depth", "mean"),
    activity_share=("activity_flag", "mean"),
    mean_stockout_hours=("stock_hour6_22_cnt", "mean"),
)
```

Sales are summed. Promotion coverage, activity coverage and discount depth are
averaged across the roster. Weather and stockout measurements use pair-weighted
averages. Stores with more selected products contribute more weight.
The released calendar flag must be consistent across all records on a date.

Simultaneous zero temperature, humidity and wind values are flagged during
preparation. Affected weather values become missing before aggregation.
Training-window median imputation handles missing predictors. The selected
historical basket has no such flagged weather rows.

![Historical daily observations](figures/data_overview.png)

The shaded dates, 10–15 June, form an advance-notice gap. Outcomes from these
dates can enter later fits and features as they become observed.

## Forecast origins and predictor availability

For target day (t) and horizon (h), the forecast origin is the end of day
(t-h). Observed sales, weather and stockouts stop at that origin. Calendar
information is known in advance. Target-day promotion fields proxy plans
assumed available at the origin. The dataset has no historical plan-release
timestamps, so this is a conditional experimental assumption.

For a 16 June target, the one-day model uses observations through 15 June
and the seven-day model through 9 June. The implementation shifts observed
predictors by the horizon before calculating rolling statistics.

```python
sales_at_origin = daily["total_sales"].shift(horizon)
features["sales_mean_7"] = sales_at_origin.rolling(7).mean()
features["sales_mean_28"] = sales_at_origin.rolling(28).mean()
features["avg_temperature_at_origin"] = daily["avg_temperature"].shift(horizon)
```

At (h=7), the trailing seven-day sales statistic ends seven days before
the target. A seven-day horizon still produces one forecast per daily origin.

## Chronological development and holdout design

| Phase | Target dates in 2025 | Purpose |
|---|---|---|
| Development window 1 | 21 April–4 May | Hyperparameter comparison |
| Development window 2 | 5–18 May | Hyperparameter comparison |
| Development window 3 | 19 May–1 June | Hyperparameter comparison |
| Development window 4 | 2–9 June | Complete development with 50 target days |
| Rolling holdout window 5 | 16–29 June | Evaluate frozen model choices |
| Rolling holdout window 6 | 30 June–13 July | Refit using newly observed history |
| Official fixed origin | 13 July end of day | Predict 14 July at h=1 and 20 July at h=7 |

All development labels are observable on 9 June. This equals the first
seven-day holdout origin. The code checks that the latest selection label
does not exceed the earliest holdout origin.

```python
selection_end = forecasts.loc[forecasts.phase.eq("development"), "target_date"].max()
first_test_origin = forecasts.loc[forecasts.phase.eq("rolling_holdout"), "origin"].min()
assert selection_end <= first_test_origin
```

Each regression model refits at the first origin of a window and keeps its
parameters fixed within that window. Features update as each origin advances.
For holdout window 6, one-day models fit through 29 June and seven-day models
through 23 June. Previously observed holdout outcomes can legitimately enter
this later fit.

The tuning routine selects each model's hyperparameters on base-feature
development MAE and reuses them across feature groups. The main model and
feature group for each horizon are also selected using development MAE.
Development predictions replay configurations chosen with the complete
development period, so their role is model comparison.

## Feature ablations

| Feature group | Predictors |
|---|---|
| `sales_calendar` | Historical lags and means, weekdays, released calendar flag, linear trend and two annual Fourier harmonics |
| `plus_promotion` | Baseline plus target-day promotion coverage, mean discount depth and activity coverage |
| `plus_weather` | Promotion features plus weather observed at the origin |
| `plus_stockout` | Promotion features plus origin stockout hours and their trailing mean |
| `plus_weather_stockout` | Promotion features plus both historical driver groups |

All groups use the same target dates. Annual terms use sine and cosine at
harmonics 1 and 2, with a 365.2425-day period. There is approximately one annual
cycle of training support, which limits confidence in annual extrapolation.

## Models and course connection

The model families follow the [Machine Learning & Forecasting course](https://www.imo.universite-paris-saclay.fr/~yannig.goude/teaching.html).
The Python experiment includes the course's regression, regularization,
additive modelling, tree, forest, boosting, time-series and expert-aggregation
topics.

| Model | Specification |
|---|---|
| Persistence | Most recent observation available at the origin |
| Weekly naive | Sales on the same weekday seven days before the target |
| Trailing mean | Mean of the last seven observed days through the origin |
| OLS | Linear least-squares regression on the horizon-specific features |
| Ridge | Standardized linear regression with squared-coefficient penalty |
| GAM | Penalized cubic P-splines with six basis functions per selected smooth |
| Regression tree | Development-selected depth and minimum leaf size |
| Random forest | 160 trees with development-selected minimum leaf size |
| Gradient boosting | Learning rate 0.04, shallow trees, development-selected iteration count |
| ARIMA | Fixed order (1,1,0) |
| SARIMA | Fixed order (1,0,0)(1,0,0,7) with a constant |
| Equal-weight ensemble | Mean forecast of six predefined experts |
| Delayed EWA | Exponential weights updated from targets observed by the current origin |

OLS, Ridge and GAM fit their imputation and scaling only on each fitting window.
Tree methods use training-only median imputation. Regression forecasts are
direct for each horizon. ARIMA/SARIMA forecast h steps and update their states
as new observations arrive.

The GAM smooths previous-week sales, the trailing sales mean, promotion coverage
and origin temperature when those columns are present. Remaining terms are
linear. Each smooth has the form:

$$
f_j(x)=\sum_{k=1}^{6}\theta_{jk}B_{jk}(x).
$$

The smoothing penalty is selected from 1, 10 and 100 on development dates.
[export_gam_equation.py](export_gam_equation.py) prints the fitted coefficients
in original input units and plots each smooth contribution.

EWA combines weekly naive, SARIMA, Ridge, GAM, random forest and boosting.
Its learning rate is fixed at 0.25, and squared losses are scaled using the
initial training standard deviation. At h=7, a forecast loss becomes available
seven days after its origin. [Recorded weights](results/ewa_weights.csv)

## Main holdout results

These are the development-selected model–feature combinations on 28 holdout
targets per horizon. MAE and RMSE use the released sales scale. WAPE is total
absolute error divided by total actual absolute sales.

| horizon | model | feature_group | mae | rmse | wape_pct | baseline_mae | mae_gain_pct |
|---|---|---|---|---|---|---|---|
| 1 | GAM | plus_weather | 22.801 | 28.101 | 6.271 | 23.484 | 2.911 |
| 7 | Ridge | plus_weather | 35.362 | 42.379 | 9.726 | 23.484 | -50.575 |

The one-day GAM lowers MAE by approximately 2.91%. Its weekly-block interval
includes zero. The seven-day Ridge has approximately 50.58% higher MAE than
weekly naive and underpredicts by 31.47 units on average. Weekly naive is the
stronger seven-day forecast in this experiment.

Other configurations can have lower holdout errors than the development-selected
combination. Their results are retained for diagnosis. Selecting a replacement
after inspecting these dates would require another untouched evaluation period.

![Holdout forecasts](figures/holdout_predictions.png)

### All methods on baseline features

| horizon | model | mae | rmse | wape_pct |
|---|---|---|---|---|
| 1 | Equal-weight ensemble | 22.326 | 28.173 | 6.141 |
| 1 | Delayed EWA | 23.056 | 30.458 | 6.342 |
| 1 | GAM | 23.310 | 30.653 | 6.411 |
| 1 | Weekly naive | 23.484 | 29.104 | 6.459 |
| 1 | Ridge | 23.779 | 31.169 | 6.541 |
| 1 | OLS | 23.781 | 31.181 | 6.541 |
| 1 | Random forest | 24.470 | 30.637 | 6.731 |
| 1 | Gradient boosting | 24.580 | 30.744 | 6.761 |
| 1 | SARIMA | 24.859 | 34.973 | 6.838 |
| 1 | Regression tree | 29.790 | 37.334 | 8.194 |
| 1 | Trailing 7-day mean | 52.989 | 60.945 | 14.575 |
| 1 | ARIMA | 57.062 | 71.526 | 15.695 |
| 1 | Persistence | 59.737 | 71.854 | 16.431 |
| 7 | Persistence | 23.484 | 29.104 | 6.459 |
| 7 | Weekly naive | 23.484 | 29.104 | 6.459 |
| 7 | ARIMA | 25.018 | 29.548 | 6.881 |
| 7 | Equal-weight ensemble | 30.368 | 39.212 | 8.353 |
| 7 | SARIMA | 32.693 | 42.967 | 8.992 |
| 7 | GAM | 33.674 | 41.702 | 9.262 |
| 7 | Delayed EWA | 35.398 | 44.090 | 9.736 |
| 7 | Ridge | 36.408 | 44.769 | 10.014 |
| 7 | OLS | 36.409 | 44.445 | 10.014 |
| 7 | Random forest | 36.453 | 44.716 | 10.026 |
| 7 | Gradient boosting | 43.265 | 56.463 | 11.900 |
| 7 | Regression tree | 47.419 | 60.876 | 13.043 |
| 7 | Trailing 7-day mean | 50.562 | 57.785 | 13.907 |

![Holdout MAE across models and feature groups](figures/model_feature_comparison.png)

## Incremental value of additional factors

Promotion gain equals baseline MAE minus promotion MAE. Weather-only and
stockout-only gains each compare against the promotion feature set.
Combined gain compares baseline features with the full feature set.
Positive values indicate an MAE reduction. The separate gains are not additive.

| horizon | model | promotion_mae_gain | weather_only_mae_gain | stockout_only_mae_gain | combined_mae_gain |
|---|---|---|---|---|---|
| 1 | GAM | 0.347 | 0.162 | 0.506 | 1.288 |
| 1 | Gradient boosting | -3.012 | -1.025 | -1.527 | -4.616 |
| 1 | OLS | 0.244 | 0.037 | 0.598 | 1.335 |
| 1 | Random forest | -0.605 | -0.249 | 1.387 | -0.163 |
| 1 | Regression tree | -2.940 | -0.000 | 0.000 | -2.940 |
| 1 | Ridge | 0.357 | -0.026 | 0.504 | 1.245 |
| 7 | GAM | -2.294 | 3.789 | 1.933 | 2.358 |
| 7 | Gradient boosting | -0.790 | 0.071 | 0.000 | -0.718 |
| 7 | OLS | 9.286 | -1.403 | 0.010 | 7.825 |
| 7 | Random forest | -2.634 | -0.166 | 0.137 | -3.572 |
| 7 | Regression tree | -2.118 | 0.000 | 0.000 | -2.118 |
| 7 | Ridge | -1.110 | 2.156 | 2.348 | 3.127 |

These comparisons measure predictive associations under the stated availability
assumptions. They do not identify a causal response to discounts.

## Error strata

High/low thresholds are medians computed using dates through 9 June.
Target-day promotion and stockout records classify errors after prediction.
Realized target-day stockouts are used only for this retrospective scoring.

| horizon | field | group | threshold | mae | rmse | wape_pct | bias | n_targets |
|---|---|---|---|---|---|---|---|---|
| 1 | promotion_share | lower | 0.450 | 16.116 | 19.535 | 4.868 | -3.972 | 9 |
| 1 | promotion_share | higher | 0.450 | 25.967 | 31.352 | 6.852 | -3.586 | 19 |
| 1 | mean_stockout_hours | lower | 2.562 | 22.704 | 26.862 | 6.146 | -11.197 | 11 |
| 1 | mean_stockout_hours | higher | 2.562 | 22.864 | 28.874 | 6.355 | 1.135 | 17 |
| 7 | promotion_share | lower | 0.450 | 32.315 | 35.873 | 9.761 | -32.315 | 9 |
| 7 | promotion_share | higher | 0.450 | 36.805 | 45.134 | 9.712 | -31.077 | 19 |
| 7 | mean_stockout_hours | lower | 2.562 | 35.956 | 42.677 | 9.733 | -35.876 | 11 |
| 7 | mean_stockout_hours | higher | 2.562 | 34.977 | 42.184 | 9.722 | -28.627 | 17 |

## Paired uncertainty and residual structure

For each date, compute the weekly-naive absolute error minus the selected
model's absolute error. Resample four consecutive seven-day blocks with
replacement, 3,000 times, and report the 2.5th and 97.5th percentiles.

| horizon | mae_gain | block_bootstrap_low | block_bootstrap_high | n_week_blocks |
|---|---|---|---|---|
| 1 | 0.684 | -3.251 | 3.450 | 4 |
| 7 | -11.877 | -19.699 | -3.814 | 4 |

Only four weekly blocks are available. This is a sensitivity check for this
holdout period, with limited information about longer-run or cross-season
uncertainty.

![Residual autocorrelation](figures/residual_acf.png)

Lag-1 and lag-7 residual correlations and a lag-7 Ljung–Box p-value are reported
below. They are descriptive with 28 residuals, changing fit windows and no
model-degree correction.

| horizon | residual_acf_1 | residual_acf_7 | ljung_box_7_pvalue | n_targets |
|---|---|---|---|---|
| 1 | 0.151 | 0.283 | 0.320 | 28 |
| 7 | 0.257 | 0.147 | 0.375 | 28 |

## Official fixed-origin endpoints

Both predictions are issued at the end of 13 July. The one-day endpoint is
14 July and the seven-day endpoint is 20 July. Each supplies one aggregate
outcome. Interpreting them alongside the 28-day rolling test avoids treating
a single date as a stable ranking.

| horizon | model | target_date | actual | prediction |
|---|---|---|---|---|
| 1 | GAM | 2025-07-14 00:00:00 | 334.840 | 335.442 |
| 7 | Ridge | 2025-07-20 00:00:00 | 414.902 | 447.334 |

## Reproduction and output files

The prepared [daily table](data/daily_total.csv) and [fixed basket](data/basket.csv)
are included. From the repository directory, after installing the dependencies:

```python
from pathlib import Path
from forecast_models import run
from build_results import build

root = Path.cwd()
run(root / "data/daily_total.csv", root / "results")
build(root)
```

The [executed notebook](forecasting.ipynb) presents the pipeline, tables,
availability checks, plots and an actual GAM equation. The README contains
environment setup and optional raw-data rebuilding instructions.

- [Predictions](results/predictions.csv) record target date, origin, fitting cutoff, horizon, feature group, model, observed value and forecast.
- [Tuning](results/tuning.csv) records the development MAE of every candidate configuration.
- [Windows](results/windows.csv) records the per-horizon fitting and evaluation schedule.
- [Feature comparison](results/feature_comparison.csv) records paired MAE changes.
- [Window metrics](results/window_metrics.csv) retains scores for each rolling window.
- [Data licensing and provenance](DATA_LICENSE.md) identifies source version, attribution and changes.

The same baseline appears in several feature groups for aligned comparisons.
Those repeated rows represent the same forecasts and are not extra independent
observations.

