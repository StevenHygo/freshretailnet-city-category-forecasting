# Fresh Retail Sales Forecasting

A reproducible comparison of **one-day and seven-day sales forecasts** for a fixed city–category basket in FreshRetailNet-LT.

The study covers **240 store–product pairs, 140 stores and 20 products** in anonymized city `0` and first-level category `15`. It evaluates 13 forecasting methods and five feature sets using chronological development and holdout windows.

[Read the executed notebook](forecasting.ipynb) · [Study report](REPORT.md) · [Results](results/locked_holdout_comparison.csv) · [Data provenance](DATA_LICENSE.md)

## Main results

Models and feature sets are selected on development MAE through **9 June 2025**. The holdout covers **16 June–13 July 2025**, giving 28 daily targets per horizon.

| Horizon | Development-selected model | Holdout MAE | Weekly-naive MAE | MAE reduction | Holdout WAPE |
|---|---|---:|---:|---:|---:|
| 1 day | GAM with promotion and historical weather | 22.80 | 23.48 | 2.91% | 6.27% |
| 7 days | Ridge with promotion and historical weather | 35.36 | 23.48 | −50.58% | 9.73% |

The one-day improvement is small, and its paired weekly-block interval includes zero. At seven days, the weekly-naive forecast performs better than the development-selected Ridge. The report retains the complete comparison, including the weaker results and error diagnostics.

![Observed sales and development-selected forecasts on the holdout](figures/holdout_predictions.png)

## Research question

How much predictive value do promotion plans, historical weather and stockout information add to calendar variables and past sales?

The target is the **sum of observed daily sales across the fixed basket**. Sales retain the publisher's normalized scale. The included daily table has 463 consecutive dates from 14 April 2024 to 20 July 2025.

## Methods and evaluation

The models cover persistence, weekly naive, trailing mean, ARIMA, weekly SARIMA, OLS, Ridge, penalized-spline GAM, regression tree, random forest, gradient boosting, equal-weight experts and delayed exponentially weighted aggregation.

The feature sets are cumulative from a common baseline.

| Feature set | Available information |
|---|---|
| `sales_calendar` | Historical sales lags and means, weekdays, calendar flags, trend and annual Fourier terms |
| `plus_promotion` | Baseline plus target-day promotion coverage, discount depth and activity |
| `plus_weather` | Promotion features plus weather observed by the forecast origin |
| `plus_stockout` | Promotion features plus stockout information observed by the origin |
| `plus_weather_stockout` | Promotion features plus both historical driver groups |

For target date `t` and horizon `h`, actual sales, weather and stockouts stop at `t-h`. Development targets end on 9 June, which is also the first seven-day holdout origin. The model refits at the beginning of each 14-day holdout window, while historical features update daily. EWA updates only from outcomes observed by the current origin.

Target-day promotion fields stand in for plans assumed known at the origin. FreshRetailNet-LT supplies realized fields without historical plan-release timestamps, so the promotion comparison is conditional on that assumption.

## Reproduce the results

Tested with **Python 3.13**. The prepared daily data, fixed roster and recorded results are included.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python forecast_models.py
python build_results.py
python export_gam_equation.py --feature-group plus_weather
```

On Windows, activate the environment with `.venv\Scripts\activate`.

To open and execute the notebook in JupyterLab, install the notebook dependencies.

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab forecasting.ipynb
```

The notebook's `REBUILD_MODELS = True` setting reruns the comparison. Set it to `False` to browse the recorded outputs. CPU execution uses one thread for the fitted models.

### Rebuild the daily data from the source

Download `data/train.parquet` and `data/eval.parquet` from the [pinned source revision](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT/tree/dcf724623c45d4b0029521297618eff1a95668ec/data) into `raw/train.parquet` and `raw/eval.parquet`, then run:

```bash
python prepare_daily.py --raw-dir raw
```

The script verifies the two source hashes before applying `data/basket.csv` and aggregating. The prepared data support all model experiments without this download.

## Repository map

| Path | Contents |
|---|---|
| [`forecasting.ipynb`](forecasting.ipynb) | Executed, illustrated analysis |
| [`REPORT.md`](REPORT.md) | Detailed study design, equations, tables and interpretation |
| [`forecast_models.py`](forecast_models.py) | Features, tuning, rolling predictions, expert aggregation and metrics |
| [`prepare_daily.py`](prepare_daily.py) | Raw-file verification and daily aggregation |
| [`build_results.py`](build_results.py) | Paired comparisons, diagnostics, plots and report rendering |
| [`export_gam_equation.py`](export_gam_equation.py) | Print fitted GAM equations in original units and plot the terms |
| [`data/`](data/) | Fixed roster, prepared daily observations and provenance |
| [`results/`](results/) | Predictions, tuning scores, feature ablations and diagnostics |
| [`figures/`](figures/) | Standalone plots embedded in the notebook and report |

## Interpretation and limitations

- The basket contains stable series selected using pre-validation history and the official evaluation identity roster. Results describe this surviving cohort.
- The holdout contains four weeks. Weekly-block resampling provides a limited sensitivity check for this period.
- Annual Fourier terms have approximately one cycle of training support.
- The two official fixed-origin endpoints provide one aggregate outcome per horizon.
- Predictive gains are associations under the stated availability assumptions. They do not identify a causal effect of discounts or recover lost demand during stockouts.

## Sources and attribution

Data are derived from **Dingdong-Inc/FreshRetailNet-LT**, released under **CC BY 4.0**. Derived files and transformations are documented in [DATA_LICENSE.md](DATA_LICENSE.md).

The model families follow the [Machine Learning & Forecasting course](https://www.imo.universite-paris-saclay.fr/~yannig.goude/teaching.html) by Yannig Goude, including its [GAM material](https://www.math.u-psud.fr/~goude/Materials/ProjetMLF/GAM.pdf). The implementations use Python libraries and the experiment's own chronological validation design.
