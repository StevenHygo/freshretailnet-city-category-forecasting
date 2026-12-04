"""Run a chronological comparison of daily total-sales forecasts at h=1 and h=7."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from pygam import LinearGAM, l, s
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
TARGET = "total_sales"
HORIZONS = (1, 7)
SEED = 20261127
PROMOTION = ["promotion_share", "mean_discount_depth", "activity_share"]
HISTORICAL_DRIVERS = ["mean_stockout_hours", "avg_temperature", "precpt",
                      "avg_humidity", "avg_wind_level"]
GROUPS = ("sales_calendar", "plus_promotion", "plus_weather", "plus_stockout", "plus_weather_stockout")
GRID = {
    "OLS": [{}],
    "Ridge": [{"alpha": a} for a in (1, 10, 100)],
    "GAM": [{"lam": a} for a in (1, 10, 100)],
    "Regression tree": [{"max_depth": d, "min_samples_leaf": n}
                        for d, n in ((2, 10), (3, 10), (5, 15))],
    "Random forest": [{"min_samples_leaf": n} for n in (4, 12)],
    "Gradient boosting": [{"n_estimators": n} for n in (50, 125, 250)],
}
BASELINES = ("Persistence", "Weekly naive", "Trailing 7-day mean", "ARIMA", "SARIMA")
ENSEMBLE_EXPERTS = ("Weekly naive", "SARIMA", "Ridge", "GAM", "Random forest", "Gradient boosting")
VALIDATION_START = pd.Timestamp("2025-04-21")
OFFICIAL_ORIGIN = pd.Timestamp("2025-07-13")
ALL_MODELS = (*BASELINES, *GRID, "Equal-weight ensemble", "Delayed EWA")


@dataclass(frozen=True)
class Window:
    label: str
    phase: str
    dates: pd.DatetimeIndex


def make_windows(horizon):
    windows = []
    for number in range(6):
        start = VALIDATION_START + pd.Timedelta(days=number * 14)
        phase = "development" if number < 4 else "rolling_holdout"
        windows.append(Window(f"window_{number + 1:02d}", phase, pd.date_range(start, periods=8 if number == 3 else 14)))
    endpoint = OFFICIAL_ORIGIN + pd.Timedelta(days=horizon)
    windows.append(Window("official_fixed_origin", "official", pd.date_range(endpoint, periods=1)))
    return windows


def read_daily(path):
    daily = pd.read_csv(path, parse_dates=["dt"], index_col="dt").sort_index().asfreq("D")
    if not daily.observed_pairs.eq(240).all() or not np.isfinite(daily[TARGET]).all():
        raise ValueError("Expected a complete fixed daily basket with finite sales.")
    if not daily.loc[:OFFICIAL_ORIGIN, "source_split"].eq("train").all():
        raise ValueError("Historical and official rows are not in chronological order.")
    return daily


def build_features(daily, horizon):
    """Features are indexed by target date with observed inputs ending at t - h."""
    features = pd.DataFrame(index=daily.index)
    lag_days = sorted({horizon, horizon + 1, 7, 14, 28})
    for lag in lag_days:
        features[f"sales_lag_{lag}"] = daily[TARGET].shift(lag)
    sales_at_origin = daily[TARGET].shift(horizon)
    features["sales_mean_7"] = sales_at_origin.rolling(7).mean()
    features["sales_mean_28"] = sales_at_origin.rolling(28).mean()
    for day in range(1, 7):
        features[f"weekday_{day}"] = (daily.index.day_of_week == day).astype(float)
    features["holiday_flag"] = daily.holiday_flag
    features["trend_years"] = (daily.index - daily.index.min()).days / 365.2425
    phase = (daily.index.day_of_year - 1) / 365.2425
    for harmonic in (1, 2):
        features[f"annual_sin_{harmonic}"] = np.sin(2 * np.pi * harmonic * phase)
        features[f"annual_cos_{harmonic}"] = np.cos(2 * np.pi * harmonic * phase)
    sales_columns = list(features)
    features[PROMOTION] = daily[PROMOTION]
    driver_columns = []
    for column in HISTORICAL_DRIVERS:
        name = f"{column}_at_origin"
        features[name] = daily[column].shift(horizon)
        driver_columns.append(name)
    features["mean_stockout_hours_trailing_7"] = daily.mean_stockout_hours.shift(horizon).rolling(7).mean()
    driver_columns.append("mean_stockout_hours_trailing_7")
    columns = {
        GROUPS[0]: sales_columns,
        GROUPS[1]: sales_columns + PROMOTION,
        GROUPS[2]: sales_columns + PROMOTION + [name for name in driver_columns if "stockout" not in name],
        GROUPS[3]: sales_columns + PROMOTION + [name for name in driver_columns if "stockout" in name],
        GROUPS[4]: sales_columns + PROMOTION + driver_columns,
    }
    return features, columns


def fit_gam(x_fit, y_fit, lam):
    """Fit the GAM and preprocessing shared by forecasting and equation export."""
    transformer = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    smooth_columns = {"sales_lag_7", "sales_mean_7", "promotion_share", "avg_temperature_at_origin"}
    terms = None
    for position, column in enumerate(x_fit.columns):
        term = s(position, n_splines=6) if column in smooth_columns else l(position)
        terms = term if terms is None else terms + term
    model = LinearGAM(terms, lam=lam, max_iter=150)
    model.fit(transformer.fit_transform(x_fit), y_fit.to_numpy())
    if len(model.logs_["diffs"]) >= model.max_iter and model.logs_["diffs"][-1] >= model.tol:
        raise RuntimeError("GAM did not converge.")
    return model, transformer


def forecast_regressor(name, parameters, x_fit, y_fit, x_predict):
    if name == "GAM":
        model, transformer = fit_gam(x_fit, y_fit, parameters["lam"])
        return np.maximum(0, model.predict(transformer.transform(x_predict)))

    imputer = SimpleImputer(strategy="median")
    if name in ("OLS", "Ridge"):
        estimator = LinearRegression() if name == "OLS" else Ridge(**parameters)
        model = make_pipeline(imputer, StandardScaler(), estimator)
    elif name == "Regression tree":
        model = make_pipeline(imputer, DecisionTreeRegressor(**parameters, random_state=SEED))
    elif name == "Random forest":
        model = make_pipeline(imputer, RandomForestRegressor(
            n_estimators=160, max_features=0.8, n_jobs=1, random_state=SEED, **parameters))
    elif name == "Gradient boosting":
        model = make_pipeline(imputer, GradientBoostingRegressor(
            learning_rate=0.04, max_depth=2, min_samples_leaf=12, random_state=SEED, **parameters))
    else:
        raise ValueError(f"Unknown regressor: {name}")
    model.fit(x_fit, y_fit)
    return np.maximum(0, model.predict(x_predict))


def training_dates(features, target, dates, origin):
    first_valid = features["sales_mean_28"].first_valid_index()
    fit_dates = features.loc[first_valid:origin].index
    if fit_dates.empty or fit_dates.max() >= dates.min() or not target.loc[fit_dates].notna().all():
        raise ValueError("Invalid chronological training sample.")
    return fit_dates


def univariate_forecast(name, target, dates, horizon):
    origins = dates - pd.Timedelta(days=horizon)
    first_origin = origins[0]
    initial = target.loc[:first_origin]
    center, scale = float(initial.mean()), float(initial.std())
    normalized = (target - center) / scale
    settings = ({"order": (1, 1, 0)} if name == "ARIMA" else
                {"order": (1, 0, 0), "seasonal_order": (1, 0, 0, 7), "trend": "c"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        state = SARIMAX(normalized.loc[:first_origin], **settings).fit(disp=False, maxiter=250)
    converged = bool(state.mle_retvals["converged"])
    if not converged:
        raise RuntimeError(f"{name} failed to converge at {first_origin.date()}.")
    values = []
    last_origin = first_origin
    for origin in origins:
        if origin > last_origin:
            received = normalized.loc[last_origin + pd.Timedelta(days=1):origin]
            state = state.extend(received)
        values.append(float(state.forecast(horizon).iloc[-1]) * scale + center)
        last_origin = origin
    return np.maximum(0, values)


def score(actual, predicted):
    actual = np.asarray(actual)
    residual = np.asarray(predicted) - actual
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "wape_pct": float(100 * np.sum(np.abs(residual)) / np.sum(np.abs(actual))),
        "bias": float(np.mean(residual)),
        "n_targets": int(len(actual)),
    }


def tune(features, target, base_columns, windows, horizon):
    rows, winners = [], {}
    for name, candidates in GRID.items():
        for params in candidates:
            actual, predicted = [], []
            for window in windows:
                origin = window.dates[0] - pd.Timedelta(days=horizon)
                fit_dates = training_dates(features, target, window.dates, origin)
                values = forecast_regressor(
                    name, params, features.loc[fit_dates, base_columns], target.loc[fit_dates],
                    features.loc[window.dates, base_columns])
                actual.extend(target.loc[window.dates])
                predicted.extend(values)
            rows.append({"horizon": horizon, "model": name, "parameters": json.dumps(params, sort_keys=True),
                         **score(actual, predicted)})
        winner = min((row for row in rows if row["model"] == name), key=lambda row: row["mae"])
        winner["selected"] = True
        winners[name] = json.loads(winner["parameters"])
    for row in rows:
        row.setdefault("selected", False)
    return winners, rows


def fixed_window_predictions(features, columns, target, window, horizon, parameters):
    dates = window.dates
    origin = dates[0] - pd.Timedelta(days=horizon)
    fit_dates = training_dates(features, target, dates, origin)
    univariate = {
        "Persistence": features.loc[dates, f"sales_lag_{horizon}"].to_numpy(),
        "Weekly naive": features.loc[dates, "sales_lag_7"].to_numpy(),
        "Trailing 7-day mean": features.loc[dates, "sales_mean_7"].to_numpy(),
        **{name: univariate_forecast(name, target, dates, horizon) for name in ("ARIMA", "SARIMA")},
    }
    rows = []
    for group, model_columns in columns.items():
        prediction_map = {
            **univariate,
            **{name: forecast_regressor(
                name, params, features.loc[fit_dates, model_columns], target.loc[fit_dates],
                features.loc[dates, model_columns]) for name, params in parameters.items()},
        }
        for name, predictions in prediction_map.items():
            for day, prediction in zip(dates, predictions, strict=True):
                rows.append({
                    "target_date": day, "origin": day - pd.Timedelta(days=horizon),
                    "model_fit_end": origin, "window": window.label, "phase": window.phase,
                    "horizon": horizon, "feature_group": group, "model": name,
                    "actual": target.at[day], "prediction": prediction,
                })
    return rows


def aggregate_experts(predictions, scale, eta=0.25):
    """Update weights when an expert's target is observable at the current origin."""
    rows, trace = [], []
    experts = predictions.loc[predictions.model.isin(ENSEMBLE_EXPERTS)]
    for (horizon, group), records in experts.groupby(["horizon", "feature_group"]):
        by_day = records.pivot(index="target_date", columns="model", values="prediction")
        by_day = by_day.loc[:, list(ENSEMBLE_EXPERTS)].sort_index()
        contexts = records.drop_duplicates("target_date").set_index("target_date")
        accumulated = np.zeros(len(ENSEMBLE_EXPERTS))
        next_update = 0
        for day, vector in by_day.iterrows():
            context = contexts.loc[day]
            origin = context.origin
            while next_update < len(by_day) and by_day.index[next_update] <= origin:
                released = by_day.index[next_update]
                if released >= day:
                    raise ValueError("An expert target was used before its forecast.")
                error = (by_day.iloc[next_update].to_numpy() - contexts.at[released, "actual"]) / scale[horizon]
                accumulated += error**2
                next_update += 1
            weights = np.exp(-eta * (accumulated - accumulated.min()))
            weights /= weights.sum()
            for model, value in [("Equal-weight ensemble", vector.mean()), ("Delayed EWA", weights @ vector)]:
                rows.append({**context.to_dict(), "target_date": day, "model": model, "prediction": value})
            trace.extend({"target_date": day, "origin": origin, "horizon": horizon, "feature_group": group,
                          "expert": name, "weight": weight, "observed_expert_losses": next_update}
                         for name, weight in zip(ENSEMBLE_EXPERTS, weights, strict=True))
    return pd.DataFrame(rows), pd.DataFrame(trace)


def summarize(predictions, group_columns):
    rows = []
    for keys, frame in predictions.groupby(group_columns, sort=True):
        rows.append({**dict(zip(group_columns, keys, strict=True)), **score(frame.actual, frame.prediction)})
    return pd.DataFrame(rows)


def compare_features(metrics):
    regression_rows = metrics.loc[metrics.model.isin(GRID)]
    merged = regression_rows.pivot(index=["phase", "horizon", "model"], columns="feature_group",
                                   values="mae").reset_index()
    merged["promotion_mae_gain"] = merged[GROUPS[0]] - merged[GROUPS[1]]
    merged["weather_stockout_mae_gain"] = merged[GROUPS[1]] - merged[GROUPS[4]]
    merged["combined_mae_gain"] = merged[GROUPS[0]] - merged[GROUPS[4]]
    merged["weather_only_mae_gain"] = merged[GROUPS[1]] - merged[GROUPS[2]]
    merged["stockout_only_mae_gain"] = merged[GROUPS[1]] - merged[GROUPS[3]]
    return merged


def validate_information_boundary(daily, horizon):
    actual, columns = build_features(daily, horizon)
    target_day = OFFICIAL_ORIGIN + pd.Timedelta(days=horizon)
    changed = daily.copy()
    unavailable = changed.index > OFFICIAL_ORIGIN
    for col in [TARGET, *HISTORICAL_DRIVERS]:
        changed.loc[unavailable, col] += 1e6
    perturbed, _ = build_features(changed, horizon)
    pd.testing.assert_series_equal(actual.loc[target_day, columns[GROUPS[-1]]],
                                   perturbed.loc[target_day, columns[GROUPS[-1]]])
    changed.loc[target_day, PROMOTION] = [0.12345, 0.23456, 0.34567]
    changed_features, _ = build_features(changed, horizon)
    pd.testing.assert_series_equal(actual.loc[target_day, columns[GROUPS[0]]],
                                   changed_features.loc[target_day, columns[GROUPS[0]]])
    assert not actual.loc[target_day, PROMOTION].equals(changed_features.loc[target_day, PROMOTION])


@threadpool_limits.wrap(limits=1)
def run(daily_file, out):
    daily = read_daily(daily_file)
    target = daily[TARGET]
    out.mkdir(parents=True, exist_ok=True)
    records, tuning, window_records, scales = [], [], [], {}
    for horizon in HORIZONS:
        validate_information_boundary(daily, horizon)
        windows = make_windows(horizon)
        features, columns = build_features(daily, horizon)
        search_windows = [window for window in windows if window.phase == "development"]
        print(f"Tuning h={horizon} on the four development windows...", flush=True)
        parameters, search_scores = tune(features, target, columns[GROUPS[0]], search_windows, horizon)
        tuning.extend(search_scores)
        scales[horizon] = float(target.loc[:windows[0].dates[0] - pd.Timedelta(days=horizon)].std())
        for window in windows:
            first_origin = window.dates[0] - pd.Timedelta(days=horizon)
            window_records.append({
                "window": window.label, "phase": window.phase, "horizon": horizon,
                "first_target": window.dates[0], "last_target": window.dates[-1],
                "parameter_fit_end": first_origin,
                "last_origin": window.dates[-1] - pd.Timedelta(days=horizon),
                "n_targets": len(window.dates),
            })
            print(f"Forecasting h={horizon}, {window.label}...", flush=True)
            records.extend(fixed_window_predictions(features, columns, target, window, horizon, parameters))
    forecasts = pd.DataFrame(records)
    ensemble, weights = aggregate_experts(forecasts, scales)
    forecasts = pd.concat([forecasts, ensemble], ignore_index=True)
    key = ["target_date", "horizon", "feature_group", "model"]
    assert not forecasts.duplicated(key).any()
    assert np.isfinite(forecasts[["prediction", "actual"]].to_numpy()).all()
    assert forecasts.model_fit_end.le(forecasts.origin).all() and forecasts.origin.lt(forecasts.target_date).all()
    assert forecasts.loc[forecasts.phase.eq("official"), "origin"].eq(OFFICIAL_ORIGIN).all()
    assert weights.groupby(["horizon", "feature_group", "target_date"]).weight.sum().sub(1).abs().max() < 1e-10
    design = ["phase", "horizon", "feature_group", "model"]
    metrics = summarize(forecasts, design).sort_values(["phase", "horizon", "feature_group", "mae"])
    fold_metrics = summarize(forecasts, [*design, "window"])
    development = metrics.loc[metrics.phase.eq("development")]
    selection_end = forecasts.loc[forecasts.phase.eq("development"), "target_date"].max()
    first_test_origin = forecasts.loc[forecasts.phase.eq("rolling_holdout"), "origin"].min()
    assert selection_end <= first_test_origin, "Selection outcomes unavailable at first test origin"
    leaders = (development.sort_values(["mae", "feature_group", "model"]).groupby("horizon").head(1)
               [["horizon", "feature_group", "model", "mae"]].rename(columns={"mae": "development_mae"}))
    locked_results = leaders.merge(metrics.loc[~metrics.phase.eq("development")],
                                   on=["horizon", "feature_group", "model"], validate="one_to_many")
    sensitivity = compare_features(metrics)
    for name, table in [
        ("predictions", forecasts.sort_values(key)),
        ("metrics", metrics),
        ("window_metrics", fold_metrics),
        ("tuning", pd.DataFrame(tuning)),
        ("windows", pd.DataFrame(window_records)),
        ("feature_comparison", sensitivity),
        ("selected_on_development", locked_results),
        ("ewa_weights", weights),
    ]:
        table.to_csv(out / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    print(locked_results.to_string(index=False), flush=True)
    return metrics


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--daily", type=Path, default=ROOT / "data/daily_total.csv")
    cli.add_argument("--output", type=Path, default=ROOT / "results")
    options = cli.parse_args()
    run(options.daily, options.output)
