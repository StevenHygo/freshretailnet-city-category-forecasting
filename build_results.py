"""Create detailed result tables, scientific plots, and the study report."""
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from forecast_models import ROOT, GROUPS, TARGET, read_daily, score


def md_table(frame):
    headers = list(frame.columns)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{value:.3f}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def save_fig(fig, path):
    FigureCanvasAgg(fig)
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=155, facecolor="white")


def build(root=ROOT):
    daily = read_daily(root / "data/daily_total.csv")
    results, figures = root / "results", root / "figures"
    predictions = pd.read_csv(results / "predictions.csv", parse_dates=["target_date", "origin"])
    metrics = pd.read_csv(results / "metrics.csv")
    selected = pd.read_csv(results / "selected_on_development.csv")
    locked = selected.loc[selected.phase.eq("rolling_holdout")].copy()
    baseline = metrics.loc[metrics.phase.eq("rolling_holdout") & metrics.model.eq("Weekly naive")
                           & metrics.feature_group.eq(GROUPS[0]), ["horizon", "mae"]]
    locked = locked.merge(baseline.rename(columns={"mae": "baseline_mae"}), on="horizon")
    locked["mae_gain_pct"] = 100 * (1 - locked.mae / locked.baseline_mae)
    locked.to_csv(results / "locked_holdout_comparison.csv", index=False)
    held = predictions.loc[predictions.phase.eq("rolling_holdout")]
    history = daily.loc[:"2025-06-09"]
    thresholds = history[["promotion_share", "mean_stockout_hours"]].median()
    strata, uncertainty, diagnostics = [], [], []
    rng = np.random.default_rng(20261204)
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for ax, chosen in zip(axes, locked.sort_values("horizon").itertuples(), strict=True):
        forecast = held.loc[held.horizon.eq(chosen.horizon) & held.model.eq(chosen.model)
                            & held.feature_group.eq(chosen.feature_group)].sort_values("target_date")
        base = held.loc[held.horizon.eq(chosen.horizon) & held.model.eq("Weekly naive")
                       & held.feature_group.eq(GROUPS[0])].sort_values("target_date")
        error = forecast.prediction.to_numpy() - forecast.actual.to_numpy()
        paired_gains = np.abs(base.prediction.to_numpy() - base.actual.to_numpy()) - np.abs(error)
        blocks = paired_gains.reshape(4, 7)
        sampled = blocks[rng.integers(0, 4, size=(3000, 4))].mean(axis=(1, 2))
        lo, hi = np.quantile(sampled, [.025, .975])
        uncertainty.append(dict(horizon=chosen.horizon, mae_gain=paired_gains.mean(),
                                block_bootstrap_low=lo, block_bootstrap_high=hi, n_week_blocks=4))
        contexts = daily.loc[forecast.target_date]
        for field in thresholds.index:
            mask = contexts[field].to_numpy() >= thresholds[field]
            for label, keep in [("lower", ~mask), ("higher", mask)]:
                if keep.any():
                    strata.append(dict(horizon=chosen.horizon, field=field, group=label,
                                       threshold=thresholds[field], **score(forecast.actual.to_numpy()[keep],
                                                                           forecast.prediction.to_numpy()[keep])))
        pvalue = acorr_ljungbox(error, lags=[7], return_df=True).lb_pvalue.iloc[0]
        diagnostics.append(dict(horizon=chosen.horizon, residual_acf_1=acf(error, nlags=7, fft=False)[1],
                                residual_acf_7=acf(error, nlags=7, fft=False)[7],
                                ljung_box_7_pvalue=pvalue, n_targets=len(error)))
        ax.plot(forecast.target_date, forecast.actual, color="#26344a", linewidth=2, label="Observed")
        ax.plot(forecast.target_date, forecast.prediction, color="#087e8b", linewidth=1.8, label=chosen.model)
        ax.plot(base.target_date, base.prediction, color="#b76d23", linestyle="--", label="Weekly naive")
        ax.axvline(pd.Timestamp("2025-06-30"), color="#aaa", linestyle=":")
        ax.set(title=f"{chosen.horizon}-day horizon | Development-selected {chosen.model} | MAE {chosen.mae:.2f}",
               ylabel="Normalized daily sales")
        ax.legend(ncols=3, frameon=False, loc="upper left")
        ax.margins(y=.18)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.suptitle("City 0 / category 15 | Fixed basket of 240 pairs", fontsize=16)
    save_fig(fig, figures / "holdout_predictions.png")
    pd.DataFrame(strata).to_csv(results / "stratified_errors.csv", index=False)
    pd.DataFrame(uncertainty).to_csv(results / "paired_uncertainty.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(results / "residual_diagnostics.csv", index=False)

    fig = Figure(figsize=(12, 7), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    observed = daily.loc[:"2025-07-13"]
    for ax, field, label in zip(axes, [TARGET, "promotion_share", "mean_stockout_hours"],
                               ["Normalized sales", "Promotion coverage", "Mean stockout hours"], strict=True):
        ax.plot(observed.index, observed[field], color="#235789", linewidth=1.1)
        ax.axvspan(pd.Timestamp("2025-06-10"), pd.Timestamp("2025-06-15"), color="#f0c767", alpha=.35)
        ax.axvline(pd.Timestamp("2025-06-16"), color="#b45c28", linestyle="--")
        ax.set_ylabel(label)
    fig.suptitle("Historical sales, promotion plans and observed stockouts", fontsize=15)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    save_fig(fig, figures / "data_overview.png")

    fig = Figure(figsize=(13, 6), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, h in zip(axes, [1, 7], strict=True):
        table = metrics.loc[metrics.phase.eq("rolling_holdout") & metrics.horizon.eq(h)].pivot(
            index="model", columns="feature_group", values="mae").reindex(columns=GROUPS)
        image = ax.imshow(table.to_numpy(), aspect="auto", cmap="YlGnBu")
        ax.set_yticks(range(len(table)), table.index, fontsize=8)
        ax.set_xticks(range(len(GROUPS)), ["Base", "+Promotion", "+Weather", "+Stockout", "+Both"],
                      rotation=45, ha="right", fontsize=9)
        for row in range(len(table)):
            for col in range(len(GROUPS)):
                ax.text(col, row, f"{table.iloc[row,col]:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if table.iloc[row,col] > table.to_numpy().mean() else "#222")
        ax.set_title(f"{h}-day horizon")
    fig.suptitle("Holdout MAE | Lower is better | Same dates within each horizon", fontsize=14)
    save_fig(fig, figures / "model_feature_comparison.png")

    fig = Figure(figsize=(12, 4.5), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, chosen in zip(axes, locked.sort_values("horizon").itertuples(), strict=True):
        frame = held.loc[held.horizon.eq(chosen.horizon) & held.model.eq(chosen.model)
                         & held.feature_group.eq(chosen.feature_group)].sort_values("target_date")
        residual = frame.actual.to_numpy() - frame.prediction.to_numpy()
        ax.bar(np.arange(1, 8), acf(residual, nlags=7, fft=False)[1:], color="#327a93")
        ax.axhline(0, color="#777")
        ax.set(title=f"{chosen.horizon}-day prediction residuals", xlabel="Lag in days", ylabel="Autocorrelation")
    save_fig(fig, figures / "residual_acf.png")
    report = (root / "report_template.md").read_text()
    table = locked[["horizon", "model", "feature_group", "mae", "rmse", "wape_pct", "baseline_mae", "mae_gain_pct"]]
    all_models = metrics.loc[metrics.phase.eq("rolling_holdout") & metrics.feature_group.eq(GROUPS[0]),
                             ["horizon", "model", "mae", "rmse", "wape_pct"]]
    gains = pd.read_csv(results / "feature_comparison.csv").query('phase == "rolling_holdout"')
    official = predictions.query('phase == "official"').merge(locked[["horizon", "model", "feature_group"]],
                                                             on=["horizon", "model", "feature_group"])
    for key, value in {
        "LOCKED": md_table(table), "ALL_MODELS": md_table(all_models),
        "ABLATION": md_table(gains[["horizon", "model", "promotion_mae_gain", "weather_only_mae_gain",
                                    "stockout_only_mae_gain", "combined_mae_gain"]]),
        "OFFICIAL": md_table(official[["horizon", "model", "target_date", "actual", "prediction"]]),
        "STRATA": md_table(pd.DataFrame(strata)), "UNCERTAINTY": md_table(pd.DataFrame(uncertainty)),
        "DIAGNOSTICS": md_table(pd.DataFrame(diagnostics)),
    }.items():
        report = report.replace("{{" + key + "}}", value)
    (root / "REPORT.md").write_text(report)
    print(table.to_string(index=False))
    return locked


if __name__ == "__main__":
    build()
