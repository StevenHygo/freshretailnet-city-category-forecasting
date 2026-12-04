"""Print a fitted forecast GAM equation and plot its terms in original units."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from pygam.terms import LinearTerm, SplineTerm
from pygam.utils import b_spline_basis
from threadpoolctl import threadpool_limits

from forecast_models import (
    GROUPS,
    HORIZONS,
    ROOT,
    TARGET,
    build_features,
    fit_gam,
    make_windows,
    read_daily,
    training_dates,
)

FEATURE_LABELS = {
    "sales_lag_7": "Sales on the same weekday one week earlier",
    "sales_mean_7": "Sales averaged over the 7 days through the origin",
    "promotion_share": "Target-day promotion coverage",
    "avg_temperature_at_origin": "Temperature at the forecast origin",
}


@dataclass(frozen=True)
class SmoothTerm:
    feature: str
    bounds: tuple[float, float]
    coefficients: np.ndarray
    degree: int

    def evaluate(self, values):
        basis = b_spline_basis(
            np.asarray(values, dtype=float), edge_knots=self.bounds,
            n_splines=len(self.coefficients), spline_order=self.degree,
            sparse=False, periodic=False,
        )
        return basis @ self.coefficients


@dataclass(frozen=True)
class GAMEquation:
    intercept: float
    linear: dict[str, float]
    smooth: tuple[SmoothTerm, ...]

    def predict(self, inputs):
        result = np.full(len(inputs), self.intercept)
        for name, coef in self.linear.items():
            result += coef * inputs[name].to_numpy()
        for term in self.smooth:
            result += term.evaluate(inputs[term.feature].to_numpy())
        return np.maximum(0, result)


def extract_raw_equation(model, transformer, features):
    """Undo input scaling for linear terms and spline domain endpoints."""
    scaler = transformer.named_steps["standardscaler"]
    intercept = 0.0
    linear, smooth = {}, []
    for index, term in enumerate(model.terms):
        coef = model.coef_[model.terms.get_coef_indices(index)]
        if term.isintercept:
            intercept += float(coef[0])
            continue
        position = term.feature
        name = features[position]
        center, scale = scaler.mean_[position], scaler.scale_[position]
        if isinstance(term, SplineTerm) and term.basis == "ps":
            bounds = tuple(float(value) for value in center + scale * term.edge_knots_)
            smooth.append(SmoothTerm(name, bounds, coef, term.spline_order))
        elif isinstance(term, LinearTerm):
            linear[name] = float(coef[0] / scale)
            intercept -= linear[name] * center
        else:
            raise ValueError(f"Unsupported GAM term for {name}: {term!r}")
    return GAMEquation(intercept, linear, tuple(smooth))


def format_equation(equation):
    lines = [f"prediction = max(0,  {equation.intercept:.12g}"]
    lines.extend(f"    {coef:+.12g} * {name}" for name, coef in equation.linear.items())
    lines.extend(f"    + f_{term.feature}({term.feature})" for term in equation.smooth)
    lines.extend([
        ")",
        "",
        "Each f(x) is the dot product of its coefficients and the non-periodic",
        "B-spline basis at x. Inputs and basis bounds are in original units.",
    ])
    for term in equation.smooth:
        weights = ", ".join(f"{coef:.12g}" for coef in term.coefficients)
        bounds = ", ".join(f"{value:.12g}" for value in term.bounds)
        lines.extend([
            "",
            f"f_{term.feature}(x) = [{weights}] @ B(x)",
            f"    B: {len(term.coefficients)} basis functions, degree {term.degree}, bounds [{bounds}]",
        ])
    return "\n".join(lines)


def plot_equation(equation, x_fit, reference, target_date, fit_end, horizon, feature_group, path):
    colors = {"curve": "#235789", "point": "#ba6026", "grid": "#e3e9ef"}
    term_rows = (len(equation.smooth) + 1) // 2
    fig = Figure(figsize=(12, 3.0 * term_rows + 3.3), layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(term_rows + 1, 2, height_ratios=[1] * term_rows + [1.15])
    clips = {}
    for index, term in enumerate(equation.smooth):
        observed = x_fit[term.feature]
        marker = float(reference[term.feature])
        x_values = np.linspace(min(observed.min(), marker), max(observed.max(), marker), 300)
        clips[term.feature] = x_values
        ax = fig.add_subplot(grid[index // 2, index % 2])
        ax.plot(x_values, term.evaluate(x_values), color=colors["curve"], linewidth=2.5)
        ax.scatter(marker, term.evaluate([marker])[0], color=colors["point"], zorder=4)
        ax.set(title=FEATURE_LABELS[term.feature], xlabel="Input value", ylabel="Additive term, f(x)")
        if term.feature == "promotion_share":
            ax.xaxis.set_major_formatter(PercentFormatter(1))

    # Display a slice of the full function with the other inputs held fixed.
    slice_feature = "sales_lag_7"
    x_values = clips[slice_feature]
    slice_inputs = pd.DataFrame({name: np.full(len(x_values), value) for name, value in reference.items()})
    slice_inputs[slice_feature] = x_values
    total = fig.add_subplot(grid[-1, :])
    total.plot(x_values, equation.predict(slice_inputs), color=colors["curve"], linewidth=2.6)
    marker = float(reference[slice_feature])
    forecast = float(equation.predict(reference.to_frame().T)[0])
    total.scatter(marker, forecast, color=colors["point"], zorder=4)
    total.set(
        title=f"Full prediction across lagged sales, holding other inputs at {target_date.date()} values",
        xlabel=FEATURE_LABELS[slice_feature], ylabel="Predicted total sales",
    )
    total.axhline(forecast, color=colors["point"], linewidth=1, linestyle=":", alpha=0.6)
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=colors["grid"])
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"GAM equation | {horizon}-day horizon | Fit through {fit_end.date()}",
        fontsize=16, fontweight="bold",
    )
    fig.supxlabel(
        f"Feature set: {feature_group}   |   Orange dots: inputs for {target_date.date()}",
        fontsize=9, color="#47586b",
    )
    fig.savefig(path, dpi=160, facecolor="white")


@threadpool_limits.wrap(limits=1)
def export_gam_equation(
    *,
    horizon=1,
    window_label="window_06",
    feature_group=GROUPS[-1],
    target_date=None,
    daily_path=ROOT / "data/daily_total.csv",
    tuning_path=ROOT / "results/tuning.csv",
    output_root=ROOT,
):
    """Reproduce one backtest fit, print its formula, and save text and PNG."""
    windows = {window.label: window for window in make_windows(horizon)}
    if horizon not in HORIZONS or window_label not in windows or feature_group not in GROUPS:
        raise ValueError("Choose a supported horizon, window, and feature group.")
    window = windows[window_label]
    target_date = pd.Timestamp(target_date) if target_date is not None else window.dates[0]
    if target_date not in window.dates:
        raise ValueError(f"Target date must fall inside {window_label}.")

    daily = read_daily(daily_path)
    features, groups = build_features(daily, horizon)
    columns = groups[feature_group]
    fit_end = window.dates[0] - pd.Timedelta(days=horizon)
    fit_dates = training_dates(features, daily[TARGET], window.dates, fit_end)
    tuning = pd.read_csv(tuning_path)
    selected = tuning.loc[tuning.horizon.eq(horizon) & tuning.model.eq("GAM") & tuning.selected.eq(True)]
    lam = json.loads(selected.parameters.item())["lam"]
    x_fit = features.loc[fit_dates, columns]
    model, transformer = fit_gam(x_fit, daily.loc[fit_dates, TARGET], lam)
    equation = extract_raw_equation(model, transformer, columns)

    window_inputs = features.loc[window.dates, columns]
    imputer = transformer.named_steps["simpleimputer"]
    imputed = pd.DataFrame(imputer.transform(window_inputs), index=window.dates, columns=columns)
    expected = np.maximum(0, model.predict(transformer.transform(window_inputs)))
    np.testing.assert_allclose(equation.predict(imputed), expected, rtol=1e-10, atol=1e-8)

    reference = imputed.loc[target_date]
    forecast = float(equation.predict(reference.to_frame().T)[0])
    text = [
        f"GAM | h={horizon} day(s) | {window_label} | {feature_group}",
        f"Fit end: {fit_end.date()} | Training rows: {len(fit_dates)} | Smoothing penalty: {lam:g}",
        "",
        format_equation(equation),
        "",
        "Missing inputs use these medians from the fitting window:",
        *(f"    {name}: {value:.12g}" for name, value in zip(columns, imputer.statistics_, strict=True)),
        "",
        f"Worked forecast for {target_date.date()}",
        f"    Forecast origin: {(target_date - pd.Timedelta(days=horizon)).date()}",
        f"    Intercept + linear terms: {equation.intercept + sum(coef * reference[name] for name, coef in equation.linear.items()):.9f}",
        *(f"    f_{term.feature}({reference[term.feature]:.9g}) = "
          f"{term.evaluate([reference[term.feature]])[0]:+.9f}" for term in equation.smooth),
        f"    Forecast = {forecast:.9f}",
    ]
    if feature_group != GROUPS[0]:
        text.append("    Target-day promotion fields stand in for plans known at the origin.")
    if window.phase == "development" or (horizon == 7 and window_label == "window_05"):
        text.append("    Retrospective fit configuration selected using the full development period.")

    stem = f"gam_equation_h{horizon}_{window_label}_{feature_group}"
    text_path = Path(output_root) / "results" / f"{stem}.txt"
    plot_path = Path(output_root) / "figures" / f"{stem}.png"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text("\n".join(text) + "\n", encoding="utf-8")
    plot_equation(equation, x_fit, reference, target_date, fit_end, horizon, feature_group, plot_path)
    print("\n".join(text))
    print(f"\nEquation: {text_path.relative_to(output_root)}\nFigure:   {plot_path.relative_to(output_root)}")
    return text_path, plot_path


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=1)
    parser.add_argument("--window", default="window_06", dest="window_label")
    parser.add_argument("--feature-group", choices=GROUPS, default=GROUPS[-1])
    parser.add_argument("--target-date", help="Reference date within the selected window (YYYY-MM-DD)")
    parser.add_argument("--daily-path", type=Path, default=ROOT / "data/daily_total.csv")
    parser.add_argument("--tuning-path", type=Path, default=ROOT / "results/tuning.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    export_gam_equation(**vars(parser.parse_args()))
