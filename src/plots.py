"""The charts saved to reports/figures for the README, notebook and study guide."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import FIGURES_DIR  # noqa: E402

ACCENT = "#0F766E"
GREYS = ["#9CA3AF", "#4B5563", "#D97706", "#7C3AED"]

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _save(figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / name, metadata={"Software": None})
    plt.close(figure)


def churn_by_cutoff(cutoffs: list) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    labels = [f"{row['cutoff']}\n({row['split']})" for row in cutoffs]
    rates = [row["churn_rate"] * 100 for row in cutoffs]
    colours = [ACCENT if row["split"] == "test" else GREYS[0] for row in cutoffs]
    bars = axis.bar(labels, rates, color=colours)
    axis.bar_label(bars, fmt="%.0f%%", padding=2)
    axis.set(title="Churn rate changes with the season", ylabel="Customers who churned (%)",
             xlabel="Cutoff date", ylim=(0, 80))
    axis.tick_params(axis="x", labelsize=8)
    _save(figure, "churn_by_cutoff.png")


def profit_by_method(profits: dict, names: dict, intervals: dict) -> None:
    order = sorted(profits, key=profits.get)
    values = [profits[m] for m in order]
    low = [profits[m] - intervals[m][0] for m in order]
    high = [intervals[m][1] - profits[m] for m in order]
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    best = max(profits, key=profits.get)
    axis.barh([names[m] for m in order], values,
              xerr=np.clip([low, high], 0, None), capsize=3,
              color=[ACCENT if m == best else GREYS[0] for m in order])
    for position, (value, extra) in enumerate(zip(values, high)):
        axis.annotate(f"{'-' if value < 0 else ''}£{abs(value):,.0f}", (value + max(extra, 0), position), va="center",
                      xytext=(5, 0), textcoords="offset points")
    axis.set(title="Simulated profit from contacting 200 customers",
             xlabel="Simulated profit on the test period (£), with 95% interval")
    axis.margins(x=0.15)
    _save(figure, "profit_by_method.png")


def profit_curve(curves, names: dict, budget: int) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 4))
    methods = [m for m in names if m != "expected_profit"]
    for method, colour in zip(methods, GREYS):
        axis.plot(curves["contacted"], curves[method], label=names[method], color=colour,
                  linewidth=1.3)
    axis.plot(curves["contacted"], curves["expected_profit"], label=names["expected_profit"],
              color=ACCENT, linewidth=2.4)
    axis.axvline(budget, color="black", linestyle=":", linewidth=1)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(title="Simulated profit against number of customers contacted",
             xlabel="Customers contacted", ylabel="Simulated profit (£)")
    axis.legend(frameon=False, fontsize=8)
    _save(figure, "profit_curve.png")


def gains_curve(actual, scores: dict) -> None:
    figure, axis = plt.subplots(figsize=(6.5, 4.2))
    share = np.arange(1, len(actual) + 1) / len(actual)
    for (name, score), colour in zip(scores.items(), [GREYS[0], ACCENT, GREYS[2]]):
        order = np.argsort(-np.asarray(score), kind="stable")
        found = np.cumsum(np.asarray(actual)[order]) / np.sum(actual)
        axis.plot(share * 100, found * 100, label=name, color=colour)
    axis.plot([0, 100], [0, 100], color="black", linestyle=":", linewidth=1, label="Random")
    axis.set(title="Churners found as more customers are contacted (test)",
             xlabel="Customers contacted, highest score first (%)",
             ylabel="Share of all churners found (%)")
    axis.legend(frameon=False, fontsize=8)
    _save(figure, "gains_curve.png")


def calibration(curves: dict) -> None:
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    axis.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1,
              label="Perfect calibration")
    for (name, points), colour in zip(curves.items(), [GREYS[0], ACCENT]):
        axis.plot([p["predicted"] for p in points], [p["actual"] for p in points],
                  marker="o", label=name, color=colour)
    axis.set(title="Calibration", xlabel="Predicted churn probability",
             ylabel="Share that actually churned", xlim=(0, 1), ylim=(0, 1))
    axis.legend(frameon=False, fontsize=8)
    _save(figure, "calibration.png")


def purchase_gaps(gaps, churn_days: int) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    axis.hist(np.clip(gaps, 0, 365), bins=range(0, 372, 7), color=GREYS[0])
    axis.axvline(churn_days, color=ACCENT, linewidth=2, label=f"{churn_days}-day window")
    axis.set(title="Days between one purchase day and the next",
             xlabel="Days (everything above 365 is in the last bar)", ylabel="Number of gaps")
    axis.legend(frameon=False)
    _save(figure, "purchase_gaps.png")


def feature_importance(labels: list, values: list) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    order = np.argsort(values)
    axis.barh([labels[i] for i in order], [values[i] for i in order], color=ACCENT)
    axis.set(title="What the chosen model relies on",
             xlabel="Average size of each feature's SHAP contribution (log-odds)")
    _save(figure, "feature_importance.png")
