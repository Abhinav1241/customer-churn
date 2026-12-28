"""Score the models on the test cutoff, value the targeting methods, write app data."""

import shutil

import joblib
import numpy as np
import pandas as pd

from src import plots
from src.config import (APP_DATA_DIR, BOOTSTRAP_ROUNDS, BUDGET, CHURN_DAYS, CONTACT_COST,
                        MARGIN, METRICS_PATH, MODELS_DIR, PROCESSED_DIR, SAVE_RATE, SEED,
                        TEST_CUTOFF)
from src.explain import contributions
from src.features import FEATURES
from src.targeting import (METHODS, customer_value, expected_profit, method_profits,
                           profit_curves, rank, realised_profit)
from src.train import predict, score_metrics
from src.utils import read_metrics, save_metrics
from src.wording import LABELS

MODEL_NAMES = {
    "simple_rule": "Simple rule (days since last purchase)",
    "logistic_regression": "Logistic regression",
    "lightgbm": "LightGBM",
}
SENSITIVITY_SAVE_RATES = [0.05, 0.10, 0.20, 0.30, 0.40]
SENSITIVITY_COSTS = [2.0, 5.0, 10.0, 20.0, 40.0]


def interval(samples) -> list:
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def bootstrap_models(y: np.ndarray, scores: dict, chosen: str) -> dict:
    """Resample customers with replacement. One test row is one customer."""
    rng = np.random.default_rng(SEED)
    samples = {name: [] for name in scores}
    for _ in range(BOOTSTRAP_ROUNDS):
        index = rng.integers(0, len(y), len(y))
        for name, score in scores.items():
            samples[name].append(score_metrics(y[index], score[index], name != "simple_rule"))
    result = {}
    for name, rows in samples.items():
        result[name] = {key: interval([r[key] for r in rows])
                        for key in rows[0] if rows[0][key] is not None}
    result["chosen_minus_rule_roc_auc"] = interval(
        [a["roc_auc"] - b["roc_auc"] for a, b in zip(samples[chosen], samples["simple_rule"])])
    return result


def bootstrap_profits(customers: pd.DataFrame, best_simple: str) -> tuple[dict, list]:
    """Interval for each method's profit, re-picking the 200 in every resample."""
    rng = np.random.default_rng(SEED)
    samples = {method: [] for method in METHODS}
    for _ in range(BOOTSTRAP_ROUNDS):
        sample = customers.iloc[rng.integers(0, len(customers), len(customers))]
        # "random" is replaced by its exact average to keep this quick
        samples["random"].append(BUDGET * float(
            realised_profit(sample["churned"], sample["value"]).mean()))
        for method in METHODS:
            if method != "random":
                top = rank(sample, method).head(BUDGET)
                samples[method].append(float(
                    realised_profit(top["churned"], top["value"]).sum()))
    difference = np.array(samples["expected_profit"]) - np.array(samples[best_simple])
    return {m: interval(v) for m, v in samples.items()}, interval(difference)


def calibration_points(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> list:
    """Ten equally sized groups, from lowest to highest predicted risk."""
    groups = np.array_split(np.argsort(probability, kind="stable"), bins)
    return [{"predicted": float(probability[g].mean()), "actual": float(y[g].mean()),
             "customers": int(len(g))} for g in groups]


def purchase_history(customer_ids) -> pd.DataFrame:
    """One row per customer per purchase day before the test cutoff."""
    purchases = pd.read_parquet(PROCESSED_DIR / "purchases.parquet")
    purchases = purchases[(purchases["invoice_date"] < pd.Timestamp(TEST_CUTOFF))
                          & purchases["customer_id"].isin(customer_ids)]
    history = (purchases.assign(day=purchases["invoice_date"].dt.normalize())
               .groupby(["customer_id", "day"], as_index=False)
               .agg(invoices=("invoice", "nunique"), units=("quantity", "sum"),
                    spend=("amount", "sum")))
    history["spend"] = history["spend"].round(2)
    return history


def evaluate() -> None:
    bundle = joblib.load(MODELS_DIR / "model.joblib")
    chosen = bundle["chosen"]
    data = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    train = data[data["split"] == "train"]
    valid = data[data["split"] == "validation"]
    test = data[data["split"] == "test"].reset_index(drop=True)
    y = test["churned"].to_numpy()

    scores = {"simple_rule": test["recency_days"].to_numpy(dtype=float)}
    for name in bundle["models"]:
        scores[name] = predict(bundle, test, name)
    probability = scores[chosen]

    test_results = {name: score_metrics(y, score, name != "simple_rule")
                    for name, score in scores.items()}
    intervals = bootstrap_models(y, scores, chosen)

    valid_probability = predict(bundle, valid)
    calibration = {
        "validation": calibration_points(valid["churned"].to_numpy(), valid_probability),
        "test": calibration_points(y, probability),
    }
    save_metrics("test", {
        "customers": int(len(test)),
        "churned": int(y.sum()),
        "churn_rate": float(y.mean()),
        "label_window_days": CHURN_DAYS,
        "models": test_results,
        "intervals_95": intervals,
        "mean_predicted_probability": float(probability.mean()),
        "calibration": calibration,
    })

    # ---- the business decision -------------------------------------------------
    customers = test.assign(
        probability=probability,
        value=customer_value(test["total_spend"], bundle["value_cap"]),
    )
    customers["expected_profit"] = expected_profit(customers["probability"], customers["value"])
    profits = method_profits(customers)
    simple = [m for m in METHODS if m != "expected_profit"]
    best_simple = max(simple, key=profits.get)
    best = max(profits, key=profits.get)
    profit_intervals, difference_interval = bootstrap_profits(customers, best_simple)

    selection = {}
    for method in METHODS:
        if method == "random":
            continue
        top = rank(customers, method).head(BUDGET)
        selection[method] = {
            "churners_contacted": int(top["churned"].sum()),
            "average_value_pounds": float(top["value"].mean()),
        }

    sensitivity = []
    for save_rate in SENSITIVITY_SAVE_RATES:
        for cost in SENSITIVITY_COSTS:
            row = method_profits(customers, contact_cost=cost, save_rate=save_rate, draws=200)
            # the exact average for random, so that the table has no sampling noise
            row["random"] = float(BUDGET * realised_profit(
                customers["churned"], customers["value"], save_rate, MARGIN, cost).mean())
            sensitivity.append({"save_rate": save_rate, "contact_cost": cost,
                                "best_method": max(row, key=row.get), "profit": row})

    curves = profit_curves(customers)
    peak = {m: {"customers": int(curves["contacted"][curves[m].idxmax()]),
                "profit": float(curves[m].max())} for m in METHODS if m != "random"}

    save_metrics("business", {
        "assumptions": {"budget": BUDGET, "contact_cost_pounds": CONTACT_COST,
                        "save_rate": SAVE_RATE, "margin": MARGIN,
                        "note": "Assumptions, not facts from the data."},
        "simulated_profit": profits,
        "simulated_profit_intervals_95": profit_intervals,
        "best_method": best,
        "best_method_excluding_expected_profit": best_simple,
        "expected_profit_minus_best_other": profits["expected_profit"] - profits[best_simple],
        "expected_profit_minus_best_other_interval_95": difference_interval,
        "selection": selection,
        # value is gross spend, so check how often the list leans on cancelled orders
        "top_200_cancelled_over_half_of_spend": int(
            (rank(customers, "expected_profit").head(BUDGET)["cancelled_share"] > 0.5).sum()),
        "model_predicted_profit_top_200": float(
            rank(customers, "expected_profit").head(BUDGET)["expected_profit"].sum()),
        "customers_with_positive_expected_profit": int((customers["expected_profit"] > 0).sum()),
        "best_stopping_point": peak,
        "sensitivity": sensitivity,
    })

    # ---- explanations, charts and app files ------------------------------------
    explained = contributions(bundle, test, train)
    importance = explained.abs().mean().sort_values(ascending=False)
    save_metrics("feature_importance", {k: float(v) for k, v in importance.items()})

    metrics = read_metrics()
    gaps_source = pd.read_parquet(PROCESSED_DIR / "purchases.parquet")
    gaps_source = gaps_source[gaps_source["invoice_date"] < pd.Timestamp(TEST_CUTOFF)]
    days = (gaps_source.assign(day=gaps_source["invoice_date"].dt.normalize())
            [["customer_id", "day"]].drop_duplicates().sort_values(["customer_id", "day"]))
    plots.purchase_gaps(days.groupby("customer_id")["day"].diff().dt.days.dropna(), CHURN_DAYS)
    plots.churn_by_cutoff(metrics["cutoffs"])
    plots.profit_by_method(profits, METHODS, profit_intervals)
    plots.profit_curve(curves, METHODS, BUDGET)
    plots.gains_curve(y, {MODEL_NAMES[n]: s for n, s in scores.items()})
    plots.calibration({"Validation": calibration["validation"], "Test": calibration["test"]})
    plots.feature_importance([LABELS[n] for n in importance.index], list(importance.values))

    APP_DATA_DIR.mkdir(exist_ok=True)
    columns = ["customer_id", "probability", "value", "churned", *FEATURES]
    customers[columns].to_parquet(APP_DATA_DIR / "customers.parquet", index=False)
    explained.assign(customer_id=test["customer_id"]).to_parquet(
        APP_DATA_DIR / "explanations.parquet", index=False)
    purchase_history(test["customer_id"]).to_parquet(
        APP_DATA_DIR / "history.parquet", index=False)
    shutil.copyfile(METRICS_PATH, APP_DATA_DIR / "metrics.json")


if __name__ == "__main__":
    evaluate()
