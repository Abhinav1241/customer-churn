"""Fit the three models and choose one, using training and validation data only."""

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import (BUDGET, CALIBRATION_MIN_GAIN, MODELS_DIR, PROCESSED_DIR, SEED,
                        SIMPLICITY_MARGIN, VALUE_CAP_QUANTILE)
from src.features import FEATURES
from src.targeting import customer_value
from src.utils import save_metrics

# Skewed, never-negative features get a log transform in logistic regression.
LOG_FEATURES = [
    "recency_days", "n_orders", "total_spend", "avg_order_value", "units", "n_products",
    "avg_gap_days", "std_gap_days", "lateness_ratio", "spend_last_90", "orders_last_90",
    "n_cancellations", "cancelled_share",
]
PLAIN_FEATURES = [name for name in FEATURES if name not in LOG_FEATURES]

# The whole LightGBM search: ten settings, written out so nothing is hidden.
LGBM_SETTINGS = [
    {"num_leaves": leaves, "min_child_samples": child, "learning_rate": rate}
    for leaves, child, rate in [
        (7, 50, 0.03), (7, 200, 0.03), (15, 50, 0.03), (15, 200, 0.03), (31, 100, 0.03),
        (31, 300, 0.03), (7, 100, 0.01), (15, 100, 0.01), (15, 100, 0.05), (31, 200, 0.01),
    ]
]


def make_logistic() -> Pipeline:
    # The imputer and scaler are inside the pipeline, so they learn from training rows only.
    log_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    plain_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    prepare = ColumnTransformer([
        ("log", log_steps, LOG_FEATURES),
        ("plain", plain_steps, PLAIN_FEATURES),
    ])
    return Pipeline([("prepare", prepare), ("model", LogisticRegression(max_iter=5000))])


def fit_lightgbm(train: pd.DataFrame, valid: pd.DataFrame):
    """Try each setting with early stopping on validation and keep the best ROC-AUC."""
    best_model, best_auc, tried = None, -1.0, []
    for settings in LGBM_SETTINGS:
        model = lgb.LGBMClassifier(
            n_estimators=2000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=SEED, deterministic=True, force_row_wise=True,
            verbose=-1, **settings)
        model.fit(train[FEATURES], train["churned"],
                  eval_X=valid[FEATURES], eval_y=valid["churned"], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        auc = roc_auc_score(valid["churned"], model.predict_proba(valid[FEATURES])[:, 1])
        tried.append({**settings, "trees": int(model.best_iteration_),
                      "validation_roc_auc": round(float(auc), 4)})
        if auc > best_auc:
            best_model, best_auc = model, auc
    return best_model, tried


def top_k_stats(y, score, k=BUDGET) -> dict:
    y = np.asarray(y)
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    precision = y[top].mean()
    return {
        "precision_at_200": float(precision),
        "recall_at_200": float(y[top].sum() / y.sum()),
        "lift_at_200": float(precision / y.mean()),
    }


def score_metrics(y, score, is_probability=True) -> dict:
    result = {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        # A rule such as "days since last purchase" is not a probability: no Brier score.
        "brier": float(brier_score_loss(y, score)) if is_probability else None,
    }
    result.update(top_k_stats(y, score))
    return result


def logit(probability) -> np.ndarray:
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def predict(bundle: dict, data: pd.DataFrame, name: str | None = None) -> np.ndarray:
    """Churn probability from one model; the chosen model also gets its calibrator."""
    name = name or bundle["chosen"]
    probability = bundle["models"][name].predict_proba(data[FEATURES])[:, 1]
    if name == bundle["chosen"] and bundle["calibrator"] is not None:
        probability = bundle["calibrator"].predict_proba(logit(probability))[:, 1]
    return probability


def train_models() -> dict:
    data = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    train = data[data["split"] == "train"]
    valid = data[data["split"] == "validation"]

    logistic = make_logistic().fit(train[FEATURES], train["churned"])
    boosted, search = fit_lightgbm(train, valid)
    models = {"logistic_regression": logistic, "lightgbm": boosted}

    y = valid["churned"]
    results = {"simple_rule": score_metrics(y, valid["recency_days"], is_probability=False)}
    for name, model in models.items():
        results[name] = score_metrics(y, model.predict_proba(valid[FEATURES])[:, 1])

    gain = results["lightgbm"]["roc_auc"] - results["logistic_regression"]["roc_auc"]
    chosen = "lightgbm" if gain > SIMPLICITY_MARGIN else "logistic_regression"

    # Calibration check. Cross-validation means the calibrator is never judged on
    # the rows it learned from.
    raw = models[chosen].predict_proba(valid[FEATURES])[:, 1]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    calibrated = cross_val_predict(LogisticRegression(), logit(raw), y, cv=folds,
                                   method="predict_proba")[:, 1]
    raw_brier = float(brier_score_loss(y, raw))
    calibrated_brier = float(brier_score_loss(y, calibrated))
    use_calibrator = raw_brier - calibrated_brier > CALIBRATION_MIN_GAIN
    calibrator = LogisticRegression().fit(logit(raw), y) if use_calibrator else None

    value_cap = float(np.quantile(customer_value(train["total_spend"], np.inf),
                                  VALUE_CAP_QUANTILE))

    bundle = {"models": models, "chosen": chosen, "calibrator": calibrator,
              "value_cap": value_cap, "features": FEATURES}
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODELS_DIR / "model.joblib", compress=3)

    save_metrics("validation", {
        "customers": int(len(valid)),
        "churn_rate": float(y.mean()),
        "models": results,
        "lightgbm_minus_logistic_roc_auc": float(gain),
        "chosen_model": chosen,
        "simplicity_margin": SIMPLICITY_MARGIN,
        "lightgbm_search": search,
        "calibration": {
            "mean_predicted": float(raw.mean()),
            "actual_churn_rate": float(y.mean()),
            "brier_raw": raw_brier,
            "brier_cross_validated_calibrated": calibrated_brier,
            "calibrator_used": bool(use_calibrator),
        },
        "training_rows": int(len(train)),
        "training_customers": int(train["customer_id"].nunique()),
        "value_cap_pounds": round(value_cap, 2),
        # per one standard deviation of the (log-transformed, scaled) input, in log-odds
        "logistic_coefficients": {
            name.split("__")[1]: round(float(weight), 4)
            for name, weight in zip(logistic.named_steps["prepare"].get_feature_names_out(),
                                    logistic.named_steps["model"].coef_[0])},
    })
    return bundle


if __name__ == "__main__":
    train_models()
