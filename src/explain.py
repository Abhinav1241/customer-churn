"""SHAP: how much each feature pushed one customer's score up or down."""

import numpy as np
import pandas as pd
import shap

from src.features import FEATURES


def contributions(bundle: dict, data: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """One row per customer, one column per feature, in log-odds.

    Positive pushes the estimate towards churn. These describe the model's
    arithmetic, not the reason a person stopped buying.
    """
    chosen = bundle["chosen"]
    model = bundle["models"][chosen]
    if chosen == "logistic_regression":
        prepare, linear = model.named_steps["prepare"], model.named_steps["model"]
        names = [name.split("__")[1] for name in prepare.get_feature_names_out()]
        explainer = shap.LinearExplainer(linear, prepare.transform(background[FEATURES]))
        values = explainer.shap_values(prepare.transform(data[FEATURES]))
    else:
        names = FEATURES
        values = shap.TreeExplainer(model).shap_values(data[FEATURES])
        values = values[1] if isinstance(values, list) else values
    return pd.DataFrame(np.asarray(values), columns=names, index=data.index)[FEATURES]
