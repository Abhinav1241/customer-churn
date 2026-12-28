"""The centrepiece of the Overview page: every customer as one dot (see field.html)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BUDGET, CONTACT_COST, MARGIN, SAVE_RATE, SEED
from src.targeting import method_profits, rank

TEMPLATE = Path(__file__).with_name("field.html")

# Shortest honest names, in the order a visitor is likely to try them.
NAMES = {
    "highest_risk": "Most likely to leave",
    "highest_spend": "Top spenders",
    "longest_since_purchase": "Quiet the longest",
    "random": "At random",
    "expected_profit": "Best expected profit",
}


def reason(key: str, value: float, left: int) -> str:
    """One sentence on why a rule wins or loses, shown at the moment of the reveal."""
    worth = f"£{value:,.0f}"
    return {
        "highest_risk": f"{left} really were leaving, but these customers spend about {worth} in "
                        f"90 days: too little to repay a £{CONTACT_COST:.0f} offer.",
        "highest_spend": f"They spend a lot (about {worth}), but only {left} were leaving, so most "
                         "offers go to people who would have stayed.",
        "longest_since_purchase": f"{left} were leaving, but the average is only {worth} in 90 "
                                  "days, which does not cover the offers.",
        "random": f"About {left} of any 200 leave, and a typical customer is too small to repay "
                  "the offers.",
        "expected_profit": f"Only {left} were leaving, but the list averages {worth} in 90 days, "
                           "so each one kept is worth far more than the offers cost.",
    }[key]


def field_data(customers: pd.DataFrame) -> dict:
    """Everything the page needs, worked out with the same functions as the pipeline."""
    customers = customers.reset_index(drop=True)
    profits = method_profits(customers)
    methods = {}
    for key, name in NAMES.items():
        if key == "random":
            chosen = np.random.default_rng(SEED).choice(len(customers), BUDGET, replace=False)
            left = round(BUDGET * customers["churned"].mean())  # the average draw
        else:
            chosen = rank(customers, key).head(BUDGET).index.to_numpy()
            left = int(customers.loc[chosen, "churned"].sum())
        methods[key] = {"name": name, "ids": [int(i) for i in chosen], "left": int(left),
                        "profit": round(profits[key], 2),
                        "why": reason(key, float(customers.loc[chosen, "value"].mean()), int(left))}
    return {
        "id": customers["customer_id"].astype(int).tolist(),
        "p": customers["probability"].round(4).tolist(),
        "v": customers["value"].round(0).tolist(),
        "c": customers["churned"].astype(int).tolist(),
        "cap": float(customers["value"].max()),
        "budget": BUDGET,
        "order": list(NAMES),
        "methods": methods,
        "assumptions": f"Simulated with assumed £{CONTACT_COST:.0f} per contact, "
                       f"{SAVE_RATE:.0%} save rate and {MARGIN:.0%} margin.",
    }


def field_html(customers: pd.DataFrame) -> str:
    """A self-contained page. Only numbers from our own files go into it."""
    data = json.dumps(field_data(customers), separators=(",", ":"))
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data)
