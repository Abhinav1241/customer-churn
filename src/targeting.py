"""The business decision: which customers to contact, and what that is worth.

Everything here works on a table with the columns
    customer_id, probability, value, total_spend, recency_days, churned
The save rate, margin and contact cost are assumptions, not facts from the data.
"""

import numpy as np
import pandas as pd

from src.config import BUDGET, CONTACT_COST, HISTORY_DAYS, MARGIN, RANDOM_DRAWS, SAVE_RATE, SEED

METHODS = {
    "random": "Random",
    "longest_since_purchase": "Longest since last purchase",
    "highest_spend": "Highest spend",
    "highest_risk": "Highest churn probability",
    "expected_profit": "Highest expected profit",
}

# The column each method sorts by (random has none).
SORT_COLUMN = {
    "longest_since_purchase": "recency_days",
    "highest_spend": "total_spend",
    "highest_risk": "probability",
    "expected_profit": "expected_profit",
}


def customer_value(total_spend, cap: float):
    """Average spend per 90 days over the 180-day history, with extremes capped."""
    return np.minimum(np.asarray(total_spend, dtype=float) * 90 / HISTORY_DAYS, cap)


def expected_profit(probability, value, save_rate=SAVE_RATE, margin=MARGIN,
                    contact_cost=CONTACT_COST):
    """What we expect to gain by contacting a customer, before knowing what happens."""
    return probability * save_rate * value * margin - contact_cost


def realised_profit(churned, value, save_rate=SAVE_RATE, margin=MARGIN,
                    contact_cost=CONTACT_COST):
    """Simulated gain once we know who really churned.

    Only a customer who would have left can be saved; the contact is paid for anyway.
    """
    return churned * save_rate * value * margin - contact_cost


def rank(customers: pd.DataFrame, method: str, save_rate=SAVE_RATE, margin=MARGIN,
         contact_cost=CONTACT_COST) -> pd.DataFrame:
    """Customers in the order this method would contact them."""
    ranked = customers.assign(expected_profit=expected_profit(
        customers["probability"], customers["value"], save_rate, margin, contact_cost))
    # customer_id breaks ties so the result is the same every time
    return ranked.sort_values([SORT_COLUMN[method], "customer_id"], ascending=[False, True])


def method_profits(customers: pd.DataFrame, budget=BUDGET, contact_cost=CONTACT_COST,
                   save_rate=SAVE_RATE, margin=MARGIN, draws=RANDOM_DRAWS) -> dict:
    """Simulated profit of each of the five ways to pick `budget` customers."""
    budget = min(budget, len(customers))
    gain = realised_profit(customers["churned"], customers["value"], save_rate, margin,
                           contact_cost).to_numpy()
    rng = np.random.default_rng(SEED)
    random_totals = [gain[rng.choice(len(gain), budget, replace=False)].sum()
                     for _ in range(draws)]
    result = {"random": float(np.mean(random_totals))}

    for method in SORT_COLUMN:
        top = rank(customers, method, save_rate, margin, contact_cost).head(budget)
        result[method] = float(realised_profit(top["churned"], top["value"], save_rate,
                                               margin, contact_cost).sum())
    return result


def profit_curves(customers: pd.DataFrame, contact_cost=CONTACT_COST, save_rate=SAVE_RATE,
                  margin=MARGIN) -> pd.DataFrame:
    """Simulated profit as the number of customers contacted grows, per method."""
    counts = np.arange(1, len(customers) + 1)
    gain = realised_profit(customers["churned"], customers["value"], save_rate, margin,
                           contact_cost)
    curves = {"contacted": counts, "random": counts * gain.mean()}
    for method in SORT_COLUMN:
        ordered = rank(customers, method, save_rate, margin, contact_cost)
        curves[method] = realised_profit(ordered["churned"], ordered["value"], save_rate,
                                         margin, contact_cost).cumsum().to_numpy()
    return pd.DataFrame(curves)
