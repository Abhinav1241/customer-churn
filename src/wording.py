"""Plain-English names for features and sentences about one customer's values."""

import pandas as pd

LABELS = {
    "recency_days": "Days since last purchase",
    "n_orders": "Number of order days",
    "total_spend": "Total spend (£)",
    "avg_order_value": "Average spend per order day (£)",
    "units": "Units bought",
    "n_products": "Different products bought",
    "avg_gap_days": "Usual days between orders",
    "std_gap_days": "How irregular the gaps are (days)",
    "lateness_ratio": "Current wait compared with usual gap",
    "is_single_order": "Only one order day",
    "spend_last_90": "Spend in the last 90 days (£)",
    "spend_change": "Recent spend trend (-1 to +1)",
    "orders_last_90": "Order days in the last 90 days",
    "orders_change": "Change in order days, last 90 vs previous 90",
    "n_cancellations": "Cancellations",
    "cancelled_share": "Cancelled value as a share of spend",
    "is_uk": "Based in the UK",
}


def count(number, word: str) -> str:
    return f"{number:,.0f} {word}{'' if round(number) == 1 else 's'}"


def describe(feature: str, value) -> str:
    """A short sentence stating what this customer's value for a feature is."""
    if pd.isna(value):
        return {
            "avg_gap_days": "No usual gap yet (ordered on one day only)",
            "std_gap_days": "Too few orders to measure how regular they are",
            "lateness_ratio": "No usual gap to compare the current wait with",
        }.get(feature, f"{LABELS[feature]}: not available")

    sentences = {
        "recency_days": lambda v: f"Last bought {count(v, 'day')} ago",
        "n_orders": lambda v: f"Ordered on {count(v, 'day')} in 180 days",
        "total_spend": lambda v: f"Spent £{v:,.0f} in 180 days",
        "avg_order_value": lambda v: f"Spends about £{v:,.0f} per order day",
        "units": lambda v: f"Bought {count(v, 'unit')}",
        "n_products": lambda v: f"Bought {count(v, 'different product')}",
        "avg_gap_days": lambda v: f"Usually {count(v, 'day')} between orders",
        "std_gap_days": lambda v: f"Gaps between orders vary by about {count(v, 'day')}",
        "lateness_ratio": lambda v: f"Current wait is {v:.1f} times the usual gap",
        "is_single_order": lambda v: ("Has ordered on only one day" if v
                                      else "Has ordered on more than one day"),
        "spend_last_90": lambda v: f"Spent £{v:,.0f} in the last 90 days",
        "spend_change": lambda v: f"{(v + 1) / 2:.0%} of the spend came in the last 90 days",
        "orders_last_90": lambda v: f"{count(v, 'order day')} in the last 90 days",
        "orders_change": lambda v: f"{v:+.0f} order days compared with the 90 days before",
        "n_cancellations": lambda v: count(v, "cancellation"),
        "cancelled_share": lambda v: f"Cancelled value equals {v:.0%} of spend",
        "is_uk": lambda v: "Based in the UK" if v else "Based outside the UK",
    }
    return sentences[feature](value)
