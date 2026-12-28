"""Run the SQL feature and label queries for every cutoff date."""

import duckdb
import numpy as np
import pandas as pd

from src.config import (ALL_CUTOFFS, CHURN_DAYS, HISTORY_DAYS, PROCESSED_DIR, SQL_DIR,
                        TEST_CUTOFF, VALID_CUTOFF)
from src.utils import save_metrics

FEATURES = [
    "recency_days", "n_orders", "total_spend", "avg_order_value", "units", "n_products",
    "avg_gap_days", "std_gap_days", "lateness_ratio", "is_single_order", "spend_last_90",
    "spend_change", "orders_last_90", "orders_change", "n_cancellations", "cancelled_share",
    "is_uk",
]


def features_for_cutoff(con: duckdb.DuckDBPyConnection, cutoff) -> pd.DataFrame:
    query = (SQL_DIR / "features.sql").read_text(encoding="utf-8")
    return con.execute(query, {"cutoff": cutoff, "history_days": HISTORY_DAYS}).df()


def labels_for_cutoff(con: duckdb.DuckDBPyConnection, cutoff) -> pd.DataFrame:
    query = (SQL_DIR / "labels.sql").read_text(encoding="utf-8")
    params = {"cutoff": cutoff, "history_days": HISTORY_DAYS, "churn_days": CHURN_DAYS}
    return con.execute(query, params).df()


def split_name(cutoff) -> str:
    if cutoff == TEST_CUTOFF:
        return "test"
    if cutoff == VALID_CUTOFF:
        return "validation"
    return "train"


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads = 1")  # adding in a fixed order keeps results repeatable
    for table in ["purchases", "cancellations"]:
        path = (PROCESSED_DIR / f"{table}.parquet").as_posix()
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM read_parquet('{path}')")
    return con


def gap_statistics(con: duckdb.DuckDBPyConnection) -> dict:
    """Days between purchase days, used to sanity-check the 90-day churn window.

    Only purchases before the test cutoff are used, so the test period stays unseen.
    """
    gaps = con.execute("""
        WITH days AS (
            SELECT DISTINCT customer_id, CAST(invoice_date AS DATE) AS day
            FROM purchases
            WHERE invoice_date < CAST($cutoff AS TIMESTAMP)
        )
        SELECT date_diff('day', LAG(day) OVER (PARTITION BY customer_id ORDER BY day), day) AS gap
        FROM days
        QUALIFY gap IS NOT NULL
    """, {"cutoff": TEST_CUTOFF}).df()["gap"]
    return {
        "number_of_gaps": int(len(gaps)),
        "median_days": float(gaps.median()),
        "percentile_75_days": float(np.percentile(gaps, 75)),
        "percentile_90_days": float(np.percentile(gaps, 90)),
        "share_within_60_days": round(float((gaps <= 60).mean()), 4),
        "share_within_90_days": round(float((gaps <= 90).mean()), 4),
        "share_within_120_days": round(float((gaps <= 120).mean()), 4),
    }


def build_dataset() -> pd.DataFrame:
    con = connect()
    frames = []
    summary = []
    for cutoff in ALL_CUTOFFS:
        features = features_for_cutoff(con, cutoff)
        labels = labels_for_cutoff(con, cutoff)
        data = features.merge(labels, on=["customer_id", "cutoff"], how="inner",
                              validate="one_to_one")
        assert len(data) == len(features) == len(labels), "features and labels disagree"
        data["split"] = split_name(cutoff)
        frames.append(data)
        summary.append({
            "cutoff": str(cutoff),
            "split": split_name(cutoff),
            "customers": int(len(data)),
            "churned": int(data["churned"].sum()),
            "churn_rate": round(float(data["churned"].mean()), 4),
        })
    save_metrics("cutoffs", summary)
    save_metrics("purchase_gaps", gap_statistics(con))
    con.close()

    dataset = pd.concat(frames, ignore_index=True)
    dataset.to_parquet(PROCESSED_DIR / "dataset.parquet", index=False)
    return dataset


if __name__ == "__main__":
    build_dataset()
