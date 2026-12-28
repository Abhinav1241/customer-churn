"""Fast checks, mostly on tiny hand-made data. No download or training needed."""

import json
from datetime import date

import duckdb
import pandas as pd
import pytest

from src.config import APP_DATA_DIR, CHURN_DAYS
from src.features import features_for_cutoff, labels_for_cutoff
from src.field import field_data
from src.targeting import expected_profit, method_profits, realised_profit

CUTOFF = date(2011, 1, 1)


def purchase(customer, when, invoice, amount=10.0):
    return {"customer_id": customer, "invoice": invoice, "invoice_date": pd.Timestamp(when),
            "stock_code": "10001", "quantity": 1, "price": amount, "amount": amount,
            "country": "United Kingdom"}


def database(purchases: list, cancellations: list | None = None):
    con = duckdb.connect()
    con.register("p", pd.DataFrame(purchases))
    con.execute("CREATE TABLE purchases AS SELECT * FROM p")
    con.execute("""CREATE TABLE cancellations (customer_id BIGINT, invoice VARCHAR,
                   invoice_date TIMESTAMP, stock_code VARCHAR, amount DOUBLE)""")
    for row in cancellations or []:
        con.execute("INSERT INTO cancellations VALUES (?, ?, ?, '10001', ?)", row)
    return con


HISTORY = [
    purchase(1, "2010-10-01 10:00", "A1", 30.0),
    purchase(1, "2010-12-01 10:00", "A2", 50.0),
    purchase(2, "2010-11-15 10:00", "B1", 20.0),
]


def test_future_rows_do_not_change_features():
    before = features_for_cutoff(database(HISTORY), CUTOFF)
    future = [
        purchase(1, "2011-01-01 00:00", "F1", 9999.0),   # exactly on the cutoff
        purchase(1, "2011-02-10 09:00", "F2", 9999.0),
        purchase(2, "2011-06-01 09:00", "F3", 9999.0),
        purchase(3, "2011-01-05 09:00", "F4", 9999.0),   # a customer first seen later
    ]
    later_cancellation = [(1, "C9", pd.Timestamp("2011-01-02"), 500.0)]
    after = features_for_cutoff(database(HISTORY + future, later_cancellation), CUTOFF)
    pd.testing.assert_frame_equal(before, after)


def test_feature_values_by_hand():
    row = features_for_cutoff(database(HISTORY), CUTOFF).set_index("customer_id").loc[1]
    assert row["recency_days"] == 31          # 1 December to 1 January
    assert row["n_orders"] == 2
    assert row["total_spend"] == 80.0
    assert row["avg_gap_days"] == 61          # 1 October to 1 December
    assert row["lateness_ratio"] == pytest.approx(31 / 61)
    assert row["spend_last_90"] == 50.0       # 1 October is 92 days before the cutoff
    assert row["is_single_order"] == 0


def test_one_order_customer_has_no_gap():
    row = features_for_cutoff(database(HISTORY), CUTOFF).set_index("customer_id").loc[2]
    assert row["is_single_order"] == 1
    assert pd.isna(row["avg_gap_days"]) and pd.isna(row["lateness_ratio"])


def test_labels_on_the_boundaries():
    last_day = pd.Timestamp(CUTOFF) + pd.Timedelta(days=CHURN_DAYS)
    rows = [purchase(c, "2010-12-01", f"H{c}") for c in (1, 2, 3, 4)]
    rows += [
        purchase(1, "2011-01-01 00:00", "L1"),                  # on the cutoff: came back
        purchase(2, last_day - pd.Timedelta(minutes=1), "L2"),  # last moment: came back
        purchase(3, last_day, "L3"),                            # exactly 90 days: too late
    ]
    labels = labels_for_cutoff(database(rows), CUTOFF).set_index("customer_id")["churned"]
    assert labels.to_dict() == {1: 0, 2: 0, 3: 1, 4: 1}


def test_only_eligible_customers_and_one_row_each():
    rows = HISTORY + [
        purchase(4, "2010-05-01", "OLD"),     # more than 180 days before the cutoff
        purchase(5, "2011-01-01", "NEW"),     # first purchase on the cutoff date
    ]
    con = database(rows)
    for table in (features_for_cutoff(con, CUTOFF), labels_for_cutoff(con, CUTOFF)):
        assert sorted(table["customer_id"]) == [1, 2]
        assert not table.duplicated(["customer_id", "cutoff"]).any()


def test_profit_matches_hand_calculation():
    # 0.8 chance of leaving x 20% saved x £400 x 25% margin - £10 = £6
    assert expected_profit(0.8, 400, 0.2, 0.25, 10) == pytest.approx(6.0)
    # really churned: 0.2 x 400 x 0.25 - 10 = £10. Did not: the £10 is lost.
    assert realised_profit(1, 400, 0.2, 0.25, 10) == pytest.approx(10.0)
    assert realised_profit(0, 400, 0.2, 0.25, 10) == pytest.approx(-10.0)


def test_method_comparison_by_hand():
    customers = pd.DataFrame({
        "customer_id": [1, 2, 3],
        "probability": [0.9, 0.5, 0.1],
        "value": [100.0, 1000.0, 2000.0],
        "total_spend": [200.0, 2000.0, 4000.0],
        "recency_days": [150, 40, 5],
        "churned": [1, 1, 0],
    })
    profits = method_profits(customers, budget=1, contact_cost=10, save_rate=0.2,
                             margin=0.25, draws=5000)
    assert profits["highest_risk"] == pytest.approx(-5.0)          # customer 1
    assert profits["longest_since_purchase"] == pytest.approx(-5.0)
    assert profits["highest_spend"] == pytest.approx(-10.0)        # customer 3 stayed
    assert profits["expected_profit"] == pytest.approx(40.0)       # customer 2
    assert profits["random"] == pytest.approx((-5 + 40 - 10) / 3, abs=1.5)


def test_dot_field_agrees_with_the_pipeline():
    """The picture on the Overview page must show the same numbers as metrics.json."""
    customers = pd.read_parquet(APP_DATA_DIR / "customers.parquet")
    business = json.loads((APP_DATA_DIR / "metrics.json").read_text(encoding="utf-8"))["business"]
    data = field_data(customers)
    for key, method in data["methods"].items():
        assert len(method["ids"]) == len(set(method["ids"])) == 200
        assert method["profit"] == pytest.approx(business["simulated_profit"][key], abs=0.01)
        if key != "random":
            assert method["left"] == business["selection"][key]["churners_contacted"]
