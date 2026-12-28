"""Excel -> Parquet -> cleaned purchase and cancellation tables."""

import duckdb
import pandas as pd

from src.config import EXCEL_NAME, PROCESSED_DIR, PRODUCT_CODE_REGEX, RAW_DIR, SQL_DIR
from src.utils import save_metrics

COLUMN_NAMES = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def excel_to_parquet() -> pd.DataFrame:
    """Read both sheets once; later runs use the much faster Parquet file."""
    parquet_path = PROCESSED_DIR / "raw.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    print("Reading the Excel file (only happens once)...")
    sheets = pd.read_excel(RAW_DIR / EXCEL_NAME, sheet_name=None, engine="calamine")
    frames = []
    for name, frame in sheets.items():
        frame = frame.rename(columns=COLUMN_NAMES)
        frame["sheet"] = name
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)

    # Excel mixes numbers and text in the code columns, so force them to text.
    for column in ["invoice", "stock_code", "description"]:
        raw[column] = raw[column].astype("string").str.strip()
    raw["stock_code"] = raw["stock_code"].str.upper()
    raw["customer_id"] = raw["customer_id"].astype("Int64")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(parquet_path, index=False)
    return raw


def clean() -> None:
    raw = excel_to_parquet()

    con = duckdb.connect()
    con.execute("SET threads = 1")  # same row order and same sums on every run
    con.register("raw_sales", raw)
    con.execute(f"SET VARIABLE product_regex = '{PRODUCT_CODE_REGEX}'")
    con.execute((SQL_DIR / "cleaning.sql").read_text(encoding="utf-8"))

    def count(table: str) -> int:
        return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    # Revenue lost by dropping anonymous rows (ordinary sales only).
    revenue = con.execute("""
        SELECT SUM(quantity * price) AS total,
               SUM(quantity * price) FILTER (WHERE customer_id IS NULL) AS anonymous
        FROM deduplicated
        WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0
    """).fetchone()

    excluded = con.execute("SELECT * FROM excluded_codes").df()
    repeats_within_sheets = int(raw.duplicated().sum())  # "raw" still has the sheet column
    date_range = con.execute("SELECT MIN(invoice_date), MAX(invoice_date) FROM raw_sales").fetchone()

    save_metrics("cleaning", {
        "rows_raw": count("raw_sales"),
        "rows_per_sheet": raw["sheet"].value_counts().to_dict(),
        "first_date": str(date_range[0]),
        "last_date": str(date_range[1]),
        "duplicate_rows_within_a_sheet": repeats_within_sheets,
        "duplicate_rows_across_sheets":
            count("raw_sales") - count("deduplicated") - repeats_within_sheets,
        "rows_after_removing_duplicates": count("deduplicated"),
        "rows_without_customer_id": count("deduplicated") - count("with_customer"),
        "sales_revenue_before_dropping_anonymous": round(revenue[0], 2),
        "sales_revenue_anonymous": round(revenue[1], 2),
        "share_of_sales_revenue_anonymous": round(revenue[1] / revenue[0], 4),
        "rows_with_customer_id": count("with_customer"),
        "rows_cancellation_invoices": count("with_customer") - count("not_cancelled"),
        "rows_cancellations_kept_for_features": count("cancellations"),
        "rows_after_removing_cancellations": count("not_cancelled"),
        "rows_after_positive_quantity_and_price": count("positive_rows"),
        "rows_purchases": count("purchases"),
        "customers_with_a_purchase": con.execute(
            "SELECT COUNT(DISTINCT customer_id) FROM purchases").fetchone()[0],
        "excluded_stock_codes": excluded.to_dict(orient="records"),
    })

    for table in ["purchases", "cancellations"]:
        path = (PROCESSED_DIR / f"{table}.parquet").as_posix()
        con.execute(f"COPY (SELECT * FROM {table} ORDER BY ALL) TO '{path}' (FORMAT PARQUET)")
    con.close()


if __name__ == "__main__":
    clean()
