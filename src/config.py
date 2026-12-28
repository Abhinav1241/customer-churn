"""Every path, date and constant the project uses, in one place."""

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
APP_DATA_DIR = ROOT / "app_data"
MODELS_DIR = ROOT / "models"

DATA_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
EXCEL_NAME = "online_retail_II.xlsx"

# A product code starts with five digits (for example 85123A). Everything else
# in this dataset is postage, fees, manual entries, vouchers or test rows.
PRODUCT_CODE_REGEX = r"^\d{5}"

HISTORY_DAYS = 180  # features and eligibility look back this far
CHURN_DAYS = 90     # churned = no purchase in this many days from the cutoff

TRAIN_CUTOFFS = [date(2010, 6, 17), date(2010, 9, 15), date(2010, 12, 14), date(2011, 3, 14)]
VALID_CUTOFF = date(2011, 6, 12)
TEST_CUTOFF = date(2011, 9, 10)
ALL_CUTOFFS = TRAIN_CUTOFFS + [VALID_CUTOFF, TEST_CUTOFF]

SEED = 42

# Business assumptions. These are NOT facts from the data.
BUDGET = 200          # customers we can contact
CONTACT_COST = 10.0   # pounds per contact
SAVE_RATE = 0.20      # share of would-be churners that the offer keeps
MARGIN = 0.25         # profit share of revenue
VALUE_CAP_QUANTILE = 0.99

BOOTSTRAP_ROUNDS = 1000
RANDOM_DRAWS = 2000

# Model choice rule, fixed before looking at any result: keep logistic regression
# unless LightGBM beats its validation ROC-AUC by more than this.
SIMPLICITY_MARGIN = 0.01
# Calibrate only if cross-validated validation Brier improves by more than this.
CALIBRATION_MIN_GAIN = 0.002
