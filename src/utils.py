"""Small helpers shared by the pipeline steps."""

import json

from src.config import METRICS_PATH


def read_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def save_metrics(section: str, values) -> None:
    """Add or replace one section of reports/metrics.json."""
    metrics = read_metrics()
    metrics[section] = values
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
