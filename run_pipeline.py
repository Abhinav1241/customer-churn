"""Run the whole project: python run_pipeline.py"""

import time

from src.clean import clean
from src.download import download
from src.evaluate import evaluate
from src.features import build_dataset
from src.train import train_models
from src.utils import read_metrics


def main() -> None:
    start = time.time()
    for number, (name, step) in enumerate([
        ("Download data", download),
        ("Clean", clean),
        ("Build features and labels", build_dataset),
        ("Train and choose a model", train_models),
        ("Test, value the targeting methods, write app data", evaluate),
    ], start=1):
        print(f"[{number}/5] {name}")
        step()

    metrics = read_metrics()
    chosen = metrics["validation"]["chosen_model"]
    print(f"\nChosen model: {chosen}")
    print(f"Test ROC-AUC: {metrics['test']['models'][chosen]['roc_auc']:.3f}")
    print("Simulated profit by method (pounds):")
    for method, value in metrics["business"]["simulated_profit"].items():
        print(f"  {method:25s} {value:10,.0f}")
    print(f"\nDone in {time.time() - start:.0f} seconds. Open the app with: streamlit run app.py")


if __name__ == "__main__":
    main()
