"""Evaluate the saved RNN on a separately labelled CSV (no training performed).

Example:
    python scripts/evaluate_rnn.py --csv evaluation_template.csv

Fill the CSV with held-out examples first. Do not use training rows if you want
an unbiased estimate of generalisation performance.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detector import load_model_artifacts, predict_with_rnn  # noqa: E402
from utils.language_utils import display_language_name  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="CSV file with Text and Language columns")
    parser.add_argument("--output", default="evaluation_predictions.csv", help="Where to save predictions")
    args = parser.parse_args()

    input_path = Path(args.csv).expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"CSV file not found: {input_path}")

    frame = pd.read_csv(input_path)
    required = {"Text", "Language"}
    if not required.issubset(frame.columns):
        parser.error("CSV must contain columns named Text and Language.")
    frame = frame.dropna(subset=["Text", "Language"]).copy()
    if frame.empty:
        parser.error("CSV contains no labelled rows to evaluate.")

    artifacts = load_model_artifacts()
    predictions = []
    for text in frame["Text"].astype(str):
        predictions.append(predict_with_rnn(text, artifacts)["language"])

    frame["Actual"] = frame["Language"].astype(str).map(display_language_name)
    frame["Predicted"] = predictions
    accuracy = accuracy_score(frame["Actual"], frame["Predicted"])
    labels = sorted(set(frame["Actual"]) | set(frame["Predicted"]))

    print(f"Rows evaluated: {len(frame)}")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification report:")
    print(classification_report(frame["Actual"], frame["Predicted"], zero_division=0))
    print("Confusion matrix labels:", labels)
    print(confusion_matrix(frame["Actual"], frame["Predicted"], labels=labels))

    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    frame.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nPredictions saved to: {output_path}")
    print("No training or model modification was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
