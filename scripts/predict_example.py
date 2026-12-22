"""Predict a month-end closing price from Open, High and Low with the saved model.

Examples
--------
Single month:
    python scripts/predict_example.py --open 100 --high 115 --low 88

Batch (CSV with columns Open, High, Low):
    python scripts/predict_example.py --csv new_months.csv

The script loads ``models/best_model.joblib`` (a Ridge pipeline fitted on the
close-to-open ratio) and writes batch predictions next to the input CSV as
``<name>_predictions.csv``. Predictions are clipped to the month's [Low, High]
range by the pipeline.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from yes_bank_pipeline import predict_close, predict_frame  # noqa: E402

DEFAULT_MODEL = PROJECT_ROOT / "models" / "best_model.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict month-end close from Open, High, Low.")
    parser.add_argument("--open", dest="open_price", type=float, help="Opening price of the month (₹).")
    parser.add_argument("--high", type=float, help="Highest price of the month (₹).")
    parser.add_argument("--low", type=float, help="Lowest price of the month (₹).")
    parser.add_argument("--csv", type=Path, help="CSV file with columns Open, High, Low.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to the joblib model.")
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(
            f"Model not found at {args.model}. Run `python scripts/build_notebook.py` to create it."
        )
    model = joblib.load(args.model)

    if args.csv is not None:
        frame = pd.read_csv(args.csv)
        result = predict_frame(model, frame)
        output_path = args.csv.with_name(f"{args.csv.stem}_predictions.csv")
        result.to_csv(output_path, index=False)
        print(result.to_string(index=False))
        print(f"\nPredictions written to: {output_path}")
        return

    if args.open_price is None or args.high is None or args.low is None:
        parser.error("Provide either --open/--high/--low for one month, or --csv for a batch.")

    price = predict_close(model, args.open_price, args.high, args.low)
    ratio = price / args.open_price
    print(
        f"Open ₹{args.open_price:.2f} | High ₹{args.high:.2f} | Low ₹{args.low:.2f} "
        f"-> predicted close ₹{price:.2f}  (close/open = {ratio:.4f})"
    )


if __name__ == "__main__":
    main()
