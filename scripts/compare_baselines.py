"""Check the saved model and compare it with the simple rules it has to beat.

The script loads models/best_model.joblib, recomputes the holdout metrics, and then asks
three questions that a table of averages does not answer:

1. Is the gain over the midpoint rule, (High + Low) / 2, real or luck?
2. Is there any practical difference between Ridge and plain linear regression?
3. How much of the good score of a shuffled split comes from seeing the future, and how
   much comes from testing on easier months?

Nothing is retrained for the report: linear regression is refitted only to have its
predictions month by month. Results go to models/baseline_comparison.json.

Usage: python scripts/compare_baselines.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from yes_bank_pipeline import build_pipeline  # noqa: E402

INPUTS = ["Open", "High", "Low"]
N_TRAIN = 148
SEED = 42
N_BOOT = 20_000


def load_prices() -> pd.DataFrame:
    """Read the monthly prices in time order."""
    df = pd.read_csv(ROOT / "data" / "yes_bank_stock_prices.csv")
    df["Date"] = pd.to_datetime(df["Date"], format="%b-%y")
    return df.sort_values("Date").reset_index(drop=True)


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def midpoint(frame: pd.DataFrame) -> np.ndarray:
    """The simplest rule that uses the month's range."""
    return ((frame["High"] + frame["Low"]) / 2).to_numpy()


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = np.abs(actual - predicted)
    return {
        "MAE": round(float(error.mean()), 4),
        "median_abs_error": round(float(np.median(error)), 4),
        "RMSE": round(rmse(actual, predicted), 4),
        "R2": round(float(1 - np.sum((actual - predicted) ** 2) / np.sum((actual - actual.mean()) ** 2)), 5),
        "MAPE": round(float(np.mean(error / actual) * 100), 4),
        "median_pct_error": round(float(np.median(error / actual) * 100), 2),
    }


def bootstrap_gain(better: np.ndarray, worse: np.ndarray) -> dict:
    """Resample the holdout months and return 95% intervals for the drop in RMSE and MAE."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(better), (N_BOOT, len(better)))
    d_rmse = np.sqrt((worse[idx] ** 2).mean(axis=1)) - np.sqrt((better[idx] ** 2).mean(axis=1))
    d_mae = worse[idx].mean(axis=1) - better[idx].mean(axis=1)
    return {
        "rmse_gain_95ci": [round(float(v), 2) for v in np.percentile(d_rmse, [2.5, 97.5])],
        "mae_gain_95ci": [round(float(v), 2) for v in np.percentile(d_mae, [2.5, 97.5])],
        "share_of_resamples_without_rmse_gain": round(float((d_rmse <= 0).mean()), 3),
    }


def review_flags(frame: pd.DataFrame, estimate: np.ndarray) -> int:
    """Months the recommended rule would send to a person: gap above Rs 10 or 10%, or range above 40% of the open."""
    gap = (frame["Close"] - estimate).abs()
    wide = (frame["High"] - frame["Low"]) / frame["Open"] > 0.40
    return int(((gap > 10) | (gap / frame["Close"] > 0.10) | wide).sum())


def main() -> dict:
    df = load_prices()
    train, test = df.iloc[:N_TRAIN], df.iloc[N_TRAIN:]
    actual = test["Close"].to_numpy()

    # 1) The saved model, as delivered
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    ridge = model.predict(test[INPUTS])
    ols = build_pipeline(LinearRegression()).fit(train[INPUTS], train["Close"]).predict(test[INPUTS])
    mid = midpoint(test)
    e_ridge, e_ols, e_mid = (np.abs(actual - p) for p in (ridge, ols, mid))

    # 2) The same rolling folds as in the notebook, for Ridge and for the midpoint rule
    folds = []
    for fit_idx, val_idx in TimeSeriesSplit(n_splits=5).split(train):
        fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        pred = build_pipeline(Ridge(alpha=0.3)).fit(fit[INPUTS], fit["Close"]).predict(val[INPUTS])
        folds.append({"ridge": round(rmse(val["Close"], pred), 3), "midpoint": round(rmse(val["Close"], midpoint(val)), 3)})

    # 3) Shuffled folds, but scored on the same 37 late months as the chronological split
    raw = LinearRegression()
    chrono = raw.fit(train[INPUTS], train["Close"]).predict(test[INPUTS])
    shuffled = cross_val_predict(LinearRegression(), df[INPUTS], df["Close"], cv=KFold(5, shuffle=True, random_state=SEED))

    result = {
        "saved_model_holdout": metrics(actual, ridge),
        "ols_holdout": metrics(actual, ols),
        "midpoint_holdout": metrics(actual, mid),
        "ridge_vs_midpoint": {
            "months_ridge_closer": int((e_ridge < e_mid).sum()),
            "months": int(len(actual)),
            "wilcoxon_p_absolute_error": round(float(stats.wilcoxon(e_ridge, e_mid).pvalue), 3),
            **bootstrap_gain(e_ridge, e_mid),
            "cv_rmse_by_fold": folds,
            "cv_rmse_mean": {k: round(float(np.mean([f[k] for f in folds])), 3) for k in ("ridge", "midpoint")},
        },
        "ridge_vs_ols": {
            "largest_prediction_gap_rupees": round(float(np.abs(ridge - ols).max()), 2),
            "ols_rmse_advantage_95ci": bootstrap_gain(e_ols, e_ridge)["rmse_gain_95ci"],
        },
        "shuffling_check_raw_price_ols": {
            "chronological_rmse_last_37_months": round(rmse(actual, chrono), 2),
            "shuffled_folds_rmse_same_37_months": round(rmse(actual, shuffled[N_TRAIN:]), 2),
            "shuffled_folds_rmse_all_months": round(rmse(df["Close"], shuffled), 2),
        },
        "review_rule_flags": {
            "holdout": review_flags(test, ridge), "holdout_months": len(test),
            "training": review_flags(train, model.predict(train[INPUTS])), "training_months": len(train),
        },
        "bootstrap": {"resamples": N_BOOT, "seed": SEED},
    }
    (ROOT / "models" / "baseline_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
