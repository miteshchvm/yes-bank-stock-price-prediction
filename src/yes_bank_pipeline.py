"""Reusable scikit-learn components for the Yes Bank closing-price project.

The pipeline is small and has few dependencies, so the fitted model
saved with joblib can be loaded from any script that has this module on its
import path.

What the pipeline does
----------------------
Input : a pandas DataFrame with columns ``Open``, ``High``, ``Low``
        (one row per month, same-month values only).
Output: the predicted month-end ``Close`` in rupees.

Why a custom target wrapper?
----------------------------
Yes Bank's monthly price level is strongly non-stationary: it rose from about
Rs 13 in 2005 to Rs 368 in 2018 and then collapsed to about Rs 12 in 2020.
Models trained directly on the rupee price cannot extrapolate that path well
(trees literally cannot predict outside the range of their training targets).
We therefore fit the *close-to-open ratio* (``Close / Open``) -- a scale-free,
stationary quantity that behaves like a monthly return factor -- and rebuild
the rupee close as ``Open x predicted ratio``. Features are likewise expressed
relative to the month's opening price, which keeps them comparable across
price regimes and removes the severe multicollinearity of raw OHLC levels.

Leakage guardrail
-----------------
Every feature is computed from the *same month's* Open, High and Low only. The
Close is never used as an input. The pipeline is still an *in-month estimation*
model: it can value the month-end close once the month's trading range is
known, but it is not a next-month forecast. See the notebook and report for a
lagged-feature forecast stress test.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = ("Open", "High", "Low")
#: Features used by the model. ``range_pct`` is kept in the feature frame for
#: EDA but excluded from the model because it equals high_to_open - low_to_open
#: and would make the linear design matrix exactly collinear.
FEATURE_COLUMNS = ("high_to_open", "low_to_open", "open_pos")
PRICE_COLUMNS = ("open", "high", "low")


def validate_ohlc(X: pd.DataFrame | dict) -> pd.DataFrame:
    """Validate and normalise an OHLC frame.

    Returns a copy with columns ``Open``, ``High``, ``Low``, ``Close`` (when
    present) as floats, preserving the index. Raises ``ValueError`` with a
    helpful message when the OHLC ordering is violated.
    """
    if isinstance(X, dict):
        X = pd.DataFrame(X)
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame or a dict of columns.")
    missing = [c for c in REQUIRED_COLUMNS if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required OHLC column(s): {missing}. Expected Open, High, Low.")
    frame = X.copy()
    for col in [c for c in ("Open", "High", "Low", "Close") if c in frame.columns]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
        if frame[col].isna().any():
            raise ValueError(f"Column {col!r} contains missing or non-numeric values.")
    if (frame[list(REQUIRED_COLUMNS)] <= 0).any().any():
        raise ValueError("Open, High and Low must be strictly positive.")
    if (frame["High"] < frame["Low"]).any():
        raise ValueError("Invalid OHLC row(s): High < Low.")
    if (frame["High"] < frame["Open"]).any() or (frame["Low"] > frame["Open"]).any():
        raise ValueError("Invalid OHLC row(s): Open must lie between Low and High.")
    if "Close" in frame.columns:
        if (frame["Close"] > frame["High"]).any() or (frame["Close"] < frame["Low"]).any():
            raise ValueError("Invalid OHLC row(s): Close must lie between Low and High.")
    return frame


class OHLCFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive scale-free, intra-month features from Open, High and Low."""

    def fit(self, X, y=None):
        self._frame = validate_ohlc(X)
        self.n_features_in_ = self._frame.shape[1]
        return self

    def transform(self, X):
        frame = validate_ohlc(X)
        out = pd.DataFrame(index=frame.index)
        out["high_to_open"] = frame["High"] / frame["Open"]
        out["low_to_open"] = frame["Low"] / frame["Open"]
        out["range_pct"] = (frame["High"] - frame["Low"]) / frame["Open"]
        month_range = (frame["High"] - frame["Low"]).to_numpy()
        out["open_pos"] = np.where(
            month_range > 0,
            (frame["Open"] - frame["Low"]).to_numpy() / np.where(month_range > 0, month_range, 1.0),
            0.5,  # a flat month has no meaningful position; use the midpoint
        )
        out["open"] = frame["Open"]
        out["high"] = frame["High"]
        out["low"] = frame["Low"]
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(FEATURE_COLUMNS) + ["range_pct", "open", "high", "low"], dtype=object)


class RatioCloseRegressor(BaseEstimator, RegressorMixin):
    """Fit a regressor on ``Close / Open`` and rebuild the rupee close.

    Parameters
    ----------
    regressor : estimator, default=Ridge(alpha=0.3)
        Any scikit-learn regressor. Features are standardised before fitting.
    clip_to_range : bool, default=True
        Clip the predicted close to the month's ``[Low, High]`` range. The
        close is bounded by the month's low and high by definition, so this is
        a domain guardrail; on the project holdout it did not change any
        prediction, but it protects future unusual inputs.

    The input frame must contain ``high_to_open``, ``low_to_open``,
    ``open_pos``, ``open``, ``high`` and ``low`` (the output of
    :class:`OHLCFeatureEngineer`).
    """

    def __init__(self, regressor=None, clip_to_range: bool = True):
        self.regressor = regressor
        self.clip_to_range = clip_to_range

    def _check_frame(self, X) -> pd.DataFrame:
        if isinstance(X, dict):
            X = pd.DataFrame(X)
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RatioCloseRegressor expects a pandas DataFrame.")
        needed = list(FEATURE_COLUMNS) + list(PRICE_COLUMNS)
        missing = [c for c in needed if c not in X.columns]
        if missing:
            raise ValueError(
                "RatioCloseRegressor expects the output of OHLCFeatureEngineer; "
                f"missing column(s): {missing}."
            )
        return X

    def fit(self, X, y):
        frame = self._check_frame(X)
        y = np.asarray(y, dtype=float).reshape(-1)
        if y.shape[0] != frame.shape[0]:
            raise ValueError("X and y have different numbers of rows.")
        open_price = frame["open"].to_numpy(dtype=float)
        if (open_price <= 0).any():
            raise ValueError("open prices must be strictly positive.")
        base = self.regressor if self.regressor is not None else Ridge(alpha=0.3)
        self.regressor_ = make_pipeline(StandardScaler(), clone(base))
        self.regressor_.fit(frame[list(FEATURE_COLUMNS)], y / open_price)
        self.n_features_in_ = frame.shape[1]
        return self

    def predict(self, X):
        if not hasattr(self, "regressor_"):
            raise RuntimeError("RatioCloseRegressor is not fitted yet; call fit() first.")
        frame = self._check_frame(X)
        ratio = np.asarray(self.regressor_.predict(frame[list(FEATURE_COLUMNS)]), dtype=float)
        price = ratio * frame["open"].to_numpy(dtype=float)
        if self.clip_to_range:
            price = np.clip(price, frame["low"].to_numpy(dtype=float), frame["high"].to_numpy(dtype=float))
        return price

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(FEATURE_COLUMNS), dtype=object)


def build_pipeline(regressor=None, clip_to_range: bool = True):
    """Return the full OHLC -> Close pipeline.

    Example
    -------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> pipe = build_pipeline(RandomForestRegressor(n_estimators=300, random_state=42))
    """
    if regressor is None:
        regressor = Ridge(alpha=0.3)
    return Pipeline(
        steps=[
            ("features", OHLCFeatureEngineer()),
            ("model", RatioCloseRegressor(regressor=regressor, clip_to_range=clip_to_range)),
        ]
    )


def predict_close(model, open_price: float, high_price: float, low_price: float) -> float:
    """Predict the month-end close for a single month.

    Parameters
    ----------
    model : fitted pipeline (or any object with ``predict`` on an OHLC frame)
    open_price, high_price, low_price : float
        The month's opening, high and low prices in rupees.

    Returns
    -------
    float
        Predicted closing price in rupees.
    """
    frame = pd.DataFrame(
        {"Open": [float(open_price)], "High": [float(high_price)], "Low": [float(low_price)]}
    )
    return float(np.asarray(model.predict(validate_ohlc(frame))).reshape(-1)[0])


def predict_frame(model, ohlc: pd.DataFrame) -> pd.DataFrame:
    """Predict closes for a frame of Open/High/Low rows.

    Returns a copy of ``ohlc`` with a ``Predicted_Close`` column appended.
    """
    frame = validate_ohlc(ohlc)
    out = frame.copy()
    out["Predicted_Close"] = np.asarray(model.predict(frame), dtype=float)
    return out
