"""
Feature engineering module for the MLOps Capstone Project.

Provides consistent feature transformations for training, evaluation, and inference.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import RAW_DATETIME_COLS


def add_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar features and duration from pickup/dropoff timestamps.
    
    Features added:
    - {prefix}_year, {prefix}_month, {prefix}_weekday, {prefix}_hour for each datetime column
    - duration_min: trip duration in minutes
    """
    out = df.copy()
    
    for c in RAW_DATETIME_COLS:
        if c not in out.columns:
            continue
        dt = pd.to_datetime(out[c], errors="coerce")
        prefix = c.replace("_datetime", "")
        out[f"{prefix}_year"] = dt.dt.year.astype("Int64")
        out[f"{prefix}_month"] = dt.dt.month.astype("Int64")
        out[f"{prefix}_weekday"] = dt.dt.dayofweek.astype("Int64")
        out[f"{prefix}_hour"] = dt.dt.hour.astype("Int64")

    # Compute trip duration
    if all(c in out.columns for c in RAW_DATETIME_COLS):
        dur = (out["lpep_dropoff_datetime"] - out["lpep_pickup_datetime"]).dt.total_seconds() / 60.0
        out["duration_min"] = dur

    return out


def apply_log_transform(df: pd.DataFrame, columns: List[str], epsilon: float = 1e-6) -> pd.DataFrame:
    """
    Apply log1p transform to heavy-tailed numeric columns.
    """
    out = df.copy()
    for col in columns:
        if col in out.columns:
            # Clip negative values to 0 before log transform
            out[f"{col}_log"] = np.log1p(np.maximum(out[col].fillna(0), 0) + epsilon)
    return out


def clip_outliers(df: pd.DataFrame, columns: List[str], lower_q: float = 0.001, upper_q: float = 0.999) -> pd.DataFrame:
    """
    Clip outliers in specified columns to quantile bounds.
    """
    out = df.copy()
    for col in columns:
        if col in out.columns:
            lower = out[col].quantile(lower_q)
            upper = out[col].quantile(upper_q)
            out[col] = out[col].clip(lower=lower, upper=upper)
    return out


def make_tip_frame(
    df_raw: pd.DataFrame,
    *,
    credit_card_only: bool = True,
    apply_log: bool = True,
    clip: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """
    Build model-ready features for tip prediction.
    
    Returns:
        (X, y, feature_cols): Feature DataFrame, target array, and list of feature column names.
    """
    df = add_datetime_features(df_raw)

    # Filter to credit card payments only (tips are typically only recorded for CC)
    if credit_card_only and "payment_type" in df.columns:
        df = df[df["payment_type"] == 1].copy()

    if "tip_amount" not in df.columns:
        raise ValueError("Expected column 'tip_amount'.")

    # Extract target
    y = (
        pd.to_numeric(df["tip_amount"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )

    # Select numeric features, drop leakage columns
    num = df.select_dtypes(include=["number"]).copy()
    leakage_cols = ["tip_amount", "total_amount"]
    X = num.drop(columns=[c for c in leakage_cols if c in num.columns], errors="ignore")

    # Apply log transform to heavy-tailed columns
    if apply_log:
        log_cols = ["trip_distance", "fare_amount"]
        X = apply_log_transform(X, log_cols)

    # Clip outliers
    if clip:
        clip_cols = ["trip_distance", "fare_amount", "duration_min"]
        clip_cols = [c for c in clip_cols if c in X.columns]
        X = clip_outliers(X, clip_cols)

    feature_cols = list(X.columns)
    return X, y, feature_cols


def get_feature_spec(X: pd.DataFrame) -> Dict[str, str]:
    """
    Get feature specification (column names and dtypes) for logging.
    """
    return {col: str(dtype) for col, dtype in X.dtypes.items()}


def align_feature_frame(X: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """
    Select and order columns to match training-time feature order.
    """
    missing = [c for c in feature_cols if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return X.loc[:, feature_cols].copy()


def load_feature_cols_from_artifact(artifact_path: str) -> Optional[List[str]]:
    """
    Load feature column order from a JSON artifact file.
    """
    try:
        with open(artifact_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None

    cols = payload.get("feature_cols")
    if not isinstance(cols, list) or not cols:
        return None

    return [str(c) for c in cols]


def save_feature_cols(feature_cols: List[str], path: Path) -> None:
    """
    Save feature column order to a JSON file.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"feature_cols": feature_cols}, f, indent=2)
