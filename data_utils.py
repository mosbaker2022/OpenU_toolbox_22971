"""
Data loading and utility functions for the MLOps Capstone Project.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

from config import PROJECT_DIR, RAW_DATETIME_COLS


def resolve_input_path(path: Union[Path, str], *, anchor_dir: Path = PROJECT_DIR) -> Path:
    """
    Resolve a user-supplied path against the cwd first, then the project folder.
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p.resolve()

    cwd_candidate = p.resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    return (anchor_dir / p).resolve()


def load_taxi_data(path: Union[Path, str]) -> pd.DataFrame:
    """
    Load TLC-like data from a given path (parquet preferred), normalizing datetime columns.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")

    suf = path.suffix.lower()
    if suf == ".parquet":
        try:
            df = pd.read_parquet(path)
        except ImportError as e:
            raise ImportError(
                "Parquet support missing. Install 'pyarrow' (recommended) or 'fastparquet'. "
                "Example: conda install -c conda-forge pyarrow"
            ) from e
    elif suf == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix} (expected .parquet or .csv)")

    # Normalize datetime columns
    for c in RAW_DATETIME_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    return df


def get_batch_id(path: Union[Path, str]) -> str:
    """Extract a batch identifier from the file path (typically the stem)."""
    return Path(path).stem


def cast_ints_to_float(X: pd.DataFrame) -> pd.DataFrame:
    """
    Convert integer columns to float64 to avoid MLflow/SHAP issues with pandas nullable Int64.
    """
    X = X.copy()
    int_cols = [c for c in X.columns if pd.api.types.is_integer_dtype(X[c])]
    if int_cols:
        X[int_cols] = X[int_cols].astype("float64")
    return X
