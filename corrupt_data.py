"""
Data Corruption Utility for Demo Purposes.

Creates corrupted versions of data files to demonstrate integrity checks and retraining triggers.

Usage:
    python corrupt_data.py --input <path> --output <path> --severity <low|medium|high>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project directory to path
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from config import RAW_DATETIME_COLS
from data_utils import load_taxi_data, resolve_input_path


def corrupt_data(
    df: pd.DataFrame,
    *,
    seed: int = 42,
    severity: str = "medium",
) -> pd.DataFrame:
    """
    Inject controlled issues into data for demo purposes.
    
    Severity levels:
    - low: Minor missingness, some range violations
    - medium: More missingness, domain violations, datetime issues
    - high: Schema breaks (missing columns), severe issues
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    n = len(df)
    
    if n == 0:
        return df
    
    def pick(frac: float) -> np.ndarray:
        k = max(1, int(frac * n))
        return rng.choice(n, size=k, replace=False)
    
    # Severity-based fractions
    if severity == "low":
        miss_frac = 0.01
        range_frac = 0.005
        domain_frac = 0.0
        datetime_frac = 0.0
        drop_cols = False
    elif severity == "medium":
        miss_frac = 0.03
        range_frac = 0.01
        domain_frac = 0.01
        datetime_frac = 0.005
        drop_cols = False
    else:  # high
        miss_frac = 0.05
        range_frac = 0.02
        domain_frac = 0.02
        datetime_frac = 0.01
        drop_cols = True
    
    # Inject missingness
    miss_cols = ["trip_distance", "fare_amount", "payment_type", "tip_amount"]
    for col in [c for c in miss_cols if c in df.columns]:
        idx = pick(miss_frac)
        df.loc[df.index[idx], col] = np.nan
    
    # Range violations (negative trip distance)
    if "trip_distance" in df.columns and range_frac > 0:
        idx = pick(range_frac)
        td = pd.to_numeric(df.loc[df.index[idx], "trip_distance"], errors="coerce").fillna(1.0)
        df.loc[df.index[idx], "trip_distance"] = -np.abs(td)
    
    # Domain violations (invalid payment_type)
    if "payment_type" in df.columns and domain_frac > 0:
        idx = pick(domain_frac)
        df.loc[df.index[idx], "payment_type"] = 99
    
    # Datetime ordering bug (dropoff before pickup)
    if datetime_frac > 0 and all(c in df.columns for c in RAW_DATETIME_COLS):
        idx = pick(datetime_frac)
        df.loc[df.index[idx], "lpep_dropoff_datetime"] = (
            pd.to_datetime(df.loc[df.index[idx], "lpep_pickup_datetime"], errors="coerce")
            - pd.to_timedelta(5, unit="m")
        )
    
    # Schema break (drop column)
    if drop_cols:
        for col in ["fare_amount", "trip_distance", "PULocationID"]:
            if col in df.columns:
                df = df.drop(columns=[col])
                print(f"Dropped column: {col}")
                break
    
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create corrupted data for demo")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input data file",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output corrupted data file",
    )
    parser.add_argument(
        "--severity",
        type=str,
        choices=["low", "medium", "high"],
        default="medium",
        help="Corruption severity level",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    input_path = resolve_input_path(args.input)
    output_path = Path(args.output)
    
    print(f"=== Corrupt Data ===")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Severity: {args.severity}")
    print(f"Seed: {args.seed}")
    
    # Load data
    df = load_taxi_data(input_path)
    print(f"Loaded {len(df)} rows")
    
    # Corrupt data
    df_corrupted = corrupt_data(df, seed=args.seed, severity=args.severity)
    print(f"Corrupted {len(df_corrupted)} rows")
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_corrupted.to_parquet(output_path)
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
