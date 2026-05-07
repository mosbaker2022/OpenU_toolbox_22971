"""
Configuration constants for the MLOps Capstone Project.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent

# MLflow settings
# SQLite-based tracking (supports full MLflow UI functionality)
# Using absolute path to ensure consistency
DEFAULT_TRACKING_URI = "sqlite:////workspaces/repo/MLOps/8_mlops_capstone_project/mlflow.db"
DEFAULT_EXPERIMENT_NAME = "8_green_taxi_capstone"
DEFAULT_MODEL_NAME = "green_taxi_tip_model"

# Expected schema for raw TLC Green Taxi data
EXPECTED_SCHEMA: Dict[str, str] = {
    "ehail_fee": "object",
    "RatecodeID": "float64",
    "store_and_fwd_flag": "object",
    "trip_type": "float64",
    "payment_type": "float64",
    "passenger_count": "float64",
    "congestion_surcharge": "float64",
    "DOLocationID": "int64",
    "PULocationID": "int64",
    "lpep_pickup_datetime": "datetime64[us]",
    "lpep_dropoff_datetime": "datetime64[us]",
    "VendorID": "int64",
    "extra": "float64",
    "fare_amount": "float64",
    "trip_distance": "float64",
    "tolls_amount": "float64",
    "tip_amount": "float64",
    "mta_tax": "float64",
    "total_amount": "float64",
    "improvement_surcharge": "float64",
}

# Required columns (hard failure if missing)
REQUIRED_COLUMNS = [
    "lpep_pickup_datetime",
    "lpep_dropoff_datetime",
    "trip_distance",
    "fare_amount",
    "tip_amount",
    "PULocationID",
    "DOLocationID",
    "payment_type",
]

# Range specifications for validation: (column, min, max)
RANGE_SPECS: List[Tuple[str, Optional[float], Optional[float]]] = [
    ("trip_distance", 0.0, 200.0),
    ("fare_amount", 0.0, 500.0),
    ("tip_amount", 0.0, 200.0),
    ("tolls_amount", 0.0, 200.0),
    ("total_amount", 0.0, 1000.0),
    ("passenger_count", 0.0, 10.0),
    ("duration_min", 0.0, 360.0),
]

# Domain specifications for categorical validation
DOMAIN_SPECS: Dict[str, List] = {
    "store_and_fwd_flag": ["Y", "N"],
    "payment_type": [1, 2, 3, 4, 5, 6],
    "trip_type": [1, 2],
    "RatecodeID": [1, 2, 3, 4, 5, 6],
}

# Datetime columns
RAW_DATETIME_COLS = ["lpep_pickup_datetime", "lpep_dropoff_datetime"]

# Integrity thresholds
HARD_FAILURE_THRESHOLDS = {
    "max_missing_required_cols": 0,  # Any missing required column is a hard failure
    "max_negative_duration_frac": 0.05,  # More than 5% negative durations is a hard failure
    "max_negative_distance_frac": 0.05,  # More than 5% negative distances is a hard failure
}

SOFT_WARNING_THRESHOLDS = {
    "missingness_spike_threshold": 0.10,  # 10% more missingness than reference
    "unseen_categorical_threshold": 0.05,  # 5% unseen categorical values
}

# Performance thresholds
PERFORMANCE_THRESHOLDS = {
    "rmse_increase_threshold": 0.10,  # 10% RMSE increase triggers retrain
    "min_improvement_for_promotion": 0.02,  # 2% improvement required for promotion
    "reference_regression_threshold": 0.05,  # 5% regression on reference blocks promotion
}

# Model training defaults
MODEL_DEFAULTS = {
    "max_depth": 8,
    "min_samples_leaf": 200,
    "random_state": 42,
    "val_size": 0.2,
}
