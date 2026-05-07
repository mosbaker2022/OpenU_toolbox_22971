"""
Batch Inference Script for MLOps Capstone Project.

Runs batch inference on new data using the champion model and logs predictions to MLflow.

Usage:
    python batch_inference.py --data-path <path_to_parquet> [--output-path predictions.parquet]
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

import mlflow
from mlflow import MlflowClient

from config import (
    DEFAULT_TRACKING_URI,
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MODEL_NAME,
)
from data_utils import load_taxi_data, get_batch_id, cast_ints_to_float, resolve_input_path
from feature_engineering import make_tip_frame, align_feature_frame
from model_utils import get_champion_model, load_model_feature_cols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch inference with champion model")
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to input data parquet file",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Path to save predictions (default: predictions_<batch_id>.parquet)",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=DEFAULT_TRACKING_URI,
        help="MLflow tracking URI",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=DEFAULT_EXPERIMENT_NAME,
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Registered model name",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    # Initialize MLflow
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    
    # Resolve data path
    data_path = resolve_input_path(args.data_path)
    batch_id = get_batch_id(data_path)
    
    print(f"=== Batch Inference ===")
    print(f"Data: {data_path}")
    print(f"Batch ID: {batch_id}")
    
    # Get champion model
    champion_uri, champion_version = get_champion_model(client, args.model_name)
    
    if champion_uri is None:
        print("ERROR: No champion model found. Run the flow first to train a model.")
        sys.exit(1)
    
    print(f"Champion: {champion_uri} (v{champion_version})")
    
    # Load data
    df_raw = load_taxi_data(data_path)
    print(f"Loaded {len(df_raw)} rows")
    
    # Feature engineering
    X, y, feature_cols = make_tip_frame(df_raw, credit_card_only=True)
    X = cast_ints_to_float(X)
    
    # Try to get feature columns from champion's training run
    try:
        model_version_info = client.get_model_version_by_alias(args.model_name, "champion")
        run_id = model_version_info.run_id
        champion_feature_cols = load_model_feature_cols(client, run_id)
        if champion_feature_cols:
            X = align_feature_frame(X, champion_feature_cols)
            print(f"Aligned features to champion's schema ({len(champion_feature_cols)} features)")
    except Exception as e:
        print(f"Warning: Could not load champion feature columns: {e}")
    
    print(f"Features: {X.shape}")
    
    # Start MLflow run for inference
    with mlflow.start_run(run_name=f"inference_{batch_id}"):
        mlflow.set_tags({
            "pipeline_step": "inference",
            "batch_id": batch_id,
            "champion_version": champion_version,
        })
        
        mlflow.log_params({
            "data_path": str(data_path),
            "model_name": args.model_name,
            "champion_version": champion_version,
            "n_samples": len(X),
        })
        
        # Load model and predict
        model = mlflow.pyfunc.load_model(champion_uri)
        predictions = model.predict(X)
        
        # Create predictions DataFrame
        predictions_df = pd.DataFrame({
            "prediction": predictions,
            "actual": y,
        })
        
        # Add original index for joining back
        predictions_df.index = X.index
        
        # Compute metrics if actuals are available
        if not np.all(np.isnan(y)):
            rmse = float(np.sqrt(np.mean((y - predictions) ** 2)))
            mae = float(np.mean(np.abs(y - predictions)))
            
            mlflow.log_metrics({
                "rmse": rmse,
                "mae": mae,
                "n_predictions": len(predictions),
            })
            
            print(f"RMSE: {rmse:.4f}")
            print(f"MAE: {mae:.4f}")
        
        # Save predictions
        output_path = args.output_path or f"predictions_{batch_id}.parquet"
        predictions_df.to_parquet(output_path)
        print(f"Saved predictions to: {output_path}")
        
        # Log predictions as artifact
        mlflow.log_artifact(output_path, artifact_path="predictions")
        
        # Also log as table for UI viewing
        mlflow.log_table(predictions_df.head(1000), artifact_file="predictions_sample.json")
        
        print(f"\n=== Inference Complete ===")
        print(f"Predictions logged to MLflow run")


if __name__ == "__main__":
    main()
