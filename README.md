# MLOps Capstone Project: Green Taxi Tip Prediction

A manual monitoring and retraining workflow for NYC Green Taxi tip prediction using **Metaflow**, **NannyML**, and **MLflow**.

## Overview

This project implements a complete MLOps pipeline:

```
new batch → integrity gate → feature engineering → performance gate → retrain? → promote? → redeploy
```

### Key Features

- **Two-layer integrity gate**: Hard rules (fail-fast) + NannyML soft checks (warnings)
- **Automatic retraining decisions**: Based on performance degradation thresholds
- **Champion/Candidate model promotion**: With stability checks and minimum improvement requirements
- **Full audit trail**: All decisions logged to MLflow with `decision.json` artifacts
- **Resumable workflow**: Metaflow enables resuming from failed steps

## Project Structure

```
8_mlops_capstone_project/
├── flow.py                 # Main Metaflow flow (all steps)
├── config.py               # Configuration constants and thresholds
├── data_utils.py           # Data loading utilities
├── feature_engineering.py  # Feature transformations
├── integrity_checks.py     # Hard rules + NannyML checks
├── model_utils.py          # Training, evaluation, registry utilities
├── batch_inference.py      # Batch inference script
├── corrupt_data.py         # Data corruption for demos
├── requirements.txt        # Python dependencies
├── design_doc.md           # Original design document
└── README.md               # This file
```

## Setup

### 1. Environment Setup

```bash
# Create conda environment (recommended)
conda create -n mlops-capstone python=3.10
conda activate mlops-capstone

# Install dependencies
pip install -r requirements.txt
```

### 2. Start MLflow Server

```bash
# With SQLite backend (supports full MLflow UI functionality)
mlflow ui --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db &
```

The `&` runs it in the background. Access the UI at: http://localhost:5000

**Note**: Use `sqlite:///mlflow.db` backend for full Overview tab functionality in MLflow UI.

### 3. Download Data

Download NYC Green Taxi data from [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page):

```bash
# Example: Download 2020 data
mkdir -p TLC_data
cd TLC_data
curl -O https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2020-01.parquet
curl -O https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2020-04.parquet
curl -O https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2020-08.parquet
```

## Usage

### Run the Flow

**On Windows**, use `flow_simple.py` (Metaflow has limited Windows support due to `fcntl` dependency):

```bash
# Basic run (bootstrap if no champion exists)
python flow_simple.py \
    --reference-path TLC_data/green_tripdata_2020-01.parquet \
    --batch-path TLC_data/green_tripdata_2020-04.parquet

# With custom parameters
python flow_simple.py \
    --reference-path TLC_data/green_tripdata_2020-01.parquet \
    --batch-path TLC_data/green_tripdata_2020-04.parquet \
    --model-name green_taxi_tip_model \
    --min-improvement 0.01 \
    --model-type decision_tree
```

**On Linux/macOS**, you can use the original Metaflow-based `flow.py`:

```bash
python flow.py run \
    --reference-path TLC_data/green_tripdata_2020-01.parquet \
    --batch-path TLC_data/green_tripdata_2020-04.parquet
```

### Resume from Failed Step

```bash
# Windows (flow_simple.py)
python flow_simple.py --resume --step retrain

# Linux/macOS (flow.py with Metaflow)
python flow.py resume retrain
```

### Batch Inference

```bash
# Run inference on new data
python batch_inference.py \
    --data-path TLC_data/green_tripdata_2020-08.parquet \
    --output-path predictions.parquet
```

### Create Corrupted Data (for demos)

```bash
# Create data with integrity issues
python corrupt_data.py \
    --input TLC_data/green_tripdata_2020-04.parquet \
    --output TLC_data/corrupted_2020-04.parquet \
    --severity medium
```

## MLflow UI

Access the MLflow UI at: **http://localhost:5000**

### Experiment Name
`8_green_taxi_capstone`

### What to Look For

1. **Runs by pipeline step**: Filter by tag `pipeline_step` (evaluate, retrain, promote_decision, etc.)
2. **Decision artifacts**: Each run logs a `decision.json` with action, reason, and metrics
3. **Integrity reports**: Tables under `integrity/` folder
4. **Model Registry**: Check `green_taxi_tip_model` for versions and `@champion` alias

### Key Metrics

- `rmse_champion`: Champion model RMSE on batch
- `rmse_baseline`: Mean prediction baseline RMSE
- `rmse_increase_pct`: Performance degradation percentage
- `rmse_candidate`: Candidate model RMSE (if retrained)
- `improvement_pct`: Candidate improvement over champion

### Key Tags

- `retrain_recommended`: Whether retraining was triggered
- `promotion_recommended`: Whether promotion was recommended
- `integrity_warn`: Whether integrity warnings were raised

## Demo Scenarios

### 1. Baseline Run (No Action)

Run with similar data where champion performs well:

```bash
python flow.py run \
    --reference-path TLC_data/green_tripdata_2020-01.parquet \
    --batch-path TLC_data/green_tripdata_2020-01.parquet
```

Expected: `retrain_recommended=false`, `promotion_recommended=false`

### 2. Retrain + Promotion Run

Run with data showing performance degradation:

```bash
python flow.py run \
    --reference-path TLC_data/green_tripdata_2020-01.parquet \
    --batch-path TLC_data/green_tripdata_2020-08.parquet
```

Expected: Retraining triggered, candidate evaluated, promotion if improvement sufficient

### 3. Failure + Resume Run

```bash
# First, modify retrain step to raise an exception (for demo)
# Then run:
python flow.py run \
    --reference-path TLC_data/green_tripdata_2020-01.parquet \
    --batch-path TLC_data/green_tripdata_2020-08.parquet

# After fixing the issue:
python flow.py resume retrain
```

## Configuration

Key thresholds in `config.py`:

```python
# Performance thresholds
PERFORMANCE_THRESHOLDS = {
    "rmse_increase_threshold": 0.10,      # 10% RMSE increase triggers retrain
    "min_improvement_for_promotion": 0.01, # 1% improvement required for promotion
    "reference_regression_threshold": 0.05 # 5% regression on reference blocks promotion
}

# Integrity thresholds
HARD_FAILURE_THRESHOLDS = {
    "max_missing_required_cols": 0,
    "max_negative_duration_frac": 0.05,
    "max_negative_distance_frac": 0.05,
}
```

## Flow Steps

| Step | Description |
|------|-------------|
| `start` | Initialize MLflow, prepare metadata |
| `load_data` | Load reference and batch datasets |
| `integrity_gate` | Run hard rules + NannyML checks |
| `reject_batch` | Handle hard integrity failures |
| `feature_engineering` | Build model-ready features |
| `load_champion` | Load champion model or trigger bootstrap |
| `bootstrap_champion` | Train initial model if no champion exists |
| `model_gate` | Evaluate champion, decide on retraining |
| `no_action` | No retraining needed path |
| `retrain` | Train candidate model |
| `candidate_gate` | Evaluate candidate for promotion |
| `promote_champion` | Promote candidate to champion |
| `reject_candidate` | Reject candidate, keep current champion |
| `end` | Final summary |

## Promotion Criteria

A candidate is promoted only if ALL criteria are met:

1. **P1**: Evaluation metrics exist (valid evaluation)
2. **P2**: Candidate beats champion by `min_improvement` (default 1%)
3. **P3**: Candidate doesn't regress on reference slice by more than 5%
4. **P4**: No hard integrity failures

## Troubleshooting

### MLflow Connection Issues

```bash
# Ensure MLflow server is running
mlflow server --host 127.0.0.1 --port 5000

# Check tracking URI
echo $MLFLOW_TRACKING_URI
```

### Metaflow Issues

```bash
# Check Metaflow configuration
python -c "from metaflow import current; print('Metaflow OK')"

# List runs
python flow.py show
```

### NannyML Not Available

NannyML is optional. If not installed, soft checks will be skipped with a warning.

```bash
pip install nannyml
```
