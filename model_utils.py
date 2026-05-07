"""
Model training, evaluation, and registry utilities for the MLOps Capstone Project.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models.signature import infer_signature

from config import (
    DEFAULT_MODEL_NAME,
    MODEL_DEFAULTS,
    PERFORMANCE_THRESHOLDS,
)


@dataclass
class EvaluationResult:
    """Result of model evaluation."""
    rmse: float
    mae: float
    r2: float
    metrics: Dict[str, float] = field(default_factory=dict)
    predictions: Optional[np.ndarray] = None


@dataclass
class RetrainDecision:
    """Decision about whether to retrain."""
    retrain_needed: bool
    reason: str
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class PromotionDecision:
    """Decision about whether to promote a candidate model."""
    promote: bool
    reason: str
    criteria_met: Dict[str, bool] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)


def build_model(
    model_type: str = "decision_tree",
    random_state: int = MODEL_DEFAULTS["random_state"],
    max_depth: int = MODEL_DEFAULTS["max_depth"],
    min_samples_leaf: int = MODEL_DEFAULTS["min_samples_leaf"],
) -> Pipeline:
    """
    Build a model pipeline with imputation and the specified regressor.
    """
    if model_type == "decision_tree":
        regressor = DecisionTreeRegressor(
            random_state=random_state,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
        )
    elif model_type == "gradient_boosting":
        regressor = GradientBoostingRegressor(
            random_state=random_state,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_estimators=100,
        )
    elif model_type == "random_forest":
        regressor = RandomForestRegressor(
            random_state=random_state,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_estimators=100,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", regressor),
    ])


def evaluate_model(
    model: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    return_predictions: bool = False,
) -> EvaluationResult:
    """
    Evaluate a model on given data.
    """
    predictions = model.predict(X)
    
    rmse = float(np.sqrt(mean_squared_error(y, predictions)))
    mae = float(mean_absolute_error(y, predictions))
    r2 = float(r2_score(y, predictions))
    
    metrics = {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }
    
    return EvaluationResult(
        rmse=rmse,
        mae=mae,
        r2=r2,
        metrics=metrics,
        predictions=predictions if return_predictions else None,
    )


def compute_baseline_rmse(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
) -> float:
    """
    Compute baseline RMSE using mean prediction.
    """
    mean_pred = np.full_like(y_eval, y_train.mean())
    return float(np.sqrt(mean_squared_error(y_eval, mean_pred)))


def decide_retrain(
    rmse_champion: float,
    rmse_baseline: float,
    integrity_warnings: List[str],
) -> RetrainDecision:
    """
    Decide whether retraining is needed based on performance degradation.
    """
    metrics = {
        "rmse_champion": rmse_champion,
        "rmse_baseline": rmse_baseline,
    }
    
    # Calculate RMSE increase percentage vs baseline
    if rmse_baseline > 0:
        rmse_increase_pct = (rmse_champion - rmse_baseline) / rmse_baseline
        metrics["rmse_increase_pct"] = rmse_increase_pct
    else:
        rmse_increase_pct = 0.0
    
    # Decision logic
    threshold = PERFORMANCE_THRESHOLDS["rmse_increase_threshold"]
    
    if rmse_increase_pct > threshold:
        return RetrainDecision(
            retrain_needed=True,
            reason=f"RMSE increased by {rmse_increase_pct:.2%} (threshold: {threshold:.2%})",
            metrics=metrics,
        )
    
    # Also consider retraining if there are integrity warnings
    if len(integrity_warnings) > 2:
        return RetrainDecision(
            retrain_needed=True,
            reason=f"Multiple integrity warnings ({len(integrity_warnings)}) suggest data distribution shift",
            metrics=metrics,
        )
    
    return RetrainDecision(
        retrain_needed=False,
        reason=f"RMSE increase {rmse_increase_pct:.2%} within threshold {threshold:.2%}",
        metrics=metrics,
    )


def decide_promotion(
    rmse_candidate: float,
    rmse_champion: float,
    rmse_reference: Optional[float] = None,
    rmse_champion_reference: Optional[float] = None,
    integrity_hard_failure: bool = False,
    integrity_warnings: Optional[List[str]] = None,
    min_improvement: float = PERFORMANCE_THRESHOLDS["min_improvement_for_promotion"],
) -> PromotionDecision:
    """
    Decide whether to promote a candidate model to champion.
    
    Criteria:
    P1: Evaluation metrics exist (checked by caller)
    P2: Candidate beats champion by min_improvement
    P3: Stability check - no regression on reference slice
    P4: No hard integrity failures
    """
    criteria_met = {}
    metrics = {
        "rmse_candidate": rmse_candidate,
        "rmse_champion": rmse_champion,
        "min_improvement": min_improvement,
    }
    
    # P4: Integrity sanity
    criteria_met["P4_no_hard_failure"] = not integrity_hard_failure
    if integrity_hard_failure:
        return PromotionDecision(
            promote=False,
            reason="Hard integrity failure blocks promotion",
            criteria_met=criteria_met,
            metrics=metrics,
        )
    
    # P2: Candidate beats champion meaningfully
    improvement = (rmse_champion - rmse_candidate) / rmse_champion if rmse_champion > 0 else 0.0
    metrics["improvement_pct"] = improvement
    criteria_met["P2_beats_champion"] = improvement >= min_improvement
    
    if not criteria_met["P2_beats_champion"]:
        return PromotionDecision(
            promote=False,
            reason=f"Candidate improvement {improvement:.2%} < required {min_improvement:.2%}",
            criteria_met=criteria_met,
            metrics=metrics,
        )
    
    # P3: Stability check (if reference metrics provided)
    if rmse_reference is not None and rmse_champion_reference is not None:
        regression_threshold = PERFORMANCE_THRESHOLDS["reference_regression_threshold"]
        reference_regression = (rmse_reference - rmse_champion_reference) / rmse_champion_reference if rmse_champion_reference > 0 else 0.0
        metrics["reference_regression_pct"] = reference_regression
        criteria_met["P3_no_reference_regression"] = reference_regression <= regression_threshold
        
        if not criteria_met["P3_no_reference_regression"]:
            return PromotionDecision(
                promote=False,
                reason=f"Candidate regresses on reference by {reference_regression:.2%} > {regression_threshold:.2%}",
                criteria_met=criteria_met,
                metrics=metrics,
            )
    else:
        criteria_met["P3_no_reference_regression"] = True  # Skip if not provided
    
    # P1: Evaluation is valid (implicitly true if we got here)
    criteria_met["P1_valid_evaluation"] = True
    
    return PromotionDecision(
        promote=True,
        reason=f"Candidate improves RMSE by {improvement:.2%} and passes all gates",
        criteria_met=criteria_met,
        metrics=metrics,
    )


def ensure_registered_model(client: MlflowClient, model_name: str) -> None:
    """
    Ensure a registered model exists, creating it if necessary.
    """
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name)


def get_champion_model(
    client: MlflowClient,
    model_name: str = DEFAULT_MODEL_NAME,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Get the champion model URI and version.
    
    Returns:
        (model_uri, version) or (None, None) if no champion exists
    """
    try:
        model_version = client.get_model_version_by_alias(model_name, "champion")
        model_uri = f"models:/{model_name}@champion"
        return model_uri, model_version.version
    except Exception:
        return None, None


def register_model(
    client: MlflowClient,
    model_info: Any,
    model_name: str,
    role: str,
    tags: Dict[str, str],
) -> str:
    """
    Register a model version and set tags.
    
    Returns:
        The model version number
    """
    version = model_info.registered_model_version
    
    # Set version tags
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, str(value))
    
    client.set_model_version_tag(model_name, version, "role", role)
    client.set_model_version_tag(model_name, version, "registered_at", datetime.utcnow().isoformat())
    
    return version


def promote_to_champion(
    client: MlflowClient,
    model_name: str,
    new_version: str,
    old_version: Optional[str],
    promotion_reason: str,
) -> None:
    """
    Promote a model version to champion, updating tags appropriately.
    """
    now = datetime.utcnow().isoformat()
    
    # Update old champion tags
    if old_version:
        client.set_model_version_tag(model_name, old_version, "role", "previous_champion")
        client.set_model_version_tag(model_name, old_version, "demoted_at", now)
    
    # Set new champion alias and tags
    client.set_registered_model_alias(model_name, "champion", new_version)
    client.set_model_version_tag(model_name, new_version, "role", "champion")
    client.set_model_version_tag(model_name, new_version, "promoted_at", now)
    client.set_model_version_tag(model_name, new_version, "promotion_reason", promotion_reason)


def create_decision_json(
    action: str,
    reason: str,
    metrics: Dict[str, Any],
    criteria: Optional[Dict[str, bool]] = None,
    additional_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Create a decision.json structure for logging.
    """
    decision = {
        "action": action,
        "reason": reason,
        "timestamp": datetime.utcnow().isoformat(),
        "metrics": metrics,
    }
    
    if criteria:
        decision["criteria"] = criteria
    
    if additional_info:
        decision["additional_info"] = additional_info
    
    return decision


def load_model_feature_cols(
    client: MlflowClient,
    run_id: str,
    artifact_path: str = "feature_cols.json",
) -> Optional[List[str]]:
    """
    Load feature columns from a run's artifact.
    """
    try:
        local_path = mlflow.artifacts.download_artifacts(
            run_id=run_id,
            artifact_path=artifact_path,
        )
        with open(local_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        
        cols = payload.get("feature_cols")
        if isinstance(cols, list) and cols:
            return [str(c) for c in cols]
    except Exception:
        pass
    
    return None
