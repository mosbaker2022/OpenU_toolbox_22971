"""
MLOps Capstone Project - Linear Metaflow Flow

Linear flow: start -> load_data -> integrity_gate -> feature_engineering -> 
             load_champion -> model_gate -> retrain_step -> promotion_step -> end

All conditional logic is handled inside steps. Each step always calls self.next()
to the same next step (Metaflow requirement - no conditional branching).

Usage:
    python flow_linear.py run --reference-path <path> --batch-path <path>
    python flow_linear.py resume <step_name>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from metaflow import FlowSpec, Parameter, step

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models.signature import infer_signature

from config import (
    DEFAULT_TRACKING_URI,
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MODEL_NAME,
    MODEL_DEFAULTS,
    PERFORMANCE_THRESHOLDS,
)
from data_utils import load_taxi_data, get_batch_id, cast_ints_to_float, resolve_input_path
from feature_engineering import make_tip_frame, get_feature_spec, align_feature_frame
from integrity_checks import run_integrity_checks
from model_utils import (
    build_model,
    evaluate_model,
    compute_baseline_rmse,
    decide_retrain,
    decide_promotion,
    ensure_registered_model,
    get_champion_model,
    promote_to_champion,
    create_decision_json,
)


def init_mlflow(tracking_uri: str, experiment_name: str) -> MlflowClient:
    """Initialize MLflow tracking and return client."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return MlflowClient(tracking_uri=tracking_uri)


class GreenTaxiTipFlow(FlowSpec):
    """
    Green Taxi Tip Prediction - MLOps Capstone Flow (Linear).
    
    All steps execute in sequence. Conditional logic is inside steps.
    Steps that don't apply (e.g., retrain when not needed) become no-ops.
    """
    
    reference_path = Parameter("reference-path", help="Path to reference data", required=True)
    batch_path = Parameter("batch-path", help="Path to batch data", required=True)
    model_name = Parameter("model-name", default=DEFAULT_MODEL_NAME)
    tracking_uri = Parameter("tracking-uri", default=DEFAULT_TRACKING_URI)
    experiment_name = Parameter("experiment-name", default=DEFAULT_EXPERIMENT_NAME)
    model_type = Parameter("model-type", default="decision_tree")
    min_improvement = Parameter("min-improvement", default=PERFORMANCE_THRESHOLDS["min_improvement_for_promotion"])

    @step
    def start(self):
        """Initialize MLflow and prepare metadata."""
        print(f"=== Start ===")
        print(f"Reference: {self.reference_path}")
        print(f"Batch: {self.batch_path}")
        
        self.client = init_mlflow(self.tracking_uri, self.experiment_name)
        ensure_registered_model(self.client, self.model_name)
        
        self.batch_id = get_batch_id(self.batch_path)
        self.ref_id = get_batch_id(self.reference_path)
        
        # Flow control flags
        self.flow_aborted = False
        self.abort_reason = ""
        self.final_action = ""
        self.final_reason = ""
        
        self.next(self.load_data)

    @step
    def load_data(self):
        """Load reference and batch datasets."""
        print(f"=== Load Data ===")
        
        if self.flow_aborted:
            print("Flow aborted - skipping")
            self.next(self.end)
            return
        
        ref_path = resolve_input_path(self.reference_path)
        batch_path = resolve_input_path(self.batch_path)
        
        self.ref_df = load_taxi_data(ref_path)
        self.batch_df = load_taxi_data(batch_path)
        
        print(f"Reference: {len(self.ref_df)} rows")
        print(f"Batch: {len(self.batch_df)} rows")
        
        self.next(self.integrity_gate)

    @step
    def integrity_gate(self):
        """Run integrity checks (hard rules + NannyML)."""
        print(f"=== Integrity Gate ===")
        
        if self.flow_aborted:
            print("Flow aborted - skipping")
            self.next(self.feature_engineering)
            return
        
        self.integrity_result = run_integrity_checks(
            batch_df=self.batch_df,
            ref_df=self.ref_df,
        )
        
        self.integrity_passed = self.integrity_result.passed
        self.integrity_warnings = self.integrity_result.warnings
        self.integrity_metrics = self.integrity_result.metrics
        
        print(f"Hard failure: {self.integrity_result.hard_failure}")
        print(f"Warnings: {len(self.integrity_warnings)}")
        
        if self.integrity_result.hard_failure:
            print(f"HARD FAILURE: {self.integrity_result.hard_failure_reasons}")
            self._log_rejection()
            self.flow_aborted = True
            self.abort_reason = "integrity_hard_failure"
            self.final_action = "reject_batch"
            self.final_reason = "; ".join(self.integrity_result.hard_failure_reasons)
        
        self.next(self.feature_engineering)
    
    def _log_rejection(self):
        """Log batch rejection to MLflow."""
        with mlflow.start_run(run_name=f"reject_{self.batch_id}"):
            mlflow.set_tags({
                "pipeline_step": "reject_batch",
                "batch_id": self.batch_id,
                "action": "reject_batch",
            })
            for key, value in self.integrity_metrics.items():
                if isinstance(value, (int, float)) and not np.isnan(value):
                    mlflow.log_metric(f"integrity_{key}", value)
            for name, table in self.integrity_result.tables.items():
                mlflow.log_table(table, artifact_file=f"integrity/{name}.json")
            decision = create_decision_json(
                action="reject_batch",
                reason="; ".join(self.integrity_result.hard_failure_reasons),
                metrics=self.integrity_metrics,
            )
            mlflow.log_dict(decision, "decision.json")

    @step
    def feature_engineering(self):
        """Build model-ready features."""
        print(f"=== Feature Engineering ===")
        
        # DEMO: Set FAIL_FEATURE_ENG=1 to simulate failure
        import os
        if os.environ.get("FAIL_FEATURE_ENG") == "1":
            raise RuntimeError("SIMULATED FAILURE in feature_engineering! Unset FAIL_FEATURE_ENG to fix.")
        
        if self.flow_aborted:
            print("Flow aborted - skipping")
            self.next(self.load_champion)
            return
        
        self.X_ref, self.y_ref, self.feature_cols = make_tip_frame(self.ref_df, credit_card_only=True)
        self.X_ref = cast_ints_to_float(self.X_ref)
        
        self.X_batch, self.y_batch, _ = make_tip_frame(self.batch_df, credit_card_only=True)
        self.X_batch = cast_ints_to_float(self.X_batch)
        self.X_batch = align_feature_frame(self.X_batch, self.feature_cols)
        
        self.feature_spec = get_feature_spec(self.X_ref)
        
        print(f"Reference: {self.X_ref.shape}, Batch: {self.X_batch.shape}")
        
        self.next(self.load_champion)

    @step
    def load_champion(self):
        """Load champion model or bootstrap if none exists."""
        print(f"=== Load Champion ===")
        
        if self.flow_aborted:
            print("Flow aborted - skipping")
            self.next(self.model_gate)
            return
        
        self.client = init_mlflow(self.tracking_uri, self.experiment_name)
        champion_uri, champion_version = get_champion_model(self.client, self.model_name)
        
        if champion_uri is None:
            print("No champion - bootstrapping")
            self._bootstrap_champion()
            self.flow_aborted = True
            self.abort_reason = "bootstrap_complete"
        else:
            print(f"Champion: {champion_uri} (v{champion_version})")
            self.champion_uri = champion_uri
            self.champion_version = champion_version
        
        self.next(self.model_gate)
    
    def _bootstrap_champion(self):
        """Train and register initial champion."""
        self.client = init_mlflow(self.tracking_uri, self.experiment_name)
        
        with mlflow.start_run(run_name=f"bootstrap_{self.ref_id}"):
            mlflow.set_tags({
                "pipeline_step": "bootstrap",
                "batch_id": self.batch_id,
                "ref_id": self.ref_id,
            })
            mlflow.log_params({
                "model_type": self.model_type,
                "max_depth": MODEL_DEFAULTS["max_depth"],
                "min_samples_leaf": MODEL_DEFAULTS["min_samples_leaf"],
            })
            mlflow.log_dict({"feature_cols": self.feature_cols}, "feature_cols.json")
            
            model = build_model(model_type=self.model_type)
            model.fit(self.X_ref, self.y_ref)
            
            eval_result = evaluate_model(model, self.X_ref, self.y_ref)
            mlflow.log_metrics(eval_result.metrics)
            
            sig = infer_signature(self.X_ref, model.predict(self.X_ref))
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                registered_model_name=self.model_name,
                input_example=self.X_ref.head(5),
                signature=sig,
                await_registration_for=300,
            )
            
            version = str(model_info.registered_model_version)
            self.client.set_registered_model_alias(self.model_name, "champion", version)
            self.client.set_model_version_tag(self.model_name, version, "role", "champion")
            self.client.set_model_version_tag(self.model_name, version, "promotion_reason", "bootstrap")
            
            decision = create_decision_json(
                action="bootstrap_champion",
                reason="Initial champion trained",
                metrics=eval_result.metrics,
            )
            mlflow.log_dict(decision, "decision.json")
            
            self.champion_uri = f"models:/{self.model_name}@champion"
            self.champion_version = version
            self.final_action = "bootstrap_champion"
            self.final_reason = f"Initial champion v{version} trained"
            print(f"Bootstrap complete: v{version}")

    @step
    def model_gate(self):
        """Evaluate champion and decide on retraining."""
        print(f"=== Model Gate ===")
        
        if self.flow_aborted:
            print(f"Flow ended early: {self.abort_reason}")
            self.retrain_needed = False
            self.next(self.retrain_step)
            return
        
        self.client = init_mlflow(self.tracking_uri, self.experiment_name)
        
        with mlflow.start_run(run_name=f"evaluate_{self.batch_id}"):
            mlflow.set_tags({
                "pipeline_step": "evaluate",
                "batch_id": self.batch_id,
                "champion_version": self.champion_version,
            })
            
            for key, value in self.integrity_metrics.items():
                if isinstance(value, (int, float)) and not np.isnan(value):
                    mlflow.log_metric(f"integrity_{key}", value)
            
            champion_model = mlflow.pyfunc.load_model(self.champion_uri)
            y_pred = champion_model.predict(self.X_batch)
            
            self.rmse_champion = float(np.sqrt(np.mean((self.y_batch - y_pred) ** 2)))
            self.rmse_baseline = compute_baseline_rmse(self.X_ref, self.y_ref, self.X_batch, self.y_batch)
            self.rmse_increase_pct = (self.rmse_champion - self.rmse_baseline) / self.rmse_baseline if self.rmse_baseline > 0 else 0.0
            
            mlflow.log_metrics({
                "rmse_champion": self.rmse_champion,
                "rmse_baseline": self.rmse_baseline,
                "rmse_increase_pct": self.rmse_increase_pct,
            })
            
            retrain_decision = decide_retrain(
                rmse_champion=self.rmse_champion,
                rmse_baseline=self.rmse_baseline,
                integrity_warnings=self.integrity_warnings,
            )
            
            self.retrain_needed = retrain_decision.retrain_needed
            self.retrain_reason = retrain_decision.reason
            
            mlflow.set_tags({
                "retrain_recommended": str(self.retrain_needed).lower(),
                "retrain_reason": self.retrain_reason,
            })
            
            decision = create_decision_json(
                action="evaluate",
                reason=self.retrain_reason,
                metrics={
                    "rmse_champion": self.rmse_champion,
                    "rmse_baseline": self.rmse_baseline,
                },
            )
            mlflow.log_dict(decision, "decision.json")
            
            print(f"Champion RMSE: {self.rmse_champion:.4f}")
            print(f"Retrain needed: {self.retrain_needed}")
        
        if not self.retrain_needed:
            self.final_action = "no_action"
            self.final_reason = self.retrain_reason
        
        self.next(self.retrain_step)

    @step
    def retrain_step(self):
        """Train candidate model (if needed)."""
        print(f"=== Retrain Step ===")
        
        if self.flow_aborted or not self.retrain_needed:
            print("Retrain not needed - skipping")
            self.promote_needed = False
            self.next(self.promotion_step)
            return
        
        self.client = init_mlflow(self.tracking_uri, self.experiment_name)
        
        with mlflow.start_run(run_name=f"retrain_{self.batch_id}"):
            mlflow.set_tags({
                "pipeline_step": "retrain",
                "batch_id": self.batch_id,
            })
            mlflow.log_params({
                "model_type": self.model_type,
                "training_data": f"{self.ref_id},{self.batch_id}",
            })
            mlflow.log_dict({"feature_cols": self.feature_cols}, "feature_cols.json")
            
            X_train = pd.concat([self.X_ref, self.X_batch], ignore_index=True)
            y_train = np.concatenate([self.y_ref, self.y_batch])
            
            self.candidate_model = build_model(model_type=self.model_type)
            self.candidate_model.fit(X_train, y_train)
            
            y_pred = self.candidate_model.predict(self.X_batch)
            self.rmse_candidate = float(np.sqrt(np.mean((self.y_batch - y_pred) ** 2)))
            
            y_pred_ref = self.candidate_model.predict(self.X_ref)
            self.rmse_candidate_ref = float(np.sqrt(np.mean((self.y_ref - y_pred_ref) ** 2)))
            
            champion_model = mlflow.pyfunc.load_model(self.champion_uri)
            y_pred_champ_ref = champion_model.predict(self.X_ref)
            self.rmse_champion_ref = float(np.sqrt(np.mean((self.y_ref - y_pred_champ_ref) ** 2)))
            
            mlflow.log_metrics({
                "rmse_candidate": self.rmse_candidate,
                "rmse_candidate_reference": self.rmse_candidate_ref,
                "rmse_champion": self.rmse_champion,
                "rmse_champion_reference": self.rmse_champion_ref,
            })
            
            sig = infer_signature(X_train, self.candidate_model.predict(X_train))
            model_info = mlflow.sklearn.log_model(
                sk_model=self.candidate_model,
                name="model",
                registered_model_name=self.model_name,
                input_example=X_train.head(5),
                signature=sig,
                await_registration_for=300,
            )
            
            self.candidate_version = str(model_info.registered_model_version)
            self.client.set_model_version_tag(self.model_name, self.candidate_version, "role", "candidate")
            
            print(f"Candidate RMSE: {self.rmse_candidate:.4f} (champion: {self.rmse_champion:.4f})")
        
        # Decide promotion
        self.promotion_decision = decide_promotion(
            rmse_candidate=self.rmse_candidate,
            rmse_champion=self.rmse_champion,
            rmse_reference=self.rmse_candidate_ref,
            rmse_champion_reference=self.rmse_champion_ref,
            integrity_hard_failure=not self.integrity_passed,
            integrity_warnings=self.integrity_warnings,
            min_improvement=self.min_improvement,
        )
        self.promote_needed = self.promotion_decision.promote
        self.promotion_reason = self.promotion_decision.reason
        
        self.next(self.promotion_step)

    @step
    def promotion_step(self):
        """Promote candidate to champion (if approved)."""
        print(f"=== Promotion Step ===")
        
        if self.flow_aborted or not getattr(self, 'retrain_needed', False):
            print("No promotion needed")
            self.next(self.end)
            return
        
        self.client = init_mlflow(self.tracking_uri, self.experiment_name)
        
        with mlflow.start_run(run_name=f"promote_decision_{self.batch_id}"):
            mlflow.set_tags({
                "pipeline_step": "promote_decision",
                "batch_id": self.batch_id,
                "candidate_version": self.candidate_version,
                "champion_version": self.champion_version,
            })
            
            mlflow.log_metrics(self.promotion_decision.metrics)
            mlflow.set_tags({
                "promotion_recommended": str(self.promote_needed).lower(),
                "promotion_reason": self.promotion_reason,
            })
            
            decision = create_decision_json(
                action="promote" if self.promote_needed else "reject_candidate",
                reason=self.promotion_reason,
                metrics=self.promotion_decision.metrics,
                criteria=self.promotion_decision.criteria_met,
            )
            mlflow.log_dict(decision, "decision.json")
        
        if self.promote_needed:
            promote_to_champion(
                client=self.client,
                model_name=self.model_name,
                new_version=self.candidate_version,
                old_version=self.champion_version,
                promotion_reason=self.promotion_reason,
            )
            self.client.set_model_version_tag(self.model_name, self.candidate_version, "validation_status", "approved")
            self.final_action = "promote_champion"
            self.final_reason = self.promotion_reason
            self.new_champion_version = self.candidate_version
            print(f"Promoted v{self.candidate_version} to champion")
        else:
            self.client.set_model_version_tag(self.model_name, self.candidate_version, "validation_status", "rejected")
            self.final_action = "reject_candidate"
            self.final_reason = self.promotion_reason
            print(f"Candidate v{self.candidate_version} rejected")
        
        self.next(self.end)

    @step
    def end(self):
        """Final summary."""
        print(f"\n{'='*50}")
        print(f"=== FLOW COMPLETE ===")
        print(f"Action: {self.final_action}")
        print(f"Reason: {self.final_reason}")
        if hasattr(self, 'new_champion_version'):
            print(f"New Champion: v{self.new_champion_version}")
        print(f"{'='*50}\n")


if __name__ == "__main__":
    GreenTaxiTipFlow()
