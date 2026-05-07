"""
Integrity checks module for the MLOps Capstone Project.

Implements two-layer integrity gate:
- Layer 1: Hard rules (fail-fast) - schema, required columns, impossible values
- Layer 2: NannyML checks (soft gate) - missingness spikes, unseen categoricals, drift
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import nannyml as nml
    NANNYML_AVAILABLE = True
except ImportError:
    NANNYML_AVAILABLE = False

from config import (
    EXPECTED_SCHEMA,
    REQUIRED_COLUMNS,
    RANGE_SPECS,
    DOMAIN_SPECS,
    RAW_DATETIME_COLS,
    HARD_FAILURE_THRESHOLDS,
    SOFT_WARNING_THRESHOLDS,
)


@dataclass
class IntegrityResult:
    """Result of integrity checks."""
    passed: bool
    hard_failure: bool
    hard_failure_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    nannyml_results: Dict[str, Any] = field(default_factory=dict)


def _expected_family(exp: str) -> str:
    """Map expected dtype string to a dtype family."""
    exp = str(exp).strip().lower()
    if exp.startswith("datetime64"):
        return "datetime"
    if exp in {"object", "string"}:
        return "string"
    if exp.startswith("int") or exp.startswith("float") or exp in {"number", "numeric"}:
        return "numeric"
    if exp in {"bool", "boolean"}:
        return "bool"
    if exp in {"category"}:
        return "category"
    return "exact"


def _family_ok(actual_dtype: Any, expected: str) -> bool:
    """Check if actual dtype matches expected dtype family."""
    t = pd.api.types
    fam = _expected_family(expected)
    if fam == "datetime":
        return t.is_datetime64_any_dtype(actual_dtype)
    if fam == "numeric":
        return t.is_numeric_dtype(actual_dtype)
    if fam == "string":
        return t.is_object_dtype(actual_dtype) or t.is_string_dtype(actual_dtype) or t.is_categorical_dtype(actual_dtype)
    if fam == "bool":
        return t.is_bool_dtype(actual_dtype)
    if fam == "category":
        return t.is_categorical_dtype(actual_dtype)
    return str(actual_dtype) == str(expected)


def check_hard_rules(df: pd.DataFrame) -> Tuple[bool, List[str], Dict[str, float], Dict[str, pd.DataFrame]]:
    """
    Layer 1: Hard rules that cause immediate batch rejection.
    
    Returns:
        (passed, failure_reasons, metrics, tables)
    """
    failure_reasons = []
    metrics = {}
    tables = {}
    
    # Check required columns
    present_cols = set(df.columns)
    missing_required = [c for c in REQUIRED_COLUMNS if c not in present_cols]
    metrics["missing_required_cols"] = float(len(missing_required))
    
    if missing_required:
        failure_reasons.append(f"Missing required columns: {missing_required}")
        tables["missing_required"] = pd.DataFrame({"column": missing_required})
    
    # Check datetime validity
    if all(c in df.columns for c in RAW_DATETIME_COLS):
        pickup = pd.to_datetime(df["lpep_pickup_datetime"], errors="coerce")
        dropoff = pd.to_datetime(df["lpep_dropoff_datetime"], errors="coerce")
        
        # Check for invalid datetimes
        invalid_pickup = pickup.isna().sum()
        invalid_dropoff = dropoff.isna().sum()
        metrics["invalid_pickup_datetime_count"] = float(invalid_pickup)
        metrics["invalid_dropoff_datetime_count"] = float(invalid_dropoff)
        
        # Check for negative duration (dropoff before pickup)
        dur = (dropoff - pickup).dt.total_seconds() / 60.0
        neg_dur_frac = float((dur < 0).mean()) if len(dur) else 0.0
        metrics["negative_duration_frac"] = neg_dur_frac
        
        if neg_dur_frac > HARD_FAILURE_THRESHOLDS["max_negative_duration_frac"]:
            failure_reasons.append(
                f"Too many negative durations: {neg_dur_frac:.2%} > {HARD_FAILURE_THRESHOLDS['max_negative_duration_frac']:.2%}"
            )
    
    # Check for negative trip distance
    if "trip_distance" in df.columns:
        neg_dist = pd.to_numeric(df["trip_distance"], errors="coerce")
        neg_dist_frac = float((neg_dist < 0).mean()) if len(neg_dist.dropna()) else 0.0
        metrics["negative_distance_frac"] = neg_dist_frac
        
        if neg_dist_frac > HARD_FAILURE_THRESHOLDS["max_negative_distance_frac"]:
            failure_reasons.append(
                f"Too many negative distances: {neg_dist_frac:.2%} > {HARD_FAILURE_THRESHOLDS['max_negative_distance_frac']:.2%}"
            )
    
    # Check target column exists and has valid values
    if "tip_amount" not in df.columns:
        failure_reasons.append("Target column 'tip_amount' is missing")
    elif df["tip_amount"].isna().all():
        failure_reasons.append("Target column 'tip_amount' has all missing values")
    
    passed = len(failure_reasons) == 0
    return passed, failure_reasons, metrics, tables


def check_schema(df: pd.DataFrame) -> Tuple[Dict[str, float], Dict[str, pd.DataFrame]]:
    """
    Check schema conformance (presence and dtype).
    """
    metrics = {}
    tables = {}
    
    present_cols = set(df.columns)
    expected_cols = set(EXPECTED_SCHEMA.keys())
    
    missing = sorted(expected_cols - present_cols)
    extra = sorted(present_cols - expected_cols)
    
    dtype_rows = []
    bad_family = 0
    bad_exact = 0
    
    for col, exp_dtype in EXPECTED_SCHEMA.items():
        if col not in df.columns:
            continue
        actual_dtype = df[col].dtype
        actual_str = str(actual_dtype)
        
        family_ok = _family_ok(actual_dtype, exp_dtype)
        exact_ok = (actual_str == str(exp_dtype))
        
        if not family_ok:
            bad_family += 1
        if not exact_ok:
            bad_exact += 1
        
        dtype_rows.append({
            "column": col,
            "expected_dtype": str(exp_dtype),
            "actual_dtype": actual_str,
            "family_ok": bool(family_ok),
            "exact_match": bool(exact_ok),
        })
    
    tables["schema_presence"] = pd.DataFrame({"column": missing})
    tables["schema_extra_columns"] = pd.DataFrame({"column": extra})
    tables["schema_dtypes"] = pd.DataFrame(dtype_rows)
    
    metrics["schema_missing_cols"] = float(len(missing))
    metrics["schema_extra_cols"] = float(len(extra))
    metrics["schema_bad_family_dtypes"] = float(bad_family)
    metrics["schema_bad_exact_dtypes"] = float(bad_exact)
    
    return metrics, tables


def check_missingness(df: pd.DataFrame) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Check missingness statistics for all columns.
    """
    metrics = {}
    
    if df.shape[1] == 0:
        return metrics, pd.DataFrame(columns=["column", "dtype", "missing_frac", "missing_count", "n_unique"])
    
    miss = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).to_numpy(),
        "missing_frac": df.isna().mean().to_numpy(),
        "missing_count": df.isna().sum().to_numpy(),
        "n_unique": df.nunique(dropna=False).to_numpy(),
    }).sort_values("missing_frac", ascending=False, kind="stable")
    
    metrics["missing_frac_mean"] = float(np.nanmean(df.isna().mean().to_numpy()))
    metrics["missing_frac_max"] = float(np.nanmax(df.isna().mean().to_numpy()))
    
    return metrics, miss


def check_ranges(df: pd.DataFrame) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Check value ranges for numeric columns.
    """
    metrics = {}
    rows = []
    
    for col, lo, hi in RANGE_SPECS:
        if col not in df.columns:
            continue
        
        x = pd.to_numeric(df[col], errors="coerce")
        valid = x.dropna()
        
        if valid.empty:
            rows.append({"column": col, "lo": lo, "hi": hi, "bad_frac": 1.0, "min": np.nan, "max": np.nan})
            continue
        
        bad = pd.Series(False, index=valid.index)
        if lo is not None:
            bad |= valid < lo
        if hi is not None:
            bad |= valid > hi
        
        rows.append({
            "column": col,
            "lo": lo,
            "hi": hi,
            "bad_frac": float(bad.mean()),
            "min": float(valid.min()),
            "max": float(valid.max()),
        })
    
    if rows:
        rng = pd.DataFrame(rows).sort_values("bad_frac", ascending=False)
        metrics["range_worst_bad_frac"] = float(rng["bad_frac"].max())
        metrics["range_any_bad_cols"] = float((rng["bad_frac"] > 0).sum())
    else:
        rng = pd.DataFrame(columns=["column", "lo", "hi", "bad_frac", "min", "max"])
    
    return metrics, rng


def check_domains(df: pd.DataFrame) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Check domain validity for categorical columns.
    """
    metrics = {}
    rows = []
    
    for col, allowed in DOMAIN_SPECS.items():
        if col not in df.columns:
            continue
        
        s = df[col]
        allowed_set = set(allowed)
        bad = ~s.isna() & ~s.isin(allowed_set)
        
        rows.append({
            "column": col,
            "bad_frac": float(bad.mean()) if len(s) else 0.0,
            "bad_count": int(bad.sum()) if len(s) else 0,
            "n_unique": int(s.nunique(dropna=True)) if len(s) else 0,
        })
    
    if rows:
        dom = pd.DataFrame(rows).sort_values("bad_frac", ascending=False)
        metrics["domain_worst_bad_frac"] = float(dom["bad_frac"].max())
        metrics["domain_any_bad_cols"] = float((dom["bad_count"] > 0).sum())
    else:
        dom = pd.DataFrame(columns=["column", "bad_frac", "bad_count", "n_unique"])
    
    return metrics, dom


def run_nannyml_checks(
    ref_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, float], Dict[str, Any]]:
    """
    Layer 2: NannyML-based soft checks for data quality.
    
    Returns:
        (warnings, metrics, nannyml_results)
    """
    warnings = []
    metrics = {}
    results = {}
    
    if not NANNYML_AVAILABLE:
        warnings.append("NannyML not available - skipping NannyML checks")
        return warnings, metrics, results
    
    # Determine columns to check
    if feature_cols is None:
        # Use numeric columns that exist in both dataframes
        ref_numeric = ref_df.select_dtypes(include=["number"]).columns.tolist()
        batch_numeric = batch_df.select_dtypes(include=["number"]).columns.tolist()
        feature_cols = [c for c in ref_numeric if c in batch_numeric]
    
    if not feature_cols:
        warnings.append("No common numeric columns for NannyML checks")
        return warnings, metrics, results
    
    try:
        # Univariate drift detection using NannyML
        ref_data = ref_df[feature_cols].copy()
        batch_data = batch_df[feature_cols].copy()
        
        # Add partition column for NannyML
        ref_data["partition"] = "reference"
        batch_data["partition"] = "analysis"
        
        combined = pd.concat([ref_data, batch_data], ignore_index=True)
        
        # Use NannyML's univariate drift calculator
        calc = nml.UnivariateDriftCalculator(
            column_names=feature_cols,
            treat_as_categorical=[],
            chunk_size=len(batch_data),
        )
        
        calc.fit(ref_data.drop(columns=["partition"]))
        drift_results = calc.calculate(batch_data.drop(columns=["partition"]))
        
        results["univariate_drift"] = drift_results
        
        # Extract drift metrics
        drift_df = drift_results.to_df()
        if not drift_df.empty:
            # Check for significant drift
            for col in feature_cols:
                col_drift = drift_df[drift_df["column_name"] == col]
                if not col_drift.empty and "alert" in col_drift.columns:
                    if col_drift["alert"].any():
                        warnings.append(f"Significant drift detected in column: {col}")
            
            metrics["nannyml_drift_alerts"] = float(drift_df["alert"].sum() if "alert" in drift_df.columns else 0)
    
    except Exception as e:
        warnings.append(f"NannyML drift check failed: {str(e)}")
    
    # Check missingness spike
    try:
        ref_missing = ref_df[feature_cols].isna().mean()
        batch_missing = batch_df[feature_cols].isna().mean()
        
        missing_increase = batch_missing - ref_missing
        max_increase = missing_increase.max()
        metrics["max_missingness_increase"] = float(max_increase)
        
        if max_increase > SOFT_WARNING_THRESHOLDS["missingness_spike_threshold"]:
            spike_cols = missing_increase[missing_increase > SOFT_WARNING_THRESHOLDS["missingness_spike_threshold"]].index.tolist()
            warnings.append(f"Missingness spike detected in columns: {spike_cols}")
    
    except Exception as e:
        warnings.append(f"Missingness spike check failed: {str(e)}")
    
    # Check for unseen categorical values
    try:
        cat_cols = [c for c in DOMAIN_SPECS.keys() if c in ref_df.columns and c in batch_df.columns]
        for col in cat_cols:
            ref_values = set(ref_df[col].dropna().unique())
            batch_values = set(batch_df[col].dropna().unique())
            unseen = batch_values - ref_values
            
            if unseen:
                unseen_frac = len(batch_df[batch_df[col].isin(unseen)]) / len(batch_df)
                metrics[f"unseen_{col}_frac"] = float(unseen_frac)
                
                if unseen_frac > SOFT_WARNING_THRESHOLDS["unseen_categorical_threshold"]:
                    warnings.append(f"Unseen values in {col}: {unseen} ({unseen_frac:.2%} of batch)")
    
    except Exception as e:
        warnings.append(f"Unseen categorical check failed: {str(e)}")
    
    return warnings, metrics, results


def run_integrity_checks(
    batch_df: pd.DataFrame,
    ref_df: Optional[pd.DataFrame] = None,
    feature_cols: Optional[List[str]] = None,
) -> IntegrityResult:
    """
    Run full integrity check pipeline (hard rules + NannyML soft checks).
    
    Args:
        batch_df: The batch data to check
        ref_df: Reference data for comparison (optional, needed for NannyML checks)
        feature_cols: Feature columns for NannyML checks (optional)
    
    Returns:
        IntegrityResult with all check results
    """
    all_metrics = {}
    all_tables = {}
    all_warnings = []
    
    # Layer 1: Hard rules
    hard_passed, hard_reasons, hard_metrics, hard_tables = check_hard_rules(batch_df)
    all_metrics.update(hard_metrics)
    all_tables.update(hard_tables)
    
    # Schema checks
    schema_metrics, schema_tables = check_schema(batch_df)
    all_metrics.update(schema_metrics)
    all_tables.update(schema_tables)
    
    # Missingness checks
    miss_metrics, miss_table = check_missingness(batch_df)
    all_metrics.update(miss_metrics)
    all_tables["missingness"] = miss_table
    
    # Range checks
    range_metrics, range_table = check_ranges(batch_df)
    all_metrics.update(range_metrics)
    all_tables["range_checks"] = range_table
    
    # Domain checks
    domain_metrics, domain_table = check_domains(batch_df)
    all_metrics.update(domain_metrics)
    all_tables["domain_checks"] = domain_table
    
    # Layer 2: NannyML checks (only if reference data provided)
    nannyml_results = {}
    if ref_df is not None:
        nannyml_warnings, nannyml_metrics, nannyml_results = run_nannyml_checks(
            ref_df, batch_df, feature_cols
        )
        all_warnings.extend(nannyml_warnings)
        all_metrics.update(nannyml_metrics)
    
    return IntegrityResult(
        passed=hard_passed,
        hard_failure=not hard_passed,
        hard_failure_reasons=hard_reasons,
        warnings=all_warnings,
        metrics=all_metrics,
        tables=all_tables,
        nannyml_results=nannyml_results,
    )
