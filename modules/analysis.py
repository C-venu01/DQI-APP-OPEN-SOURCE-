"""
Phase 1 - Multi-Dimensional Data Quality Analysis Module
Implements: Completeness, Accuracy, Consistency, Uniqueness,
            Class Balance, Label Quality
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

USE_CASE_CONFIG: Dict[str, Dict[str, Any]] = {
    "Fraud Detection": {
        "target_names": [
            "fraud", "is_fraud", "fraud_flag", "fraud_label", "fraudulent",
            "chargeback", "is_chargeback", "suspicious", "transaction_status",
            "target", "label", "class", "status", "outcome",
        ],
        "feature_keywords": [
            "amount", "transaction", "merchant", "device", "customer",
            "card", "channel", "location", "time", "timestamp", "velocity",
            "country", "ip", "payment", "region",
        ],
        "description": (
            "Fraud mode prioritizes transaction behavior, merchant/device signals, "
            "and fraud-oriented target detection."
        ),
    },
    "Credit Risk Detection": {
        "target_names": [
            "default", "loan_status", "credit_risk", "risk", "bad_loan",
            "delinquent", "late_payment", "repayment_status", "status",
            "outcome", "target", "label", "class",
        ],
        "feature_keywords": [
            "income", "credit", "loan", "debt", "score", "limit", "utilization",
            "balance", "age", "employment", "tenure", "emi", "repayment",
            "interest", "dti", "region",
        ],
        "description": (
            "Credit risk mode prioritizes borrower capacity, credit profile, "
            "loan exposure, and repayment-related target detection."
        ),
    },
}


def _status(score_pct: float) -> str:
    if score_pct >= 80:
        return "Excellent"
    if score_pct >= 60:
        return "Good"
    return "Poor"


_NON_TARGET_TOKENS = {
    "id", "sex", "gender", "married", "marital", "education", "age",
    "zip", "zipcode", "postal", "year", "month", "day", "hour",
    "minute", "second", "timestamp", "time", "date",
}


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _normalized_map(columns: pd.Index) -> Dict[str, str]:
    return {str(col).strip().lower(): str(col) for col in columns}


def _infer_binary_candidate(df: pd.DataFrame, priority: List[str]) -> Optional[str]:
    norm_cols = [(idx, str(col), _normalize_name(str(col))) for idx, col in enumerate(df.columns)]
    norm_priority = [_normalize_name(name) for name in priority]

    # Pass 1: Exact normalized match (e.g., "Fraud_Label" -> "fraud_label")
    for pname in norm_priority:
        exact_matches = [
            (idx, col, int(df[col].dropna().nunique()))
            for idx, col, ncol in norm_cols
            if ncol == pname
        ]
        if exact_matches:
            valid = [m for m in exact_matches if 2 <= m[2] <= 15]
            chosen = valid if valid else exact_matches
            return min(chosen, key=lambda item: (item[2], -item[0]))[1]

    # Pass 2: Token-boundary match (e.g., "default" -> "default.payment.next.month")
    for pname in norm_priority:
        pattern = re.compile(rf"(?:^|_){re.escape(pname)}(?:_|$)")
        token_matches = [
            (idx, col, int(df[col].dropna().nunique()))
            for idx, col, ncol in norm_cols
            if pattern.search(ncol)
        ]
        valid = [m for m in token_matches if 2 <= m[2] <= 15]
        if valid:
            return min(valid, key=lambda item: (item[2], -item[0]))[1]

    # Pass 3: Cardinality fallback (prefer non-demographic binary/low-card columns near the end)
    candidates: List[tuple[int, str, int, bool]] = []
    for idx, col, ncol in norm_cols:
        n_unique = int(df[col].dropna().nunique())
        if 2 <= n_unique <= 15:
            tokens = set(ncol.split("_"))
            is_meta = bool(tokens & _NON_TARGET_TOKENS)
            candidates.append((idx, col, n_unique, is_meta))

    if not candidates:
        return None

    non_meta = [c for c in candidates if not c[3]]
    pool = non_meta if non_meta else candidates
    return min(pool, key=lambda item: (item[2], -item[0]))[1]


def build_use_case_context(
    df: pd.DataFrame,
    use_case: str,
    label_col: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = USE_CASE_CONFIG.get(use_case, USE_CASE_CONFIG["Fraud Detection"])

    if label_col and label_col in df.columns:
        preferred_label = str(label_col)
    else:
        preferred_label = _infer_binary_candidate(df, cfg["target_names"])

    domain_cols: List[str] = []
    for col in df.columns:
        col_name = str(col).lower()
        if any(keyword in col_name for keyword in cfg["feature_keywords"]):
            domain_cols.append(str(col))

    # Evaluate all columns in the uploaded dataset so anonymized (e.g., V1-V28)
    # or abbreviated (e.g., PAY_0, BILL_AMT1) features are never silently dropped.
    scoped_cols = df.columns.astype(str).tolist()
    scoped_df = df[scoped_cols].copy()
    excluded_cols: List[str] = []

    return {
        "use_case": use_case,
        "description": cfg["description"],
        "label_col": preferred_label,
        "scoped_columns": scoped_cols,
        "domain_columns": domain_cols,
        "excluded_columns": excluded_cols,
        "scoped_df": scoped_df,
        "scoped_numeric_cols": scoped_df.select_dtypes(include=[np.number]).columns.astype(str).tolist(),
    }


def analyze_completeness(df: pd.DataFrame) -> Dict[str, Any]:
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    total_missing = int(missing_count.sum())
    total_cells = df.shape[0] * df.shape[1]
    missing_rate = round(total_missing / total_cells * 100, 2) if total_cells else 0.0
    score = max(0.0, min(1.0, 1.0 - total_missing / total_cells)) if total_cells else 1.0

    detail = pd.DataFrame({
        "Column": df.columns.tolist(),
        "Data Type": [str(df[c].dtype) for c in df.columns],
        "Total Values": [len(df)] * len(df.columns),
        "Missing Count": missing_count.values.tolist(),
        "Missing %": missing_pct.values.tolist(),
        "Present Count": (len(df) - missing_count).values.tolist(),
        "Status": [
            "Complete" if m == 0 else f"{p:.1f}% Missing"
            for m, p in zip(missing_count.values, missing_pct.values)
        ],
    })

    return {
        "score": score,
        "score_pct": round(score * 100, 2),
        "status": _status(score * 100),
        "total_missing": total_missing,
        "total_cells": total_cells,
        "missing_rate": missing_rate,
        "columns_with_missing": int((missing_count > 0).sum()),
        "missing_per_col": missing_count.to_dict(),
        "detail": detail,
    }


def analyze_accuracy(df: pd.DataFrame, label_col: Optional[str] = None) -> Dict[str, Any]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.astype(str).tolist()
    if label_col and label_col in numeric_cols:
        numeric_cols.remove(label_col)

    if not numeric_cols:
        return {
            "score": 1.0,
            "score_pct": 100.0,
            "status": "Excellent",
            "total_outliers_zscore": 0,
            "total_outliers_iqr": 0,
            "total_numeric_cells": 0,
            "numeric_cols": [],
            "outlier_data": {},
            "detail": pd.DataFrame(),
        }

    rows, total_z, total_iqr, total_cells = [], 0, 0, 0
    outlier_data: Dict[str, Any] = {}

    for col in numeric_cols:
        series = df[col].dropna()
        n = len(series)
        if n < 4:
            continue

        total_cells += n
        z = np.abs(stats.zscore(series.values.astype(float)))
        z_mask = z > 3
        n_z = int(z_mask.sum())

        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_mask = (series < lo) | (series > hi)
        n_iqr = int(iqr_mask.sum())

        total_z += n_z
        total_iqr += n_iqr
        outlier_data[col] = {
            "values": series.values.astype(float),
            "z_outliers": series[z_mask].values.astype(float),
            "iqr_outliers": series[iqr_mask].values.astype(float),
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower": lo,
            "upper": hi,
        }
        rows.append({
            "Column": col,
            "Total Values": n,
            "Z-Score Outliers": n_z,
            "Z-Score %": round(n_z / n * 100, 2),
            "IQR Outliers": n_iqr,
            "IQR %": round(n_iqr / n * 100, 2),
            "Mean": round(float(series.mean()), 4),
            "Std Dev": round(float(series.std()), 4),
            "Q1": round(q1, 4),
            "Q3": round(q3, 4),
            "Min": round(float(series.min()), 4),
            "Max": round(float(series.max()), 4),
        })

    score = max(0.0, min(1.0, 1.0 - total_iqr / total_cells)) if total_cells else 1.0
    return {
        "score": score,
        "score_pct": round(score * 100, 2),
        "status": _status(score * 100),
        "total_outliers_zscore": total_z,
        "total_outliers_iqr": total_iqr,
        "total_numeric_cells": total_cells,
        "numeric_cols": numeric_cols,
        "outlier_data": outlier_data,
        "detail": pd.DataFrame(rows) if rows else pd.DataFrame(),
    }


def analyze_consistency(df: pd.DataFrame) -> Dict[str, Any]:
    rows, total_issues, total_checked = [], 0, 0

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        n_non_null = len(non_null)
        issues = 0
        issue_types: List[str] = []

        if series.dtype == object and n_non_null > 0:
            as_num = pd.to_numeric(non_null, errors="coerce")
            n_num_like = int(as_num.notna().sum())
            n_str_like = n_non_null - n_num_like
            if 0 < n_num_like < n_non_null and n_str_like > 0:
                mix = min(n_num_like, n_str_like)
                issues += mix
                issue_types.append(f"Mixed types ({n_num_like} num / {n_str_like} text)")

            ws = int(non_null.apply(lambda x: isinstance(x, str) and x != x.strip()).sum())
            if ws > 0:
                issues += ws
                issue_types.append(f"Whitespace padding ({ws})")

        elif str(series.dtype) in ("float64", "float32"):
            inf_count = int(np.isinf(non_null).sum())
            if inf_count:
                issues += inf_count
                issue_types.append(f"Inf values ({inf_count})")

        total_issues += issues
        total_checked += n_non_null
        cons_pct = round((1 - issues / n_non_null) * 100, 2) if n_non_null else 100.0
        rows.append({
            "Column": col,
            "Data Type": str(series.dtype),
            "Checked": n_non_null,
            "Issues": issues,
            "Issue Type": "; ".join(issue_types) if issue_types else "None",
            "Consistency %": cons_pct,
            "Status": "Consistent" if issues == 0 else f"{issues} Issues",
        })

    score = max(0.0, min(1.0, 1.0 - total_issues / total_checked)) if total_checked else 1.0
    return {
        "score": score,
        "score_pct": round(score * 100, 2),
        "status": _status(score * 100),
        "total_issues": total_issues,
        "columns_with_issues": sum(1 for r in rows if r["Issues"] > 0),
        "detail": pd.DataFrame(rows),
    }


def analyze_uniqueness(df: pd.DataFrame) -> Dict[str, Any]:
    n_rows = len(df)
    n_dups = int(df.duplicated().sum())
    score = max(0.0, min(1.0, 1.0 - n_dups / n_rows)) if n_rows else 1.0

    col_rows = []
    for col in df.columns:
        n_uniq = int(df[col].nunique())
        n_non_null = int(df[col].notna().sum())
        u_pct = round(n_uniq / n_non_null * 100, 2) if n_non_null else 0.0
        col_rows.append({
            "Column": col,
            "Unique Values": n_uniq,
            "Non-null": n_non_null,
            "Uniqueness %": u_pct,
            "Cardinality": "High" if u_pct > 80 else ("Medium" if u_pct > 20 else "Low"),
        })

    return {
        "score": score,
        "score_pct": round(score * 100, 2),
        "status": _status(score * 100),
        "total_rows": n_rows,
        "duplicate_rows": n_dups,
        "unique_rows": n_rows - n_dups,
        "duplicate_rate": round(n_dups / n_rows * 100, 2) if n_rows else 0.0,
        "detail": pd.DataFrame(col_rows),
    }


def analyze_class_balance(df: pd.DataFrame, label_col: Optional[str]) -> Dict[str, Any]:
    empty = {
        "score": 1.0,
        "score_pct": 100.0,
        "status": "Excellent",
        "label_col": None,
        "n_classes": 0,
        "imbalance_ratio": 1.0,
        "entropy_score": 1.0,
        "max_entropy": 1.0,
        "class_counts": pd.Series(dtype="int64"),
        "detail": pd.DataFrame(),
        "message": "No suitable target column detected for the selected use case",
    }
    if label_col is None or label_col not in df.columns:
        return empty

    counts = df[label_col].value_counts()
    n_classes = len(counts)
    if n_classes < 2:
        return {
            **empty,
            "label_col": label_col,
            "message": "Only one class found - balance N/A",
        }

    max_c, min_c = int(counts.max()), int(counts.min())
    imbalance_ratio = round(max_c / min_c, 2) if min_c > 0 else float("inf")

    probs = counts / counts.sum()
    max_ent = float(np.log2(n_classes))
    actual_ent = float(-np.sum(probs * np.log2(probs + 1e-10)))
    score = float(actual_ent / max_ent) if max_ent > 0 else 1.0
    score = max(0.0, min(1.0, score))

    class_df = pd.DataFrame({
        "Class": counts.index.astype(str).tolist(),
        "Count": counts.values.tolist(),
        "Percentage %": [round(v / counts.sum() * 100, 2) for v in counts.values],
        "Expected %": [round(100 / n_classes, 2)] * n_classes,
    })

    return {
        "score": score,
        "score_pct": round(score * 100, 2),
        "status": _status(score * 100),
        "label_col": label_col,
        "n_classes": n_classes,
        "imbalance_ratio": imbalance_ratio,
        "entropy_score": round(actual_ent, 4),
        "max_entropy": round(max_ent, 4),
        "class_counts": counts,
        "detail": class_df,
        "message": f"Target column detected for {label_col}",
    }


def analyze_label_quality(df: pd.DataFrame, label_col: Optional[str]) -> Dict[str, Any]:
    empty = {
        "score": 1.0,
        "score_pct": 100.0,
        "status": "Excellent",
        "label_col": None,
        "n_noisy_labels": 0,
        "noise_rate": 0.0,
        "n_missing_labels": 0,
        "n_classes": 0,
        "label_counts": pd.Series(dtype="int64"),
        "detail": pd.DataFrame(),
        "message": "No suitable label column detected for the selected use case",
    }
    if label_col is None or label_col not in df.columns:
        return empty

    feature_cols = df.select_dtypes(include=[np.number]).columns.astype(str).tolist()
    if label_col in feature_cols:
        feature_cols.remove(label_col)

    n_rows = len(df)
    noise_count = 0
    n_miss_labels = int(df[label_col].isnull().sum())

    if len(feature_cols) >= 2:
        try:
            tmp = df[feature_cols].copy()
            tmp["__label__"] = df[label_col].values
            tmp["__hash__"] = tmp[feature_cols].apply(
                lambda row: hash(tuple(row.dropna())),
                axis=1,
            )
            for _, grp in tmp.groupby("__hash__")["__label__"]:
                if grp.nunique() > 1:
                    noise_count += len(grp) - 1
        except Exception:
            noise_count = 0

    noise_rate = noise_count / n_rows if n_rows else 0.0
    score = max(0.0, min(1.0, 1.0 - noise_rate))

    label_counts = df[label_col].value_counts()
    label_df = pd.DataFrame({
        "Label": label_counts.index.astype(str).tolist(),
        "Count": label_counts.values.tolist(),
        "Percentage %": [round(v / label_counts.sum() * 100, 2) for v in label_counts.values],
    })

    return {
        "score": score,
        "score_pct": round(score * 100, 2),
        "status": _status(score * 100),
        "label_col": label_col,
        "n_noisy_labels": noise_count,
        "noise_rate": round(noise_rate * 100, 2),
        "n_missing_labels": n_miss_labels,
        "n_classes": int(df[label_col].nunique()),
        "label_counts": label_counts,
        "detail": label_df,
        "message": f"Label column detected for {label_col}",
    }



def run_full_analysis(
    df: pd.DataFrame,
    use_case: str = "Fraud Detection",
    label_col: Optional[str] = None,
) -> Dict[str, Any]:
    context = build_use_case_context(df, use_case, label_col=label_col)
    scoped_df = context["scoped_df"]
    label_col = context["label_col"]

    comp = analyze_completeness(scoped_df)
    acc = analyze_accuracy(scoped_df, label_col=label_col)
    cons = analyze_consistency(scoped_df)
    uniq = analyze_uniqueness(scoped_df)
    bal = analyze_class_balance(scoped_df, label_col=label_col)
    lq = analyze_label_quality(scoped_df, label_col=label_col)

    # ── Objective 2: Ensemble Reliability Classification ───────────────
    partial_results = {
        "completeness": comp, "accuracy": acc, "consistency": cons,
        "uniqueness": uniq, "class_balance": bal, "label_quality": lq,
    }
    try:
        from modules.ensemble_model import predict_reliability
        ensemble_result = predict_reliability(partial_results, use_case=use_case)
    except Exception as e:
        import traceback
        traceback.print_exc()
        ensemble_result = None

    # ── Objective 3: Predictive ML Performance Degradation ───────────────
    try:
        if ensemble_result:
            from modules.predictive_ml import estimate_degradation, simulate_degradation_curve
            # partial_results holds the dimension components nicely
            degradation_result = estimate_degradation(partial_results, ensemble_result["reliability_score"], use_case=use_case)
            if degradation_result:
                degradation_result["curve_data"] = simulate_degradation_curve(partial_results, ensemble_result["reliability_score"], use_case=use_case)
        else:
            degradation_result = None
    except Exception as e:
        import traceback
        traceback.print_exc()
        degradation_result = None

    return {
        "context": {
            "use_case": use_case,
            "label_col": label_col,
            "scoped_columns": context["scoped_columns"],
            "excluded_columns": context["excluded_columns"],
            "description": context["description"],
        },
        "completeness": comp,
        "accuracy": acc,
        "consistency": cons,
        "uniqueness": uniq,
        "class_balance": bal,
        "label_quality": lq,
        "ensemble_reliability": ensemble_result,
        "predictive_degradation": degradation_result,
    }
