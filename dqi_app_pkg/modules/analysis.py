"""
Phase 1 - Multi-Dimensional Data Quality Analysis Module
Implements: Completeness, Accuracy, Consistency, Uniqueness,
            Class Balance, Label Quality
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, Optional, List
import warnings
warnings.filterwarnings("ignore")


def detect_label_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristically detect the most likely label / target column."""
    priority_names = [
        "target", "label", "class", "y", "output", "result",
        "Target", "Label", "Class", "Y", "Output",
        "fraud", "default", "churn", "status", "outcome",
        "Fraud", "Default", "Churn", "Status", "Outcome",
    ]
    for name in priority_names:
        if name in df.columns:
            return name

    candidates: List[tuple] = []
    for col in df.columns:
        n = df[col].nunique()
        if 2 <= n <= 15:
            candidates.append((col, n))

    if candidates:
        return min(candidates, key=lambda x: x[1])[0]
    return None


def _status(score_pct: float) -> str:
    if score_pct >= 80:
        return "Excellent"
    elif score_pct >= 60:
        return "Good"
    return "Poor"


# 1. COMPLETENESS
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
        "score": score, "score_pct": round(score * 100, 2),
        "status": _status(score * 100),
        "total_missing": total_missing, "total_cells": total_cells,
        "missing_rate": missing_rate,
        "columns_with_missing": int((missing_count > 0).sum()),
        "missing_per_col": missing_count.to_dict(), "detail": detail,
    }


# 2. ACCURACY (Z-Score + IQR)
def analyze_accuracy(df: pd.DataFrame) -> Dict[str, Any]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        return {
            "score": 1.0, "score_pct": 100.0, "status": "Excellent",
            "total_outliers_zscore": 0, "total_outliers_iqr": 0,
            "total_numeric_cells": 0,
            "numeric_cols": [], "outlier_data": {}, "detail": pd.DataFrame(),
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
            "Q1": q1, "Q3": q3, "IQR": iqr, "lower": lo, "upper": hi,
        }

        rows.append({
            "Column": col, "Total Values": n,
            "Z-Score Outliers": n_z, "Z-Score %": round(n_z / n * 100, 2),
            "IQR Outliers": n_iqr, "IQR %": round(n_iqr / n * 100, 2),
            "Mean": round(float(series.mean()), 4),
            "Std Dev": round(float(series.std()), 4),
            "Q1": round(q1, 4), "Q3": round(q3, 4),
            "Min": round(float(series.min()), 4),
            "Max": round(float(series.max()), 4),
        })

    score = max(0.0, min(1.0, 1.0 - total_iqr / total_cells)) if total_cells else 1.0

    return {
        "score": score, "score_pct": round(score * 100, 2),
        "status": _status(score * 100),
        "total_outliers_zscore": total_z, "total_outliers_iqr": total_iqr,
        "total_numeric_cells": total_cells, "numeric_cols": numeric_cols,
        "outlier_data": outlier_data,
        "detail": pd.DataFrame(rows) if rows else pd.DataFrame(),
    }


# 3. CONSISTENCY
def analyze_consistency(df: pd.DataFrame) -> Dict[str, Any]:
    rows, total_issues, total_checked = [], 0, 0

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        n_non_null = len(non_null)
        issues = 0
        issue_types = []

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

        elif series.dtype in (float, "float64", "float32"):
            inf_count = int(np.isinf(non_null).sum())
            if inf_count:
                issues += inf_count
                issue_types.append(f"Inf values ({inf_count})")

        total_issues += issues
        total_checked += n_non_null
        cons_pct = round((1 - issues / n_non_null) * 100, 2) if n_non_null else 100.0

        rows.append({
            "Column": col, "Data Type": str(series.dtype),
            "Checked": n_non_null, "Issues": issues,
            "Issue Type": "; ".join(issue_types) if issue_types else "None",
            "Consistency %": cons_pct,
            "Status": "Consistent" if issues == 0 else f"{issues} Issues",
        })

    score = max(0.0, min(1.0, 1.0 - total_issues / total_checked)) if total_checked else 1.0

    return {
        "score": score, "score_pct": round(score * 100, 2),
        "status": _status(score * 100), "total_issues": total_issues,
        "columns_with_issues": sum(1 for r in rows if r["Issues"] > 0),
        "detail": pd.DataFrame(rows),
    }


# 4. UNIQUENESS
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
            "Column": col, "Unique Values": n_uniq, "Non-null": n_non_null,
            "Uniqueness %": u_pct,
            "Cardinality": "High" if u_pct > 80 else ("Medium" if u_pct > 20 else "Low"),
        })

    return {
        "score": score, "score_pct": round(score * 100, 2),
        "status": _status(score * 100), "total_rows": n_rows,
        "duplicate_rows": n_dups, "unique_rows": n_rows - n_dups,
        "duplicate_rate": round(n_dups / n_rows * 100, 2) if n_rows else 0.0,
        "detail": pd.DataFrame(col_rows),
    }


# 5. CLASS BALANCE
def analyze_class_balance(df: pd.DataFrame) -> Dict[str, Any]:
    label_col = detect_label_column(df)

    empty = {
        "score": 1.0, "score_pct": 100.0, "status": "Excellent",
        "label_col": None, "n_classes": 0, "imbalance_ratio": 1.0,
        "entropy_score": 1.0, "max_entropy": 1.0,
        "class_counts": pd.Series(dtype="int64"), "detail": pd.DataFrame(),
        "message": "No suitable target column detected",
    }
    if label_col is None:
        return empty

    counts = df[label_col].value_counts()
    n_classes = len(counts)
    if n_classes < 2:
        return {**empty, "label_col": label_col,
                "message": "Only one class found - balance N/A"}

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
        "score": score, "score_pct": round(score * 100, 2),
        "status": _status(score * 100), "label_col": label_col,
        "n_classes": n_classes, "imbalance_ratio": imbalance_ratio,
        "entropy_score": round(actual_ent, 4), "max_entropy": round(max_ent, 4),
        "class_counts": counts, "detail": class_df,
        "message": f"Target column detected: {label_col}",
    }


# 6. LABEL QUALITY
def analyze_label_quality(df: pd.DataFrame) -> Dict[str, Any]:
    label_col = detect_label_column(df)

    empty = {
        "score": 1.0, "score_pct": 100.0, "status": "Excellent",
        "label_col": None, "n_noisy_labels": 0, "noise_rate": 0.0,
        "n_missing_labels": 0, "n_classes": 0,
        "label_counts": pd.Series(dtype="int64"), "detail": pd.DataFrame(),
        "message": "No suitable label column detected",
    }
    if label_col is None:
        return empty

    feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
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
                lambda r: hash(tuple(r.dropna())), axis=1)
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
        "Percentage %": [round(v / label_counts.sum() * 100, 2)
                         for v in label_counts.values],
    })

    return {
        "score": score, "score_pct": round(score * 100, 2),
        "status": _status(score * 100), "label_col": label_col,
        "n_noisy_labels": noise_count, "noise_rate": round(noise_rate * 100, 2),
        "n_missing_labels": n_miss_labels, "n_classes": int(df[label_col].nunique()),
        "label_counts": label_counts, "detail": label_df,
        "message": f"Label column detected: {label_col}",
    }


# HEALTH SCORE
WEIGHTS = {
    "Completeness": 0.20, "Accuracy": 0.20, "Consistency": 0.15,
    "Uniqueness": 0.15, "Class Balance": 0.15, "Label Quality": 0.15,
}


def compute_health_score(comp, acc, cons, uniq, bal, lq) -> Dict[str, Any]:
    raw_scores = {
        "Completeness": comp["score"], "Accuracy": acc["score"],
        "Consistency": cons["score"], "Uniqueness": uniq["score"],
        "Class Balance": bal["score"], "Label Quality": lq["score"],
    }

    overall = round(sum(raw_scores[d] * WEIGHTS[d] for d in raw_scores) * 100, 2)

    if overall >= 80:
        status, color, bg = "Excellent", "#3fb950", "rgba(63,185,80,0.10)"
    elif overall >= 60:
        status, color, bg = "Good", "#d29922", "rgba(210,153,34,0.10)"
    else:
        status, color, bg = "Poor", "#f85149", "rgba(248,81,73,0.10)"

    return {
        "overall_score": overall, "status": status,
        "status_color": color, "status_bg": bg,
        "dimension_scores": {k: round(v * 100, 2) for k, v in raw_scores.items()},
        "raw_scores": raw_scores, "weights": WEIGHTS,
    }


def run_full_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    comp = analyze_completeness(df)
    acc = analyze_accuracy(df)
    cons = analyze_consistency(df)
    uniq = analyze_uniqueness(df)
    bal = analyze_class_balance(df)
    lq = analyze_label_quality(df)
    hlth = compute_health_score(comp, acc, cons, uniq, bal, lq)

    return {
        "completeness": comp, "accuracy": acc, "consistency": cons,
        "uniqueness": uniq, "class_balance": bal, "label_quality": lq,
        "health": hlth,
    }
