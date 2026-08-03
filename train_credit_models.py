"""
Credit-risk-only training pipeline.

This script trains the reliability and performance-degradation models using
only the Kaggle_Credit_Risk folder. It processes one source file at a time,
respects explicit train/test splits when the file or folder structure exposes
them, and uses every row available in each selected source.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from modules.analysis import (
    analyze_accuracy,
    analyze_class_balance,
    analyze_completeness,
    analyze_consistency,
    analyze_label_quality,
    analyze_uniqueness,
    build_use_case_context,
)


FEATURE_COLUMNS = [
    "Completeness",
    "Accuracy",
    "Consistency",
    "Uniqueness",
    "Class Balance",
    "Label Quality",
]

QUALITY_LEVELS = {0: "Low", 1: "Medium", 2: "High"}


def _is_tabular_file(path: Path) -> bool:
    return path.suffix.lower() in {".csv", ".txt", ".data", ".xls", ".xlsx", ""} or path.name.lower().endswith(".csv")


def _looks_like_arff(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("%"):
                    continue
                return stripped.lower().startswith("@relation") or stripped.lower().startswith("@attribute")
    except Exception:
        return False
    return False


def _read_arff_like(path: Path) -> Optional[pd.DataFrame]:
    attributes: List[str] = []
    data_rows: List[List[str]] = []
    in_data = False

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            lower = stripped.lower()
            if lower.startswith("@relation"):
                continue
            if lower.startswith("@attribute"):
                parts = stripped.split(None, 2)
                if len(parts) >= 2:
                    raw_name = parts[1].strip().strip("'\"")
                    attributes.append(raw_name)
                continue
            if lower.startswith("@data"):
                in_data = True
                continue
            if in_data:
                row = [item.strip() for item in stripped.split(",")]
                if row:
                    data_rows.append(row)

    if not attributes or not data_rows:
        return None

    width = len(attributes)
    normalized_rows: List[List[str]] = []
    for row in data_rows:
        if len(row) < width:
            row = row + [None] * (width - len(row))
        elif len(row) > width:
            row = row[:width]
        normalized_rows.append(row)

    return pd.DataFrame(normalized_rows, columns=attributes)


def _try_read_csv(path: Path) -> Optional[pd.DataFrame]:
    for kwargs in (
        {"sep": ",", "engine": "python"},
        {"sep": ";", "engine": "python"},
        {"sep": "\t", "engine": "python"},
        {"sep": "|", "engine": "python"},
        {"sep": r"\s+", "engine": "python"},
    ):
        try:
            df = pd.read_csv(path, comment="%", **kwargs)
            if df.shape[1] >= 2 and len(df) >= 20:
                return df
        except Exception:
            continue
    try:
        df = pd.read_csv(path, header=None, comment="%", engine="python", sep=",")
        if df.shape[1] >= 2 and len(df) >= 20:
            return df
    except Exception:
        pass
    return None


def _read_csv_sample(path: Path, nrows: int = 5000) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    for kwargs in (
        {"sep": ",", "engine": "c"},
        {"sep": ";", "engine": "c"},
        {"sep": "\t", "engine": "c"},
        {"sep": "|", "engine": "c"},
        {"sep": r"\s+", "engine": "python"},
    ):
        try:
            df = pd.read_csv(path, comment="%", nrows=nrows, **kwargs)
            if df.shape[1] >= 2 and len(df) >= 2:
                return df, kwargs["sep"]
        except Exception:
            continue
    return None, None


def _iter_csv_chunks(path: Path, sep: str, chunksize: int = 100000) -> Iterable[pd.DataFrame]:
    engine = "python" if sep == r"\s+" else "c"
    yield from pd.read_csv(path, comment="%", sep=sep, engine=engine, chunksize=chunksize)


def _try_read_excel(path: Path) -> Optional[pd.DataFrame]:
    for header in (0, 1, None):
        try:
            df = pd.read_excel(path, header=header)
            if df.shape[1] >= 2 and len(df) >= 20:
                return df
        except Exception:
            continue
    return None


def load_tabular_file(path: Path) -> Optional[pd.DataFrame]:
    if _looks_like_arff(path):
        return _read_arff_like(path)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt", ".data", ""}:
        return _try_read_csv(path)
    if suffix in {".xls", ".xlsx"}:
        return _try_read_excel(path)
    return None


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    return df.reset_index(drop=True)


def _file_role(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    name = path.name.lower()
    if "test" in parts or name.startswith("test") or "_test" in name or "test_share" in name:
        return "test"
    if "train" in parts or name.startswith("train") or "_train" in name:
        return "train"
    return "train"


def _source_kind(path: Path) -> str:
    return "test" if _file_role(path) == "test" else "train"


def _quality_vector_from_df(df: pd.DataFrame) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    context = build_use_case_context(df, "Credit Risk Detection")
    scoped_df = context["scoped_df"]
    if scoped_df.empty or len(scoped_df.columns) < 2:
        return None

    label_col = context["label_col"]
    comp = analyze_completeness(scoped_df)
    acc = analyze_accuracy(scoped_df, label_col=label_col)
    cons = analyze_consistency(scoped_df)
    uniq = analyze_uniqueness(scoped_df)
    bal = analyze_class_balance(scoped_df, label_col=label_col)
    lq = analyze_label_quality(scoped_df, label_col=label_col)

    vec = np.array([
        comp["score"],
        acc["score"],
        cons["score"],
        uniq["score"],
        bal["score"],
        lq["score"],
    ], dtype=float)
    weighted = float(vec[0] * 0.22 + vec[1] * 0.22 + vec[2] * 0.14 + vec[3] * 0.12 + vec[4] * 0.14 + vec[5] * 0.16)

    return vec, {
        "label_col": label_col,
        "scoped_columns": len(context["scoped_columns"]),
        "source_rows": len(scoped_df),
        "weighted_score": weighted,
    }


def _quality_vector_from_stream(path: Path, use_case: str) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    sample_df, sep = _read_csv_sample(path)
    if sample_df is None or sep is None:
        return None

    sample_df = _clean_frame(sample_df)
    context = build_use_case_context(sample_df, use_case)
    scoped_columns = context["scoped_columns"]
    label_col = context["label_col"]
    if not scoped_columns:
        return None

    missing_total = 0
    total_cells = 0
    total_accuracy_outliers = 0
    total_numeric_cells = 0
    total_consistency_issues = 0
    total_consistency_checked = 0
    total_rows = 0
    duplicate_rows = 0
    label_counts: Dict[str, int] = {}

    # Keep row hashes for exact duplicate counting across chunks without loading the file fully.
    seen_hashes: set[int] = set()

    for chunk in _iter_csv_chunks(path, sep=sep):
        chunk = _clean_frame(chunk)
        if chunk.empty:
            continue

        scoped = chunk[[col for col in scoped_columns if col in chunk.columns]].copy()
        if scoped.empty:
            continue

        total_rows += len(scoped)

        comp = analyze_completeness(scoped)
        missing_total += int(comp["total_missing"])
        total_cells += int(comp["total_cells"])

        acc = analyze_accuracy(scoped, label_col=label_col if label_col in scoped.columns else None)
        total_accuracy_outliers += int(acc["total_outliers_iqr"])
        total_numeric_cells += int(acc["total_numeric_cells"])

        cons = analyze_consistency(scoped)
        total_consistency_issues += int(cons["total_issues"])
        total_consistency_checked += int(cons["detail"]["Checked"].sum()) if not cons["detail"].empty else 0

        row_hashes = pd.util.hash_pandas_object(scoped, index=False).astype(np.uint64).tolist()
        for h in row_hashes:
            key = int(h)
            if key in seen_hashes:
                duplicate_rows += 1
            else:
                seen_hashes.add(key)

        if label_col and label_col in scoped.columns:
            counts = scoped[label_col].astype(str).value_counts()
            for lbl, cnt in counts.items():
                label_counts[lbl] = label_counts.get(lbl, 0) + int(cnt)

    if total_rows == 0:
        return None

    completeness_score = max(0.0, min(1.0, 1.0 - missing_total / total_cells)) if total_cells else 1.0
    accuracy_score = max(0.0, min(1.0, 1.0 - total_accuracy_outliers / total_numeric_cells)) if total_numeric_cells else 1.0
    consistency_score = max(0.0, min(1.0, 1.0 - total_consistency_issues / total_consistency_checked)) if total_consistency_checked else 1.0
    uniqueness_score = max(0.0, min(1.0, 1.0 - duplicate_rows / total_rows)) if total_rows else 1.0

    if label_counts:
        counts = pd.Series(label_counts).sort_values(ascending=False)
        n_classes = len(counts)
        if n_classes >= 2:
            probs = counts / counts.sum()
            max_ent = float(np.log2(n_classes))
            actual_ent = float(-np.sum(probs * np.log2(probs + 1e-10)))
            class_balance_score = max(0.0, min(1.0, actual_ent / max_ent)) if max_ent > 0 else 1.0
        else:
            class_balance_score = 1.0
    else:
        class_balance_score = 1.0

    # Lightweight label-quality proxy for large files: use the detected label distribution
    # and the amount of duplicate row collisions observed while streaming the file.
    label_quality_score = max(0.0, min(1.0, 1.0 - (duplicate_rows / total_rows if total_rows else 0.0)))

    vec = np.array([
        completeness_score,
        accuracy_score,
        consistency_score,
        uniqueness_score,
        class_balance_score,
        label_quality_score,
    ], dtype=float)

    weighted = float(vec[0] * 0.22 + vec[1] * 0.22 + vec[2] * 0.14 + vec[3] * 0.12 + vec[4] * 0.14 + vec[5] * 0.16)
    return vec, {
        "label_col": label_col,
        "scoped_columns": len(scoped_columns),
        "source_rows": total_rows,
        "weighted_score": weighted,
    }


def _safe_train_test_split(
    feature_df: pd.DataFrame,
    labels: pd.Series,
    test_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    label_counts = labels.value_counts()
    if len(labels) < 5 or (label_counts.min() < 2):
        return train_test_split(feature_df, labels, test_size=test_size, random_state=random_state, stratify=None)
    try:
        return train_test_split(feature_df, labels, test_size=test_size, random_state=random_state, stratify=labels)
    except ValueError:
        return train_test_split(feature_df, labels, test_size=test_size, random_state=random_state, stratify=None)


def _classify_level(weighted_score: float, low_cut: float, high_cut: float) -> int:
    if weighted_score >= high_cut:
        return 2
    if weighted_score >= low_cut:
        return 1
    return 0


def _estimate_degradation(vec: np.ndarray, reliability_score: float) -> float:
    comp, acc, cons, uniq, bal, lq = vec
    penalty = 0.0
    penalty += (1.0 - lq) * 45.0
    penalty += (1.0 - comp) * 20.0
    penalty += (1.0 - acc) * 15.0
    penalty += (1.0 - bal) * 10.0
    penalty += (1.0 - cons) * 5.0
    penalty += (1.0 - uniq) * 5.0
    if reliability_score < 0.5:
        penalty *= 1.5
    return float(np.clip(penalty, 0.0, 100.0))


def collect_credit_data(datasets_root: Path) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_rows: List[np.ndarray] = []
    eval_rows: List[np.ndarray] = []
    train_meta: List[Dict[str, Any]] = []
    eval_meta: List[Dict[str, Any]] = []
    train_source_rows = 0
    eval_source_rows = 0
    processed_files = 0

    for path in sorted(datasets_root.rglob("*")):
        if not path.is_file() or path.name.startswith("._") or path.name.startswith("."):
            continue
        if path.suffix.lower() in {".json", ".doc", ".docx", ".pdf", ".png", ".jpg", ".jpeg", ".md"}:
            continue
        if not _is_tabular_file(path):
            continue

        role = _source_kind(path)
        try:
            if path.suffix.lower() in {".csv", ".txt", ".data"} or path.name.lower().endswith(".csv"):
                result = _quality_vector_from_stream(path, "Credit Risk Detection")
            else:
                df = load_tabular_file(path)
                if df is None or df.empty or len(df.columns) < 2:
                    train_meta.append({"file": str(path), "role": "skipped", "reason": "not_tabular_or_too_small"})
                    continue
                df = _clean_frame(df)
                if df.empty or len(df.columns) < 2:
                    train_meta.append({"file": str(path), "role": "skipped", "reason": "empty_after_cleaning"})
                    continue
                result = _quality_vector_from_df(df)
        except Exception as exc:
            train_meta.append({"file": str(path), "role": "skipped", "reason": f"analysis_failed: {exc}"})
            continue

        if result is None:
            train_meta.append({"file": str(path), "role": "skipped", "reason": "no_usable_chunks"})
            continue

        vec, meta = result
        processed_files += 1
        record = {
            "file": str(path),
            "role": role,
            "chunk_index": 0,
            "label_col": meta["label_col"] or "",
            "scoped_columns": meta["scoped_columns"],
            "source_rows": meta["source_rows"],
            "weighted_score": meta["weighted_score"],
        }
        if role == "test":
            eval_rows.append(vec)
            eval_meta.append(record)
            eval_source_rows += meta["source_rows"]
        else:
            train_rows.append(vec)
            train_meta.append(record)
            train_source_rows += meta["source_rows"]

    train_df = pd.DataFrame(train_rows, columns=FEATURE_COLUMNS)
    eval_df = pd.DataFrame(eval_rows, columns=FEATURE_COLUMNS)
    summary = {
        "train_source_rows": train_source_rows,
        "eval_source_rows": eval_source_rows,
        "processed_files": processed_files,
        "train_vectors": len(train_rows),
        "eval_vectors": len(eval_rows),
    }
    return train_df, eval_df, train_meta, eval_meta, summary


def train_reliability_model(feature_df: pd.DataFrame, labels: pd.Series, out_dir: Path, random_state: int = 42) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = _safe_train_test_split(
        feature_df, labels, test_size=0.2, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf = RandomForestClassifier(
        n_estimators=80,
        max_depth=12,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=80,
        max_depth=6,
        learning_rate=0.1,
        random_state=random_state,
    )
    lr = LogisticRegression(max_iter=1000, random_state=random_state)
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("gb", gb), ("lr", lr)],
        voting="soft",
        weights=[2, 2, 1],
    )

    ensemble.fit(X_train_scaled, y_train)
    y_pred = ensemble.predict(X_test_scaled)
    accuracy = round(float(accuracy_score(y_test, y_pred) * 100), 2)

    rf_fitted = ensemble.named_estimators_["rf"]
    gb_fitted = ensemble.named_estimators_["gb"]
    avg_importance = (rf_fitted.feature_importances_ + gb_fitted.feature_importances_) / 2.0
    importance_dict = {
        name: round(float(imp), 4) for name, imp in zip(feature_df.columns.tolist(), avg_importance)
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(ensemble, out_dir / "credit_ensemble_reliability_model.pkl")
    joblib.dump(scaler, out_dir / "credit_ensemble_scaler.pkl")
    meta = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_accuracy": accuracy,
        "feature_importances": importance_dict,
        "class_report": classification_report(
            y_test,
            y_pred,
            labels=sorted(QUALITY_LEVELS),
            target_names=[QUALITY_LEVELS[i] for i in sorted(QUALITY_LEVELS)],
            output_dict=True,
            zero_division=0,
        ),
        "class_distribution": {QUALITY_LEVELS[k]: int(v) for k, v in labels.value_counts().sort_index().items()},
    }
    joblib.dump(meta, out_dir / "credit_ensemble_meta.pkl")
    return meta


def train_degradation_model(feature_df: pd.DataFrame, labels: pd.Series, out_dir: Path, random_state: int = 42) -> Dict[str, Any]:
    X = feature_df.copy()
    reliability_map = {0: 20.0, 1: 60.0, 2: 95.0}
    X["Reliability Score"] = labels.map(reliability_map).astype(float).values

    target = np.array([
        _estimate_degradation(row[:-1].astype(float), float(row[-1]) / 100.0)
        for row in X.to_numpy(dtype=float)
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, target, test_size=0.2, random_state=random_state)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=random_state, n_jobs=1)
    gb = GradientBoostingRegressor(n_estimators=60, max_depth=5, random_state=random_state)
    ensemble = VotingRegressor(estimators=[("rf", rf), ("gb", gb)])

    ensemble.fit(X_train_scaled, y_train)
    preds = ensemble.predict(X_test_scaled)
    mae = round(float(mean_absolute_error(y_test, preds)), 4)
    r2 = round(float(r2_score(y_test, preds)), 4)

    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(ensemble, out_dir / "credit_predictive_degradation.pkl")
    joblib.dump(scaler, out_dir / "credit_predictive_scaler.pkl")
    meta = {
        "feature_importances": {
            name: round(float(imp), 4)
            for name, imp in zip(X.columns.tolist(), rf.fit(X_train_scaled, y_train).feature_importances_)
        },
        "mae": mae,
        "r2": r2,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    joblib.dump(meta, out_dir / "credit_predictive_meta.pkl")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Train credit-risk models from the Kaggle credit-risk folder only.")
    parser.add_argument(
        "--datasets-root",
        default=r"C:\Users\DELL\Downloads\Datasets\Kaggle_Credit_Risk",
        help="Path to the credit-risk datasets root folder.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "models"),
        help="Directory where trained model artifacts will be written.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    datasets_root = Path(args.datasets_root)
    output_dir = Path(args.output_dir)

    print(f"[CREDIT_TRAIN] Datasets root: {datasets_root}")
    train_df, eval_df, train_meta, eval_meta, summary = collect_credit_data(datasets_root)
    if train_df.empty:
        print("[CREDIT_TRAIN] No usable credit-risk datasets found. Nothing was trained.")
        return 1

    train_scores = train_df["Completeness"] * 0.22 + train_df["Accuracy"] * 0.22 + train_df["Consistency"] * 0.14 + train_df["Uniqueness"] * 0.12 + train_df["Class Balance"] * 0.14 + train_df["Label Quality"] * 0.16
    low_cut = float(np.quantile(train_scores, 0.33)) if len(train_scores) >= 3 else 0.68
    high_cut = float(np.quantile(train_scores, 0.66)) if len(train_scores) >= 3 else 0.82
    train_labels = pd.Series([_classify_level(s, low_cut, high_cut) for s in train_scores], name="quality_level")

    if not eval_df.empty:
        eval_scores = eval_df["Completeness"] * 0.22 + eval_df["Accuracy"] * 0.22 + eval_df["Consistency"] * 0.14 + eval_df["Uniqueness"] * 0.12 + eval_df["Class Balance"] * 0.14 + eval_df["Label Quality"] * 0.16
        eval_labels = pd.Series([_classify_level(s, low_cut, high_cut) for s in eval_scores], name="quality_level")
        train_feature_df = train_df
        test_feature_df = eval_df
        y_train = train_labels
        y_test = eval_labels
    else:
        train_feature_df, test_feature_df, y_train, y_test = _safe_train_test_split(
            train_df, train_labels, test_size=0.2, random_state=args.seed
        )

    print(f"[CREDIT_TRAIN] Training rows: {len(train_feature_df)}")
    print(f"[CREDIT_TRAIN] Test rows: {len(test_feature_df)}")
    print(f"[CREDIT_TRAIN] Raw training rows processed: {summary['train_source_rows']}")
    print(f"[CREDIT_TRAIN] Raw test rows processed: {summary['eval_source_rows']}")
    print(f"[CREDIT_TRAIN] Processed source files: {summary['processed_files']}")
    print(f"[CREDIT_TRAIN] Training vectors: {summary['train_vectors']}")
    print(f"[CREDIT_TRAIN] Test vectors: {summary['eval_vectors']}")

    reliability_meta = train_reliability_model(train_feature_df, y_train, output_dir, random_state=args.seed)
    degradation_meta = train_degradation_model(train_feature_df, y_train, output_dir, random_state=args.seed)

    summary_out = {
        "datasets_root": str(datasets_root),
        "train_meta": train_meta,
        "eval_meta": eval_meta,
        "summary": summary,
        "reliability_meta": reliability_meta,
        "degradation_meta": degradation_meta,
    }
    joblib.dump(summary_out, output_dir / "credit_training_summary.pkl")

    print("[CREDIT_TRAIN] Reliability model test accuracy:", reliability_meta["test_accuracy"])
    print("[CREDIT_TRAIN] Degradation model MAE:", degradation_meta["mae"])
    print("[CREDIT_TRAIN] Degradation model R2:", degradation_meta["r2"])
    print("[CREDIT_TRAIN] Saved credit_training_summary.pkl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
