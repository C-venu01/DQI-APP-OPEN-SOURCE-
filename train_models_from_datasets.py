"""
Train Objective 2 and Objective 3 models from the datasets folder.

This script scans the supplied datasets root recursively, loads every usable
tabular file, computes data-quality feature vectors for every row-bearing
chunk of each dataset, and retrains the reliability classifier and degradation
regressor artifacts consumed by the app.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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

from modules import analysis as A


QUALITY_LEVELS = {
    0: "Low",
    1: "Medium",
    2: "High",
}


def _assign_quality_level(weighted_score: float) -> int:
    weighted = float(weighted_score)
    if weighted >= 0.82:
        return 2
    if weighted >= 0.68:
        return 1
    return 0


def _estimate_degradation(row: np.ndarray, reliability_score: float) -> float:
    comp, acc, cons, uniq, bal, lq = row
    rel_scaled = reliability_score / 100.0
    penalty = 0.0
    penalty += (1.0 - lq) * 45.0
    penalty += (1.0 - comp) * 20.0
    penalty += (1.0 - acc) * 15.0
    penalty += (1.0 - bal) * 10.0
    penalty += (1.0 - cons) * 5.0
    penalty += (1.0 - uniq) * 5.0
    if rel_scaled < 0.5:
        penalty *= 1.5
    return float(np.clip(penalty, 0.0, 100.0))


def _is_tabular_file(path: Path) -> bool:
    return path.suffix.lower() in {
        ".csv",
        ".txt",
        ".data",
        ".data-numeric",
        ".xls",
        ".xlsx",
        "",
    } or path.name.lower() == "credit_card_fraud_classification openml"


def _use_case_for_path(path: Path) -> str:
    text = f"{path.as_posix().lower()} {path.name.lower()}"
    fraud_tokens = ("fraud", "creditcard", "card fraud")
    credit_tokens = ("credit", "loan", "default", "german", "bank")
    if any(token in text for token in fraud_tokens):
        return "Fraud Detection"
    if any(token in text for token in credit_tokens):
        return "Credit Risk Detection"
    return "Fraud Detection"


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
    kwargs_list = [
        {"sep": ",", "engine": "python"},
        {"sep": ";", "engine": "python"},
        {"sep": "\t", "engine": "python"},
        {"sep": "|", "engine": "python"},
        {"sep": r"\s+", "engine": "python"},
    ]

    for kwargs in kwargs_list:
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


def _try_read_excel(path: Path) -> Optional[pd.DataFrame]:
    header_options = [0, 1, None]
    for header in header_options:
        try:
            df = pd.read_excel(path, header=header)
            if df.shape[1] >= 2 and len(df) >= 20:
                return df
        except Exception:
            continue
    return None


def load_tabular_file(path: Path) -> Optional[pd.DataFrame]:
    suffix = path.suffix.lower()
    if _looks_like_arff(path):
        return _read_arff_like(path)
    if suffix in {".csv", ".txt", ".data", ".data-numeric", ""}:
        return _try_read_csv(path)
    if suffix in {".xls", ".xlsx"}:
        return _try_read_excel(path)
    return None


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    return df.reset_index(drop=True)


def _chunk_frame(df: pd.DataFrame, max_rows_per_chunk: int = 1000) -> Iterable[pd.DataFrame]:
    n_rows = len(df)
    if n_rows <= max_rows_per_chunk:
        yield df.copy()
        return

    for start in range(0, n_rows, max_rows_per_chunk):
        yield df.iloc[start:start + max_rows_per_chunk].copy()


def _quality_vector_from_df(df: pd.DataFrame, use_case: str) -> Optional[Tuple[np.ndarray, Dict[str, any]]]:
    context = A.build_use_case_context(df, use_case)
    scoped_df = context["scoped_df"]
    if scoped_df.empty or len(scoped_df.columns) < 2:
        return None

    label_col = context["label_col"]
    comp = A.analyze_completeness(scoped_df)
    acc = A.analyze_accuracy(scoped_df, label_col=label_col)
    cons = A.analyze_consistency(scoped_df)
    uniq = A.analyze_uniqueness(scoped_df)
    bal = A.analyze_class_balance(scoped_df, label_col=label_col)
    lq = A.analyze_label_quality(scoped_df, label_col=label_col)

    vec = np.array([
        comp["score"],
        acc["score"],
        cons["score"],
        uniq["score"],
        bal["score"],
        lq["score"],
    ], dtype=float)
    weighted = float(
        vec[0] * 0.22
        + vec[1] * 0.22
        + vec[2] * 0.14
        + vec[3] * 0.12
        + vec[4] * 0.14
        + vec[5] * 0.16
    )
    return vec, {
        "use_case": use_case,
        "label_col": label_col,
        "scoped_columns": context["scoped_columns"],
        "excluded_columns": context["excluded_columns"],
        "description": context["description"],
        "source_rows": len(scoped_df),
        "source_cols": len(scoped_df.columns),
        "weighted_score": weighted,
    }


def collect_training_data(datasets_root: Path, seed: int = 42) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, List[Dict[str, any]], List[Dict[str, str]]]:
    rows: List[np.ndarray] = []
    degradation_targets: List[float] = []
    meta_rows: List[Dict[str, any]] = []
    skipped: List[Dict[str, str]] = []
    total_source_rows = 0
    total_source_chunks = 0

    for path in sorted(datasets_root.rglob("*")):
        if not path.is_file() or path.name.startswith("._") or path.name.startswith("."):
            continue
        if path.suffix.lower() in {".json", ".doc", ".docx", ".pdf", ".png", ".jpg", ".jpeg", ".md"}:
            continue
        if not _is_tabular_file(path):
            continue

        df = None
        try:
            df = load_tabular_file(path)
        except Exception as exc:
            skipped.append({"file": str(path), "reason": f"load_failed: {exc}"})
            continue

        if df is None or df.empty or len(df.columns) < 2:
            skipped.append({"file": str(path), "reason": "not_tabular_or_too_small"})
            continue

        df = _clean_frame(df)
        if df.empty or len(df.columns) < 2:
            skipped.append({"file": str(path), "reason": "empty_after_cleaning"})
            continue

        use_case = _use_case_for_path(path)
        total_source_rows += len(df)
        any_chunk = False

        for chunk_idx, chunk in enumerate(_chunk_frame(df)):
            total_source_chunks += 1
            result = _quality_vector_from_df(chunk, use_case)
            if result is None:
                continue
            vec, meta = result
            any_chunk = True
            rows.append(vec)
            meta_rows.append({
                "file": str(path),
                "use_case": use_case,
                "chunk_index": chunk_idx,
                "augmentation": 0,
                "label_col": meta["label_col"] or "",
                "scoped_columns": len(meta["scoped_columns"]),
                "excluded_columns": len(meta["excluded_columns"]),
                "source_rows": meta["source_rows"],
                "source_cols": meta["source_cols"],
                "weighted_score": meta["weighted_score"],
            })

        if not any_chunk:
            skipped.append({"file": str(path), "reason": "no_usable_chunks"})

    feature_df = pd.DataFrame(rows, columns=[
        "Completeness",
        "Accuracy",
        "Consistency",
        "Uniqueness",
        "Class Balance",
        "Label Quality",
    ])
    meta_df = pd.DataFrame(meta_rows)
    meta_df.attrs["total_source_rows"] = total_source_rows
    meta_df.attrs["total_source_chunks"] = total_source_chunks
    if feature_df.empty:
        return feature_df, pd.Series(dtype=int, name="quality_level"), pd.Series(dtype=float, name="degradation_penalty"), meta_df, skipped

    weighted_scores = meta_df["weighted_score"].to_numpy(dtype=float) if not meta_df.empty else np.array([])
    if len(weighted_scores) >= 3:
        low_cut = float(np.quantile(weighted_scores, 0.33))
        high_cut = float(np.quantile(weighted_scores, 0.66))
    else:
        low_cut, high_cut = 0.60, 0.80

    labels = np.where(weighted_scores >= high_cut, 2, np.where(weighted_scores >= low_cut, 1, 0)).astype(int)
    label_series = pd.Series(labels, name="quality_level")
    degradation_targets = [
        _estimate_degradation(feature_df.iloc[i].to_numpy(dtype=float), {0: 20.0, 1: 60.0, 2: 95.0}[int(labels[i])])
        for i in range(len(feature_df))
    ]
    degradation_series = pd.Series(degradation_targets, name="degradation_penalty")
    return feature_df, label_series, degradation_series, meta_df, skipped


def train_reliability_model(feature_df: pd.DataFrame, labels: pd.Series, out_dir: Path, random_state: int = 42) -> Dict[str, any]:
    X_train, X_test, y_train, y_test = train_test_split(
        feature_df, labels, test_size=0.2, random_state=random_state, stratify=labels
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=None,
    )
    gb = GradientBoostingClassifier(
        n_estimators=200,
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
    proba = ensemble.predict_proba(X_test_scaled)
    accuracy = round(float(accuracy_score(y_test, y_pred) * 100), 2)

    rf_fitted = ensemble.named_estimators_["rf"]
    gb_fitted = ensemble.named_estimators_["gb"]
    avg_importance = (rf_fitted.feature_importances_ + gb_fitted.feature_importances_) / 2.0
    importance_dict = {
        name: round(float(imp), 4)
        for name, imp in zip(feature_df.columns.tolist(), avg_importance)
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(ensemble, out_dir / "ensemble_reliability_model.pkl")
    joblib.dump(scaler, out_dir / "ensemble_scaler.pkl")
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
    joblib.dump(meta, out_dir / "ensemble_meta.pkl")
    return meta


def train_degradation_model(feature_df: pd.DataFrame, labels: pd.Series, degradation: pd.Series, out_dir: Path, random_state: int = 42) -> Dict[str, any]:
    X = feature_df.copy()
    reliability_map = {0: 20.0, 1: 60.0, 2: 95.0}
    X["Reliability Score"] = labels.map(reliability_map).astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, degradation, test_size=0.2, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state)
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=random_state)
    ensemble = VotingRegressor(estimators=[("rf", rf), ("gb", gb)])

    ensemble.fit(X_train_scaled, y_train)
    preds = ensemble.predict(X_test_scaled)
    mae = round(float(mean_absolute_error(y_test, preds)), 4)
    r2 = round(float(r2_score(y_test, preds)), 4)

    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(ensemble, out_dir / "predictive_degradation.pkl")
    joblib.dump(scaler, out_dir / "predictive_scaler.pkl")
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
    joblib.dump(meta, out_dir / "predictive_meta.pkl")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Objective 2 and 3 models from datasets folder.")
    parser.add_argument(
        "--datasets-root",
        default=r"C:\Users\DELL\OneDrive\Desktop\Major Project\datasets",
        help="Path to the datasets root folder.",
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

    print(f"[TRAIN] Datasets root: {datasets_root}")
    print(f"[TRAIN] Output dir: {output_dir}")

    feature_df, labels, degradation, meta_df, skipped = collect_training_data(datasets_root, seed=args.seed)
    if feature_df.empty:
        print("[TRAIN] No usable datasets found. Nothing was trained.")
        return 1

    total_source_rows = int(meta_df.attrs.get("total_source_rows", 0)) if hasattr(meta_df, "attrs") else 0
    total_source_chunks = int(meta_df.attrs.get("total_source_chunks", 0)) if hasattr(meta_df, "attrs") else 0

    print(f"[TRAIN] Training rows: {len(feature_df)}")
    print(f"[TRAIN] Raw dataset rows processed: {total_source_rows}")
    print(f"[TRAIN] Dataset chunks processed: {total_source_chunks}")
    print(f"[TRAIN] Sources used: {meta_df['file'].nunique() if not meta_df.empty else 0}")
    print(f"[TRAIN] Skipped files: {len(skipped)}")

    reliability_meta = train_reliability_model(feature_df, labels, output_dir, random_state=args.seed)
    degradation_meta = train_degradation_model(feature_df, labels, degradation, output_dir, random_state=args.seed)

    summary = {
        "datasets_root": str(datasets_root),
        "trained_files": sorted(meta_df["file"].unique().tolist()) if not meta_df.empty else [],
        "skipped_files": skipped,
        "reliability_meta": reliability_meta,
        "degradation_meta": degradation_meta,
    }
    joblib.dump(summary, output_dir / "training_summary.pkl")

    print("[TRAIN] Reliability model test accuracy:", reliability_meta["test_accuracy"])
    print("[TRAIN] Degradation model MAE:", degradation_meta["mae"])
    print("[TRAIN] Degradation model R2:", degradation_meta["r2"])
    print("[TRAIN] Saved training_summary.pkl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
