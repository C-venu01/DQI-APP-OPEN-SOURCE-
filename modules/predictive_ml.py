import os
from typing import Any, Dict, Tuple

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "models/predictive_degradation.pkl"
SCALER_PATH = "models/predictive_scaler.pkl"
META_PATH = "models/predictive_meta.pkl"
CREDIT_MODEL_PATH = "models/credit_predictive_degradation.pkl"
CREDIT_SCALER_PATH = "models/credit_predictive_scaler.pkl"
CREDIT_META_PATH = "models/credit_predictive_meta.pkl"

FEATURES = [
    "Completeness",
    "Accuracy",
    "Consistency",
    "Uniqueness",
    "Class Balance",
    "Label Quality",
    "Reliability Score",
]


def _extract_quality_vector(dq_results: Dict[str, Any], reliability_score: float) -> np.ndarray:
    return np.array([[
        float(dq_results["completeness"]["score"]),
        float(dq_results["accuracy"]["score"]),
        float(dq_results["consistency"]["score"]),
        float(dq_results["uniqueness"]["score"]),
        float(dq_results["class_balance"]["score"]),
        float(dq_results["label_quality"]["score"]),
        float(reliability_score) / 100.0,
    ]], dtype=float)


def _resolve_paths(use_case: str):
    if use_case == "Credit Risk Detection":
        return CREDIT_MODEL_PATH, CREDIT_SCALER_PATH, CREDIT_META_PATH
    return MODEL_PATH, SCALER_PATH, META_PATH


def generate_synthetic_degradation_data(n_samples: int = 5000, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    X = rng.beta(a=5, b=2, size=(n_samples, len(FEATURES)))
    bad_idx = rng.choice(n_samples, size=int(n_samples * 0.2), replace=False)
    X[bad_idx, :] = rng.beta(a=2, b=5, size=(len(bad_idx), len(FEATURES)))

    y = np.zeros(n_samples)
    for i in range(n_samples):
        comp, acc, cons, uniq, bal, lq, rel = X[i]
        penalty = 0.0
        penalty += (1.0 - lq) * 45.0
        penalty += (1.0 - comp) * 20.0
        penalty += (1.0 - acc) * 15.0
        penalty += (1.0 - bal) * 10.0
        penalty += (1.0 - cons) * 5.0
        penalty += (1.0 - uniq) * 5.0
        if rel < 0.5:
            penalty *= 1.5
        penalty += rng.normal(0, 2.0)
        y[i] = np.clip(penalty, 0.0, 100.0)

    return X, y


def train_predictive_model(random_state: int = 42, use_case: str = "Fraud Detection") -> Dict[str, Any]:
    print("[PREDICTIVE_TRAIN] Generating synthetic degradation history...")
    X, y = generate_synthetic_degradation_data(n_samples=5000, random_state=random_state)
    model_path, scaler_path, meta_path = _resolve_paths(use_case)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state)
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=random_state)
    ensemble = VotingRegressor(estimators=[("rf", rf), ("gb", gb)])
    print("[PREDICTIVE_TRAIN] Fitting degradation ensemble...")
    ensemble.fit(X_scaled, y)

    rf.fit(X_scaled, y)
    importances = {name: float(imp) for name, imp in zip(FEATURES, rf.feature_importances_)}

    os.makedirs("models", exist_ok=True)
    joblib.dump(ensemble, model_path)
    joblib.dump(scaler, scaler_path)
    meta = {"feature_importances": importances}
    joblib.dump(meta, meta_path)
    return meta


def _ensure_model(use_case: str = "Fraud Detection"):
    model_path, scaler_path, meta_path = _resolve_paths(use_case)
    if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(meta_path)):
        train_predictive_model(use_case=use_case)

    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        meta = joblib.load(meta_path)
        return model, scaler, meta
    except Exception as e:
        print("[PREDICTIVE_INFER] Error loading models, retraining...", e)
        train_predictive_model(use_case=use_case)
        return joblib.load(model_path), joblib.load(scaler_path), joblib.load(meta_path)


def estimate_degradation(dq_results: Dict[str, Any], reliability_score: float, use_case: str = "Fraud Detection") -> Dict[str, Any]:
    """
    Uses the reliability score as the current performance baseline, estimates
    the corrected performance from a fully cleaned dataset, and reports the gap.
    """
    try:
        model, scaler, meta = _ensure_model(use_case)

        current_vector = _extract_quality_vector(dq_results, reliability_score)
        corrected_vector = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=float)

        current_penalty = float(model.predict(scaler.transform(current_vector))[0])
        current_performance = 100.0 - max(0.0, min(100.0, current_penalty))
        corrected_penalty = float(model.predict(scaler.transform(corrected_vector))[0])
        corrected_performance = 100.0 - max(0.0, min(100.0, corrected_penalty))
        performance_gap = corrected_performance - current_performance

        importances = meta.get("feature_importances", {})
        impacts = {}
        total_impact = 0.0
        for i, fname in enumerate(FEATURES):
            base_imp = importances.get(fname, 1.0 / len(FEATURES))
            val = current_vector[0][i]
            recovery_signal = base_imp * (1.0 - val)
            impacts[fname] = recovery_signal
            total_impact += recovery_signal

        contributions = {}
        for fname, risk in impacts.items():
            pct = (risk / (total_impact + 1e-9)) * 100.0
            val = current_vector[0][FEATURES.index(fname)]
            contributions[fname] = {
                "score": round(val * 100, 2),
                "degradation_impact_pct": round(pct, 2),
            }

        avg_score = float(np.mean(current_vector[0][:-1]))
        confidence = 95.0 - (100.0 if avg_score < 0.2 else (0.0 if avg_score > 0.8 else 15.0))

        return {
            "current_performance_pct": round(current_performance, 2),
            "corrected_performance_pct": round(corrected_performance, 2),
            "performance_gap_pct": round(performance_gap, 2),
            "estimated_degradation_pct": round(performance_gap, 2),
            "estimated_final_performance": round(corrected_performance, 2),
            "confidence_score": round(confidence, 2),
            "feature_impacts": contributions,
        }
    except Exception:
        import traceback
        traceback.print_exc()
        return None


def simulate_degradation_curve(dq_results: Dict[str, Any], reliability_score: float, use_case: str = "Fraud Detection") -> Dict[str, list]:
    try:
        model, scaler, _ = _ensure_model(use_case)

        current_vector = _extract_quality_vector(dq_results, reliability_score)
        corrected_vector = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=float)

        current_performance = max(0.0, min(100.0, float(reliability_score)))
        corrected_penalty = float(model.predict(scaler.transform(corrected_vector))[0])
        corrected_performance = 100.0 - max(0.0, min(100.0, corrected_penalty))

        curve_data = {
            "correction_progress": [],
            "performance_pct": [],
            "is_actual": [],
            "is_corrected": [],
        }

        for step in np.linspace(0.0, 1.0, 21):
            performance = current_performance + (corrected_performance - current_performance) * step
            curve_data["correction_progress"].append(round(step * 100, 1))
            curve_data["performance_pct"].append(round(performance, 2))
            curve_data["is_actual"].append(bool(np.isclose(step, 0.0)))
            curve_data["is_corrected"].append(bool(np.isclose(step, 1.0)))

        curve_data["current_performance_pct"] = round(current_performance, 2)
        curve_data["corrected_performance_pct"] = round(corrected_performance, 2)
        return curve_data
    except Exception:
        import traceback
        traceback.print_exc()
        return None
