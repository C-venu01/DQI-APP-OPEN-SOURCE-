# Data Quality Intelligence (DQI)

An end-to-end **Streamlit** platform for **multi-dimensional data quality evaluation**, **AI-driven dataset reliability scoring**, and **predictive ML performance degradation forecasting** tailored for **Fraud Detection** and **Credit Risk Detection** workflows.

---

## Project Overview

Poor data quality silently degrades downstream machine learning models—especially in high-stakes financial domains like fraud detection and credit risk modeling. **Data Quality Intelligence (DQI)** provides a unified diagnostic control center that:

1. **Audits tabular datasets (CSV / XLS / XLSX)** across six quantitative data quality dimensions.
2. **Predicts an overall dataset reliability tier and unified Reliability Score (0–100%)** using an ensemble classification model.
3. **Forecasts downstream ML performance degradation** and projects recoverable performance gains if detected data faults are remediated.
4. **Visualizes diagnostics and exports stakeholder-ready PDF and CSV reports.**

---

## Core Architecture & Objectives

### Objective 1 — Multi-Dimensional Data Quality Analysis (`modules/analysis.py`)
Evaluates every column in the uploaded dataset across six quality dimensions (each scored `0–100%` and categorized as **Excellent** ≥ 80%, **Good** ≥ 60%, or **Poor** < 60%):

| Dimension | What It Measures |
| :--- | :--- |
| **Completeness** | Cell-level missingness rate and per-column missing counts/percentages. |
| **Accuracy** | Numeric outlier detection using both **Z-Score (> 3σ)** and **IQR (1.5× rule)** across feature columns. |
| **Consistency** | Mixed numeric/text values in object columns, leading/trailing whitespace padding, and `±Inf` values in numeric columns. |
| **Uniqueness** | Duplicate row detection and per-column cardinality profiling (`High`, `Medium`, `Low`). |
| **Class Balance** | Normalized Shannon entropy and class imbalance ratio for the detected or selected target column. |
| **Label Quality** | Label noise estimated from identical numeric feature rows carrying conflicting labels, plus missing target labels. |

**Target Column Detection & Override:**
- Automatically infers the target column for the active purpose (**Fraud Detection** or **Credit Risk Detection**) using exact normalized name matching, token-boundary matching, and low-cardinality fallback (filtering out non-target tokens such as IDs, demographic fields, and timestamps).
- Includes a **Target Column** selector in the sidebar so users can manually override auto-detection at any time.

---

### Objective 2 — AI Ensemble Reliability Scoring (`modules/ensemble_model.py`)
Combines the six dimension scores into a unified reliability assessment using a **Soft-Voting `VotingClassifier`** composed of:
- **Random Forest Classifier** (weight: `2`)
- **Gradient Boosting Classifier** (weight: `2`)
- **Logistic Regression** (weight: `1`, with `StandardScaler`)

**Outputs:**
- **Predicted Reliability Level:** `Low`, `Medium`, or `High`
- **Unified Reliability Score (0–100%):** Probability-weighted score anchored at `Low = 20`, `Medium = 60`, `High = 95`
- **Model Transparency:** Class probability breakdown, prediction confidence, individual estimator votes, and dynamic feature contribution weights with per-dimension justifications.
- **Use-Case-Specific Artifacts:** Separate trained models for **Fraud Detection** (`models/ensemble_*`) and **Credit Risk Detection** (`models/credit_ensemble_*`).

---

### Objective 3 — Predictive ML Performance Degradation (`modules/predictive_ml.py`)
Estimates how much downstream ML model performance is lost due to data faults using a **`VotingRegressor`** (**Random Forest Regressor** + **Gradient Boosting Regressor**) trained on the six dimension scores plus the unified reliability score:

- **Current Performance (%):** Estimated baseline performance before fixing detected faults.
- **Expected Performance After Fixes (%):** Projected performance if all detected quality issues are resolved.
- **Performance Gap (%):** Recoverable performance gain between current and corrected states.
- **Explainable AI (XAI) & Recovery Curve:** Ranks each dimension's contribution to degradation and plots a simulated **Performance Recovery Curve** (`0% → 100%` fault remediation).

---

## Dashboard Pages (`app.py`)

| Page | Description |
| :--- | :--- |
| **Overview** | Active mode & target summary, dataset KPIs (rows, columns, total cells, reliability score), column data types, type distribution, and interactive data preview. |
| **Quality Analysis** | Dimension score cards and tabbed deep-dives for Completeness, Accuracy, Consistency, Uniqueness, Class Balance, and Label Quality. |
| **Reliability Score** | Reliability gauge, predicted reliability tier & confidence, class probability chart, individual estimator votes, and dynamic risk contribution chart. |
| **Predictive Degradation** | Current vs. post-fix performance KPIs, recoverable performance gap, estimation confidence, XAI degradation impact chart, and performance recovery curve. |
| **Visualizations** | Plotly interactive charts (`modules/visualization.py`): 6-axis quality radar chart, class distribution bar chart, missing-value heatmap, and outlier box plots. |
| **Detailed Metrics** | Audit-ready metric cards and granular per-column missingness, outlier, class distribution, and label statistics tables. |
| **Export Report** | One-click download of formatted multi-section **PDF** (`fpdf2`) and structured **CSV** quality reports (`modules/export.py`), plus a live report summary table. |

Supported inputs: **CSV**, **XLS**, and **XLSX** files (up to **200 MB** configured in `.streamlit/config.toml`), plus built-in synthetic sample datasets for both Fraud Detection and Credit Risk Detection.

---

## Project Structure

```text
DQI_APP/
├── app.py                              # Main Streamlit application & UI layout
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── train_fraud_models.py               # Fraud-only model training pipeline
├── train_credit_models.py              # Credit-risk-only model training pipeline
├── train_models_from_datasets.py       # Recursive multi-dataset training script
├── .streamlit/
│   └── config.toml                     # Light theme & 200 MB upload limit config
├── modules/
│   ├── __init__.py
│   ├── analysis.py                     # Objective 1: 6 quality dimensions & context builder
│   ├── ensemble_model.py               # Objective 2: Soft-voting reliability classifier
│   ├── predictive_ml.py                # Objective 3: Degradation & recovery regressor
│   ├── visualization.py                # Plotly interactive charts & gauges
│   └── export.py                       # Multi-section PDF (fpdf2) & CSV report exports
├── models/                             # Pre-trained Fraud & Credit Risk .pkl artifacts
│   ├── ensemble_*.pkl
│   ├── predictive_*.pkl
│   ├── credit_ensemble_*.pkl
│   ├── credit_predictive_*.pkl
│   └── *_training_summary.pkl
└── docs/                               # UI/UX design system, tokens & Objective 3 plan
    ├── design-system.md
    ├── design-tokens.json
    ├── css-variables.css
    ├── figma-style-guide.md
    ├── tailwind.config.js
    ├── ui-ux-documentation.md
    └── objective3_plan.md
```

---

## Setup & Run

1. **Clone the repository and enter the project directory:**
   ```bash
   cd DQI_APP
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```
   The application opens in your browser at `http://localhost:8501`.

---

## Retraining Models (Optional)

Pre-trained `.pkl` models are already included in `models/`. To retrain use-case-specific models from raw datasets:

```bash
# Retrain Fraud Detection models (using Kaggle_Fraud_Detection datasets)
python train_fraud_models.py

# Retrain Credit Risk models (using Kaggle_Credit_Risk datasets)
python train_credit_models.py

# Or scan a root datasets directory recursively
python train_models_from_datasets.py
```

If `.pkl` artifacts are missing at runtime, `modules/ensemble_model.py` and `modules/predictive_ml.py` automatically fall back to synthetic training so the dashboard remains operational out of the box.

---

## Tech Stack

- **UI & Dashboard:** Streamlit (`>=1.28.0`)
- **Data & Statistics:** Pandas, NumPy, SciPy
- **Machine Learning:** scikit-learn (`RandomForest`, `GradientBoosting`, `LogisticRegression`, `VotingClassifier`, `VotingRegressor`, `StandardScaler`), joblib
- **Visualizations:** Plotly
- **Reporting & File I/O:** fpdf2 (PDF), openpyxl & xlrd (Excel)

---

## Contributors

- **Yogesh4789** — [GitHub](https://github.com/Yogesh4789)
- **Chillale Venu Madhav (`C-venu01`)** — [GitHub](https://github.com/C-venu01)

