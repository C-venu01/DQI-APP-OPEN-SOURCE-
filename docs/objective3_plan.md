# Objective 3: Predictive ML Performance Degradation Plan

## Context
Objective 3 requires us to build a predictive AI model to estimate how much a downstream machine learning model's performance (e.g., F1-Score or Accuracy) will degrade based *solely* on the evaluated data quality metrics and reliability scores we gathered in Phase 1. 

Since we do not have an access to a real enterprise historical database mapping past Data Quality (DQ) scores to actual ML decay, we will build a **synthetic data generation & model training pipeline**.

## Architecture & Steps

### 1. Create a `predictive.py` Module
We will create a new file `modules/predictive.py`. This module will serve as the AI engine for Objective 3 and will be responsible for two things:
*   **Offline Training (Simulated):** A function to generate a rich synthetic dataset mimicking real-world AI decay (e.g., 10,000 records mapping bad label quality to high performance drops). It will then train a lightweight regression model (like a `RandomForestRegressor` or `GradientBoostingRegressor`) and serialize/save it as a `.pkl` file.
*   **Online Inference:** A function `estimate_degradation(dq_results)` that loads the trained model, parses the live dataset's Phase 1 results (Accuracy, Completeness, Label Quality, etc.), and predicts the expected performance penalty (e.g., "-12.5% expected accuracy drop").

### 2. Feature Engineering
The AI model will use the following features as its input vectors (`X`):
1.  **Completeness Rate:** (%)
2.  **Accuracy Rate:** (Outlier %)
3.  **Consistency Rate:** (%)
4.  **Uniqueness Rate:** (%)
5.  **Class Imbalance Ratio:** (Float)
6.  **Label Noise Rate:** (%)
7.  **Overall Health Score:** (%)

The target variable (`Y`) will be **Expected Performance Drop (%)**.

### 3. Update the UI (`app.py`)
We will create a new navigation page in the Streamlit Sidebar called **"Predictive Degradation"** (or add it directly below the Health Score).
*   **Visualizations:** We'll use gauges and trend charts to show users how much accuracy they might lose if they train a model on the current data without cleaning it.
*   **Explainable AI (XAI):** We will use SHAP (SHapley Additive exPlanations) or feature importance graphs so the UI can explicitly tell the user *why* the prediction was made (e.g., *"The 8% expected model degradation is primarily driven by your high Label Noise"*).

## Next Steps
If you agree with this approach, I will start by writing the `modules/predictive.py` script to handle the synthetic dataset creation and model training seamlessly in the background!
