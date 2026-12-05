"""
Data Quality Intelligence - Phase 1
Multi-Dimensional Data Quality Evaluation
Streamlit dashboard.  Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import inspect
from datetime import datetime
from pathlib import Path
from io import BytesIO
from typing import Optional

from modules import analysis as A
from modules import visualization as V
from modules import export as E

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Data Quality Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium design system CSS ───────────────────────────────────────────────
st.markdown("""
<style>
:root {
    --bg: #f8fafc;
    --bg-elevated: #ffffff;
    --surface: rgba(255, 255, 255, 0.88);
    --surface-strong: rgba(255, 255, 255, 0.98);
    --card: rgba(255, 255, 255, 0.96);
    --card-hover: rgba(248, 250, 252, 1);
    --primary: #5b8cff;
    --primary-strong: #3b82f6;
    --secondary: #14b8a6;
    --accent: #8b5cf6;
    --success: #22c55e;
    --warning: #f59e0b;
    --danger: #ef4444;
    --info: #38bdf8;
    --text: #0f172a;
    --text-secondary: #334155;
    --text-muted: #64748b;
    --border: rgba(148, 163, 184, 0.24);
    --divider: rgba(148, 163, 184, 0.18);
    --ring: rgba(91, 140, 255, 0.42);
    --radius-sm: 10px;
    --radius-md: 16px;
    --radius-lg: 20px;
    --shadow-sm: 0 10px 30px rgba(15, 23, 42, 0.08);
    --shadow-md: 0 20px 50px rgba(15, 23, 42, 0.12);
}
.stApp {
    background:
        radial-gradient(circle at top left, rgba(91, 140, 255, 0.08), transparent 26%),
        radial-gradient(circle at top right, rgba(20, 184, 166, 0.07), transparent 24%),
        linear-gradient(180deg, #f8fbff 0%, #f8fafc 48%, #eef4fb 100%);
    color: var(--text);
}
/* Hide all header anchor link icons completely */
.stMarkdown a.header-anchor, 
.stMarkdown h1 a, 
.stMarkdown h2 a, 
.stMarkdown h3 a, 
.stMarkdown h4 a, 
.stMarkdown h5 a, 
.stMarkdown h6 a {
    display: none !important;
}
[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.84);
    border-bottom: 1px solid var(--divider);
    backdrop-filter: blur(14px);
}
section[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, #eaf2ff 0%, #ddeafe 50%, #f5f9ff 100%);
    border-right: 1px solid rgba(91, 140, 255, 0.16);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
h1, h2, h3, h4, h5, h6, p, span, label, div {
    color: var(--text);
}
.sidebar-section-label {
    color: #33517e;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 4px 0 10px 0;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}
.topbar {
    display: flex;
    justify-content: space-between;
    gap: 20px;
    align-items: center;
    padding: 22px 26px;
    margin-bottom: 22px;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(255, 255, 255, 0.88));
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-sm);
    backdrop-filter: blur(12px);
}
.topbar-title {
    font-size: 28px;
    line-height: 1.2;
    font-weight: 700;
    letter-spacing: -0.03em;
    text-transform: uppercase;
}
.topbar-subtitle {
    color: var(--text-muted);
    font-size: 14px;
    margin-top: 6px;
}
.topbar-meta {
    text-align: right;
    color: var(--text-secondary);
    font-size: 13px;
    line-height: 1.5;
}
.glass-card, .kpi-card, .dim-card, .hero {
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(248, 250, 252, 0.98));
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    box-shadow: var(--shadow-sm);
    backdrop-filter: blur(10px);
}
.kpi-card {
    padding: 20px 22px;
    text-align: left;
    min-height: 132px;
}
.kpi-label {
    color: var(--text-muted);
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    margin-bottom: 10px;
}
.kpi-value {
    color: var(--text);
    font-size: 30px;
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.04em;
}
.kpi-sub {
    color: var(--text-secondary);
    font-size: 13px;
    margin-top: 8px;
    line-height: 1.45;
}
.dim-card {
    padding: 18px 20px;
    margin-bottom: 14px;
}
.badge {
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    display: inline-block;
    margin-top: 12px;
    border: 1px solid rgba(148, 163, 184, 0.18);
}
.hero {
    padding: 32px;
    text-align: left;
}
.hero-title {
    font-size: 34px;
    line-height: 1.05;
    font-weight: 750;
    letter-spacing: -0.05em;
    margin-bottom: 10px;
}
.hero-copy {
    color: var(--text-secondary);
    font-size: 15px;
    line-height: 1.65;
    max-width: 72ch;
}
.hero-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px;
    margin-top: 18px;
}
.hero-chip {
    padding: 14px 16px;
    border-radius: 14px;
    background: rgba(248, 250, 252, 0.96);
    border: 1px solid var(--divider);
    color: var(--text-secondary);
    font-size: 13px;
}
.section-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    color: var(--text) !important;
    font-size: 24px;
    line-height: 1.2;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin: 6px 0 16px 0;
}
.section-title::after {
    content: "";
    height: 1px;
    flex: 1;
    background: linear-gradient(90deg, rgba(91, 140, 255, 0.28), rgba(148, 163, 184, 0.18));
}
.section-subtitle {
    color: var(--text-muted);
    font-size: 14px;
    margin-top: -8px;
    margin-bottom: 20px;
}
.stDataFrame, div[data-testid="stMetric"] {
    border: 1px solid var(--border);
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.94);
}
div[data-testid="stMetric"] {
    padding: 16px 18px;
    box-shadow: var(--shadow-sm);
}
div[data-testid="stMetricLabel"] {
    color: var(--text-muted);
}
div[data-testid="stMetricValue"] {
    color: var(--text);
    letter-spacing: -0.03em;
}
div[data-baseweb="tab-list"] {
    gap: 8px;
    background: transparent;
    margin-bottom: 10px;
}
button[data-baseweb="tab"] {
    background: rgba(248, 250, 252, 0.95);
    border: 1px solid var(--divider);
    border-radius: 999px;
    color: var(--text-secondary);
    padding: 10px 14px;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(91, 140, 255, 0.12);
    border-color: rgba(91, 140, 255, 0.30);
    color: #1d4ed8;
}
.stButton > button,
.stDownloadButton > button {
    width: 100%;
    height: 44px;
    border-radius: 14px;
    border: 1px solid rgba(91, 140, 255, 0.28);
    background: linear-gradient(180deg, rgba(91, 140, 255, 0.12), rgba(59, 130, 246, 0.08));
    color: #1e3a8a;
    font-weight: 650;
    transition: all 180ms ease;
    box-shadow: 0 10px 20px rgba(30, 64, 175, 0.08);
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);
    border-color: rgba(91, 140, 255, 0.42);
    background: linear-gradient(180deg, rgba(91, 140, 255, 0.18), rgba(59, 130, 246, 0.12));
}
.stButton > button:focus,
.stDownloadButton > button:focus,
div[data-baseweb="select"] *:focus,
input:focus, textarea:focus {
    box-shadow: 0 0 0 4px var(--ring) !important;
}
div[data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    border-radius: 14px !important;
    border: 1px solid var(--border) !important;
    background: rgba(255, 255, 255, 0.96) !important;
    color: var(--text) !important;
}
.stFileUploader,
.stSelectbox,
.stRadio,
.stSlider,
.stDownloadButton,
.stButton,
.stAlert,
.stDataFrame,
.stPlotlyChart {
    margin-bottom: 0.75rem;
}
.stRadio > div {
    gap: 10px;
}
[data-testid="stSidebar"] .stRadio label {
    background: rgba(248, 250, 252, 0.95);
    border: 1px solid rgba(91, 140, 255, 0.08);
    border-radius: 14px;
    padding: 10px 12px;
}
[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background: rgba(91, 140, 255, 0.10);
    border-color: rgba(91, 140, 255, 0.28);
}
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] .stFileUploader > div > div {
    background: rgba(255, 255, 255, 0.9) !important;
    border: 1px solid rgba(91, 140, 255, 0.14) !important;
}
.stAlert {
    border-radius: 16px;
    border: 1px solid var(--border);
}
.stCaption, .stMarkdown small {
    color: var(--text-muted) !important;
}
@media (max-width: 900px) {
    .block-container {
        padding-top: 1.25rem;
    }
    .topbar {
        flex-direction: column;
        align-items: flex-start;
    }
    .topbar-meta {
        text-align: left;
    }
    .hero-title {
        font-size: 28px;
    }
}
</style>
""", unsafe_allow_html=True)


def badge(status: str) -> str:
    colors = {"Excellent": ("#3fb950", "rgba(63,185,80,.15)"),
              "Good": ("#d29922", "rgba(210,153,34,.15)"),
              "Poor": ("#f85149", "rgba(248,81,73,.15)")}
    c, bg = colors.get(status, ("#8b949e", "rgba(139,148,158,.15)"))
    return f'<span class="badge" style="color:{c};background:{bg}">{status}</span>'


def kpi(label, value, sub=""):
    return (f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{sub}</div></div>')


def section_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-subtitle">{subtitle}</div>',
                    unsafe_allow_html=True)


def topbar(df, rel_data):
    if df is None or rel_data is None:
        meta = "Awaiting dataset"
    else:
        meta = (f"{len(df):,} rows · {len(df.columns):,} columns · "
                f"{rel_data['reliability_score']:.1f}% reliability")
    use_case = st.session_state.get("use_case", "Fraud Detection")
    st.markdown(
        f"""
        <div class="topbar">
            <div>
                <div class="topbar-title">Data Control Center</div>
                <div class="topbar-subtitle">
                    Enterprise-grade multi-dimensional data quality evaluation for {use_case}
                </div>
            </div>
            <div class="topbar-meta">
                Quality Assessment Engine<br>{meta}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Session state ───────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None
if "results" not in st.session_state:
    st.session_state.results = None
if "use_case" not in st.session_state:
    st.session_state.use_case = "Fraud Detection"

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-section-label">Dataset Workflow</div>',
                unsafe_allow_html=True)

    st.session_state.use_case = st.selectbox(
        "Purpose",
        ["Fraud Detection", "Credit Risk Detection"],
        index=0 if st.session_state.use_case == "Fraud Detection" else 1,
    )

    uploaded = st.file_uploader("Upload CSV or Excel dataset", type=["csv", "xls", "xlsx"])
    use_sample = st.button("Load sample dataset", width='stretch')

    st.markdown("---")
    st.markdown('<div class="sidebar-section-label">Navigation</div>',
                unsafe_allow_html=True)
    page = st.radio("Navigation", [
        "Overview",
        "Quality Analysis",
        "Reliability Score",
        "Predictive Degradation",
        "Visualizations",
        "Detailed Metrics",
        "Export Report",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.caption("Dimensions: Completeness · Accuracy · Consistency · "
               "Uniqueness · Class Balance · Label Quality")

# ── Load data ───────────────────────────────────────────────────────────────
def _build_sample(use_case: str):
    rng = np.random.default_rng(42)
    n = 600
    if use_case == "Fraud Detection":
        df = pd.DataFrame({
            "transaction_amount": rng.normal(2200, 1400, n).round(2),
            "transaction_hour": rng.integers(0, 24, n).astype(float),
            "merchant_risk_score": rng.integers(1, 100, n).astype(float),
            "device_change_count": rng.integers(0, 6, n).astype(float),
            "region": rng.choice(["North", "South", "East", "West"], n),
            "payment_channel": rng.choice(["Card", "UPI", "Wallet", "NetBanking"], n),
            "fraud": rng.choice([0, 1], n, p=[0.92, 0.08]),
        })
        df.loc[rng.choice(n, 35, replace=False), "transaction_amount"] = np.nan
        df.loc[rng.choice(n, 12, replace=False), "merchant_risk_score"] = np.nan
        df.loc[rng.choice(n, 10, replace=False), "transaction_amount"] = rng.normal(15000, 2500, 10)
    else:
        df = pd.DataFrame({
            "age": rng.integers(18, 75, n).astype(float),
            "income": rng.normal(55000, 18000, n).round(2),
            "credit_score": rng.integers(300, 850, n).astype(float),
            "loan_amount": rng.normal(15000, 7000, n).round(2),
            "region": rng.choice(["North", "South", "East", "West"], n),
            "default": rng.choice([0, 1], n, p=[0.85, 0.15]),
        })
        df.loc[rng.choice(n, 40, replace=False), "income"] = np.nan
        df.loc[rng.choice(n, 15, replace=False), "credit_score"] = np.nan
        df.loc[rng.choice(n, 8, replace=False), "loan_amount"] = rng.normal(90000, 5000, 8)
    df = pd.concat([df, df.iloc[:12]], ignore_index=True)
    return df


def _run_analysis(df: pd.DataFrame, use_case: str, label_col: Optional[str] = None):
    try:
        params = inspect.signature(A.run_full_analysis).parameters
        kwargs = {}
        if "use_case" in params:
            kwargs["use_case"] = use_case
        if "label_col" in params and label_col is not None:
            kwargs["label_col"] = label_col
        if kwargs:
            return A.run_full_analysis(df, **kwargs)
    except (TypeError, ValueError):
        pass
    return A.run_full_analysis(df)


def _read_uploaded_dataset(uploaded_file) -> pd.DataFrame:
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    file_name = (getattr(uploaded_file, "name", "") or "").lower()
    suffix = Path(file_name).suffix
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    buffer = BytesIO(raw_bytes)
    if suffix in {".xls", ".xlsx"}:
        engine = "openpyxl" if suffix == ".xlsx" else "xlrd"
        return pd.read_excel(buffer, engine=engine)
    return pd.read_csv(buffer)

if uploaded is not None:
    try:
        st.session_state.df = _read_uploaded_dataset(uploaded)
    except Exception as e:
        st.sidebar.error(f"Could not read the uploaded file: {e}")
elif use_sample:
    st.session_state.df = _build_sample(st.session_state.use_case)

df = st.session_state.df
if df is not None:
    target_options = ["Auto-detect"] + df.columns.astype(str).tolist()
    prev_target = st.session_state.get("target_col_override", "Auto-detect")
    if prev_target not in target_options:
        prev_target = "Auto-detect"
    with st.sidebar:
        target_choice = st.selectbox(
            "Target Column",
            target_options,
            index=target_options.index(prev_target),
            help="Auto-detected based on purpose; select a column manually to override.",
        )
        st.session_state.target_col_override = target_choice
    selected_target = None if target_choice == "Auto-detect" else target_choice
    st.session_state.results = _run_analysis(df, st.session_state.use_case, label_col=selected_target)
results = st.session_state.results
if results is None:
    analysis_context = {
        "use_case": st.session_state.get("use_case", "Fraud Detection"),
        "label_col": None,
        "scoped_columns": df.columns.tolist() if df is not None else [],
        "excluded_columns": [],
        "description": "",
    }
else:
    analysis_context = results.get("context", {
        "use_case": st.session_state.get("use_case", "Fraud Detection"),
        "label_col": None,
        "scoped_columns": df.columns.tolist() if df is not None else [],
        "excluded_columns": [],
        "description": "",
    })

# ── Empty state ─────────────────────────────────────────────────────────────
if df is None:
    topbar(df, None)
    st.markdown("""
    <div class="hero">
        <div class="hero-title">Premium data quality review for operational datasets</div>
        <div class="hero-copy">
            Upload a CSV or Excel file, or launch the built-in sample to evaluate a dataset across six
            enterprise quality dimensions and generate a unified reliability score designed
            for analysis, stakeholder reporting, and export.
        </div>
        <div class="hero-grid">
            <div class="hero-chip"><strong>Completeness</strong><br>Missing-value coverage and field-level visibility.</div>
            <div class="hero-chip"><strong>Accuracy</strong><br>Z-Score and IQR-based outlier detection.</div>
            <div class="hero-chip"><strong>Consistency</strong><br>Type, whitespace, and infinite-value checks.</div>
            <div class="hero-chip"><strong>Reliability Score</strong><br>AI-driven summary for executive-ready reporting.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.info("Use the left workspace panel to upload a CSV or Excel dataset, or load the sample dataset to begin.")
    st.stop()

rel_data = results.get("ensemble_reliability") if results else None
topbar(df, rel_data)

# ════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    section_header("Dataset Overview",
                   "High-level structure, data profile, and preview of the active dataset.")
    st.info(
        "Active mode: "
        f"{analysis_context['use_case']} | "
        f"Target column: {analysis_context['label_col'] or 'Not detected'} | "
        f"Scoped columns: {len(analysis_context['scoped_columns'])} of {len(df.columns)}"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Rows", f"{len(df):,}"), unsafe_allow_html=True)
    c2.markdown(kpi("Columns", f"{len(df.columns):,}"), unsafe_allow_html=True)
    c3.markdown(kpi("Total Cells", f"{df.shape[0]*df.shape[1]:,}"),
                unsafe_allow_html=True)
    if rel_data:
        val = f"{rel_data['reliability_score']:.1f}%"
        status = rel_data["predicted_class"]
    else:
        val, status = "N/A", "N/A"
    c4.markdown(kpi("Reliability Score", val, status), unsafe_allow_html=True)

    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### Column Data Types")
        dtypes = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Non-Null": df.notna().sum().values,
            "Unique": [df[c].nunique() for c in df.columns],
        })
        st.dataframe(dtypes, width='stretch', hide_index=True,
                     height=min(400, 40 + 35 * len(df.columns)))

    with right:
        st.markdown("#### Type Distribution")
        type_counts = df.dtypes.astype(str).value_counts()
        td = pd.DataFrame({"Data Type": type_counts.index,
                           "Count": type_counts.values})
        st.dataframe(td, width='stretch', hide_index=True)
        num_cols = len(df.select_dtypes(include=[np.number]).columns)
        st.markdown(kpi("Numeric Columns", num_cols,
                        f"{len(df.columns)-num_cols} non-numeric"),
                    unsafe_allow_html=True)

    st.markdown("#### Dataset Preview")
    n_prev = st.slider("Rows to preview", 5, 50, 10)
    st.dataframe(df.head(n_prev), width='stretch')

# ════════════════════════════════════════════════════════════════════════════
# PAGE: QUALITY ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Quality Analysis":
    section_header("Quality Analysis",
                   "Dimension-by-dimension review of integrity, balance, and reliability.")
    st.caption(
        f"Mode-specific analysis is currently scoped to: "
        f"{', '.join(analysis_context['scoped_columns'][:8])}"
        + (" ..." if len(analysis_context["scoped_columns"]) > 8 else "")
    )

    comp = results["completeness"]; acc = results["accuracy"]
    cons = results["consistency"]; uniq = results["uniqueness"]
    bal = results["class_balance"]; lq = results["label_quality"]

    # dimension score cards
    cols = st.columns(3)
    dims = [("Completeness", comp), ("Accuracy", acc), ("Consistency", cons),
            ("Uniqueness", uniq), ("Class Balance", bal), ("Label Quality", lq)]
    for i, (name, d) in enumerate(dims):
        with cols[i % 3]:
            st.markdown(
                f'<div class="dim-card"><div class="kpi-label">{name}</div>'
                f'<div class="kpi-value">{d["score_pct"]:.1f}%</div>'
                f'{badge(d["status"])}</div>', unsafe_allow_html=True)

    st.markdown("---")

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "Completeness", "Accuracy", "Consistency",
        "Uniqueness", "Class Balance", "Label Quality"])

    with t1:
        st.markdown(f"**Score: {comp['score_pct']:.1f}%** &nbsp; "
                    f"{badge(comp['status'])}", unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric("Total Missing", f"{comp['total_missing']:,}")
        b.metric("Missing Rate", f"{comp['missing_rate']:.2f}%")
        c.metric("Cols w/ Missing", comp["columns_with_missing"])
        st.dataframe(comp["detail"], width='stretch', hide_index=True)

    with t2:
        st.markdown(f"**Score: {acc['score_pct']:.1f}%** &nbsp; "
                    f"{badge(acc['status'])}", unsafe_allow_html=True)
        st.caption("Outliers detected using Z-Score (>3σ) and IQR (1.5× rule).")
        a, b, c = st.columns(3)
        a.metric("Z-Score Outliers", f"{acc['total_outliers_zscore']:,}")
        b.metric("IQR Outliers", f"{acc['total_outliers_iqr']:,}")
        c.metric("Numeric Columns", len(acc["numeric_cols"]))
        if not acc["detail"].empty:
            st.dataframe(acc["detail"], width='stretch', hide_index=True)
        else:
            st.info("No numeric columns available for outlier analysis.")

    with t3:
        st.markdown(f"**Score: {cons['score_pct']:.1f}%** &nbsp; "
                    f"{badge(cons['status'])}", unsafe_allow_html=True)
        st.caption("Checks for mixed types, whitespace padding, and infinite values.")
        a, b = st.columns(2)
        a.metric("Total Issues", f"{cons['total_issues']:,}")
        b.metric("Columns w/ Issues", cons["columns_with_issues"])
        st.dataframe(cons["detail"], width='stretch', hide_index=True)

    with t4:
        st.markdown(f"**Score: {uniq['score_pct']:.1f}%** &nbsp; "
                    f"{badge(uniq['status'])}", unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric("Duplicate Rows", f"{uniq['duplicate_rows']:,}")
        b.metric("Duplicate Rate", f"{uniq['duplicate_rate']:.2f}%")
        c.metric("Unique Rows", f"{uniq['unique_rows']:,}")
        st.dataframe(uniq["detail"], width='stretch', hide_index=True)

    with t5:
        st.markdown(f"**Score: {bal['score_pct']:.1f}%** &nbsp; "
                    f"{badge(bal['status'])}", unsafe_allow_html=True)
        st.caption(bal["message"])
        if bal["label_col"]:
            a, b, c = st.columns(3)
            a.metric("Label Column", str(bal["label_col"]))
            b.metric("Classes", bal["n_classes"])
            c.metric("Imbalance Ratio", bal["imbalance_ratio"])
            if not bal["detail"].empty:
                st.dataframe(bal["detail"], width='stretch',
                             hide_index=True)
        else:
            st.info("No suitable target/label column detected.")

    with t6:
        st.markdown(f"**Score: {lq['score_pct']:.1f}%** &nbsp; "
                    f"{badge(lq['status'])}", unsafe_allow_html=True)
        st.caption(lq["message"] + " — noise estimated from identical "
                   "feature rows with conflicting labels.")
        if lq["label_col"]:
            a, b, c = st.columns(3)
            a.metric("Noisy Labels", lq["n_noisy_labels"])
            b.metric("Noise Rate", f"{lq['noise_rate']:.2f}%")
            c.metric("Missing Labels", lq["n_missing_labels"])
            if not lq["detail"].empty:
                st.dataframe(lq["detail"], width='stretch',
                             hide_index=True)
        else:
            st.info("No suitable label column detected.")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: RELIABILITY SCORE (Objective 2)
# ════════════════════════════════════════════════════════════════════════════
elif page == "Reliability Score":
    section_header("AI Reliability Estimator",
                   "Ensemble model prediction for dataset reliability using Random Forest, Gradient Boosting, and Logistic Regression.")

    rel_data = results.get("ensemble_reliability")
    if not rel_data:
        st.warning("Reliability model data is not available. Please ensure the ensemble model is trained and check for errors.")
    else:
        left, rc = st.columns([1, 1.2])
        
        with left:
            st.plotly_chart(
                V.plot_reliability_gauge(
                    rel_data["reliability_score"], 
                    rel_data["predicted_class"],
                    rel_data["predicted_class_color"]
                ),
                width='stretch'
            )
            st.markdown(
                f'<div class="hero"><div class="kpi-label">Predicted Reliability Level</div>'
                f'<div style="font-size:34px;font-weight:800;'
                f'color:{rel_data["predicted_class_color"]}">{rel_data["predicted_class"]}</div>'
                f'<div class="kpi-sub">Confidence: {rel_data["confidence"]}%</div></div>',
                unsafe_allow_html=True
            )
            
            st.markdown("#### Class Probabilities")
            st.plotly_chart(
                V.plot_class_probabilities(rel_data["class_probabilities"]),
                width='stretch'
            )
            
        with rc:
            st.markdown("#### Individual Estimator Votes")
            st.plotly_chart(
                V.plot_estimator_votes(rel_data["individual_predictions"]),
                width='stretch'
            )
            
            st.markdown("#### Feature Influence (Risk Contribution)")
            st.plotly_chart(
                V.plot_feature_importance(rel_data["feature_contributions"]),
                width='stretch'
            )

# ════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICTIVE ML DEGRADATION (Objective 3)
# ════════════════════════════════════════════════════════════════════════════
elif page == "Predictive Degradation":
    section_header("Predictive ML Performance Degradation",
                   "AI estimation of current performance, corrected performance, and the recoverable gap.")

    deg_data = results.get("predictive_degradation")
    if not deg_data:
        st.warning("Predictive Degradation data is not available. Please ensure the predictive model is trained and there are no errors.")
    else:
        current_perf = deg_data.get("current_performance_pct", 0.0)
        corrected_perf = deg_data.get("corrected_performance_pct", deg_data.get("estimated_final_performance", 0.0))
        gap = deg_data.get("performance_gap_pct", deg_data.get("estimated_degradation_pct", 0.0))
        conf = deg_data["confidence_score"]
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f'<div class="kpi-card" style="border-top: 4px solid #ef4444;">'
                f'<div class="kpi-label">Current Performance</div>'
                f'<div class="kpi-value" style="color:#ef4444">{current_perf:.1f}%</div>'
                f'<div class="kpi-sub">Before correcting the shown faults</div>'
                f'</div>', unsafe_allow_html=True
            )
        with c2:
            st.markdown(
                f'<div class="kpi-card" style="border-top: 4px solid #8b5cf6;">'
                f'<div class="kpi-label">Expected Performance After Fixes</div>'
                f'<div class="kpi-value" style="color:#8b5cf6">{corrected_perf:.1f}%</div>'
                f'<div class="kpi-sub">If all detected faults are corrected</div>'
                f'</div>', unsafe_allow_html=True
            )
        with c3:
            st.markdown(
                f'<div class="kpi-card" style="border-top: 4px solid #3b82f6;">'
                f'<div class="kpi-label">Performance Gap</div>'
                f'<div class="kpi-value" style="color:#3b82f6">{gap:.1f}%</div>'
                f'<div class="kpi-sub">Recovery between current and corrected states</div>'
                f'</div>', unsafe_allow_html=True
            )

        st.markdown(
            f"<div class='section-note'>"
            f"Current performance is the model estimate before correction. "
            f"Corrected performance is the estimate after all shown faults are fixed. "
            f"The gap is the difference between those two states."
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="kpi-card" style="border-top: 4px solid #3b82f6; margin-top: 0.75rem;">'
            f'<div class="kpi-label">Estimation Confidence</div>'
            f'<div class="kpi-value" style="color:#3b82f6">{conf:.1f}%</div>'
            f'<div class="kpi-sub">Prediction confidence span</div>'
            f'</div>', unsafe_allow_html=True
        )
        
        st.markdown("#### Degradation Feature Contributions (XAI)")
        st.plotly_chart(V.plot_degradation_impacts(deg_data["feature_impacts"]), width='stretch')
        
        if "curve_data" in deg_data:
            st.markdown("#### Performance Recovery Curve")
            st.plotly_chart(V.plot_simulated_degradation_curve(deg_data["curve_data"]), width='stretch')
            st.info("This plot starts at the current performance estimated from the reliability score and moves toward the corrected performance expected after the detected faults are fixed.")
        else:
            st.info("The AI estimates the current performance from the reliability score, then projects the corrected performance after fixing the shown faults.")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: VISUALIZATIONS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Visualizations":
    section_header("Visualizations",
                   "Visual evidence for missingness, outliers, class balance, and score distribution.")

    c1, c2 = st.columns(2)
    with c1:
        dim_scores = {
            "Completeness": results["completeness"]["score"] * 100,
            "Accuracy": results["accuracy"]["score"] * 100,
            "Consistency": results["consistency"]["score"] * 100,
            "Uniqueness": results["uniqueness"]["score"] * 100,
            "Class Balance": results["class_balance"]["score"] * 100,
            "Label Quality": results["label_quality"]["score"] * 100,
        }
        st.plotly_chart(V.plot_radar_chart(dim_scores), width='stretch')
    with c2:
        bal = results["class_balance"]
        st.plotly_chart(
            V.plot_class_distribution(bal["class_counts"],
                                      bal["label_col"] or "N/A"),
            width='stretch')

    st.plotly_chart(V.plot_missing_heatmap(df), width='stretch')
    st.plotly_chart(V.plot_outliers(df, results["accuracy"]["outlier_data"]),
                    width='stretch')

# ════════════════════════════════════════════════════════════════════════════
# PAGE: DETAILED METRICS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Detailed Metrics":
    section_header("Detailed Metrics Panel",
                   "Granular tables and KPI summaries for operational review and audit readiness.")

    comp = results["completeness"]; acc = results["accuracy"]
    uniq = results["uniqueness"]; bal = results["class_balance"]
    lq = results["label_quality"]

    r1 = st.columns(4)
    r1[0].markdown(kpi("Missing Values", f"{comp['total_missing']:,}",
                       f"{comp['missing_rate']:.2f}% of cells"),
                   unsafe_allow_html=True)
    r1[1].markdown(kpi("Duplicate Records", f"{uniq['duplicate_rows']:,}",
                       f"{uniq['duplicate_rate']:.2f}% of rows"),
                   unsafe_allow_html=True)
    r1[2].markdown(kpi("IQR Outliers", f"{acc['total_outliers_iqr']:,}",
                       f"Z-Score: {acc['total_outliers_zscore']:,}"),
                   unsafe_allow_html=True)
    r1[3].markdown(kpi("Classes", bal["n_classes"],
                       f"Imbalance {bal['imbalance_ratio']}"),
                   unsafe_allow_html=True)

    st.markdown("####  ")
    st.markdown("#### Missing Values (per column)")
    st.dataframe(comp["detail"], width='stretch', hide_index=True)

    st.markdown("#### Outliers (per numeric column)")
    if not acc["detail"].empty:
        st.dataframe(acc["detail"], width='stretch', hide_index=True)
    else:
        st.info("No numeric columns.")

    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("#### Class Distribution")
        if not bal["detail"].empty:
            st.dataframe(bal["detail"], width='stretch', hide_index=True)
        else:
            st.info("No label column detected.")
    with cc2:
        st.markdown("#### Label Statistics")
        if not lq["detail"].empty:
            st.dataframe(lq["detail"], width='stretch', hide_index=True)
            st.caption(f"Noisy labels: {lq['n_noisy_labels']} · "
                       f"Missing labels: {lq['n_missing_labels']}")
        else:
            st.info("No label column detected.")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: EXPORT
# ════════════════════════════════════════════════════════════════════════════
elif page == "Export Report":
    section_header("Export Report",
                   "Generate stakeholder-ready exports without changing the current analysis workflow.")
    st.write("Download the complete data quality assessment report.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div style='font-size: 18px; font-weight: bold;'>PDF Report</div>", unsafe_allow_html=True)
        st.caption("Formatted multi-section report with scores and tables.")
        import importlib
        importlib.reload(E)
        pdf_bytes = E.export_to_pdf(df, results)
        st.download_button("Download PDF", data=pdf_bytes,
                           file_name=f"DQI_Report_{ts}.pdf",
                           mime="application/pdf", width='stretch')

    with c2:
        st.markdown("<div style='font-size: 18px; font-weight: bold;'>CSV Report</div>", unsafe_allow_html=True)
        st.caption("Structured tabular export of all metrics.")
        csv_bytes = E.export_to_csv(df, results)
        st.download_button("Download CSV", data=csv_bytes,
                           file_name=f"DQI_Report_{ts}.csv",
                           mime="text/csv", width='stretch')

    st.markdown("---")
    st.markdown("#### Report Summary")
    if rel_data:
        ov_val = f"{rel_data['reliability_score']:.1f}%"
        ov_status = rel_data['predicted_class']
    else:
        ov_val, ov_status = "N/A", "N/A"

    summary = pd.DataFrame({
        "Metric": ["Dataset Reliability", "Status", "Rows", "Columns",
                   "Missing Values", "Duplicate Rows", "IQR Outliers"],
        "Value": [ov_val, ov_status,
                  f"{len(df):,}", len(df.columns),
                  f"{results['completeness']['total_missing']:,}",
                  f"{results['uniqueness']['duplicate_rows']:,}",
                  f"{results['accuracy']['total_outliers_iqr']:,}"],
    })
    st.dataframe(summary, width='stretch', hide_index=True)
