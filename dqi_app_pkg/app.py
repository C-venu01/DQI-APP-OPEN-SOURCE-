"""
Data Quality Intelligence - Phase 1
Multi-Dimensional Data Quality Evaluation
Streamlit dashboard.  Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

from modules import analysis as A
from modules import visualization as V
from modules import export as E

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Data Quality Intelligence - Phase 1",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom dark theme CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background-color: #0d1117; }
section[data-testid="stSidebar"] { background-color: #161b22;
    border-right: 1px solid #21262d; }
h1, h2, h3, h4, h5, h6 { color: #e6edf3 !important; }
p, span, label, div { color: #e6edf3; }
.kpi-card {
    background: #161b22; border: 1px solid #21262d; border-radius: 12px;
    padding: 18px 20px; text-align: left; height: 100%;
}
.kpi-label { color: #8b949e; font-size: 13px; font-weight: 500;
    text-transform: uppercase; letter-spacing: .04em; margin-bottom: 6px; }
.kpi-value { color: #e6edf3; font-size: 30px; font-weight: 700; line-height: 1.1; }
.kpi-sub { color: #8b949e; font-size: 12px; margin-top: 4px; }
.dim-card {
    background: #161b22; border: 1px solid #21262d; border-radius: 12px;
    padding: 16px 18px; margin-bottom: 8px;
}
.badge { padding: 3px 12px; border-radius: 20px; font-size: 12px;
    font-weight: 600; display: inline-block; }
.hero {
    background: #161b22; border: 1px solid #21262d; border-radius: 16px;
    padding: 28px; text-align: center;
}
.stDataFrame { border: 1px solid #21262d; border-radius: 8px; }
div[data-testid="stMetric"] {
    background: #161b22; border: 1px solid #21262d; border-radius: 12px;
    padding: 14px 18px;
}
.section-title { color:#58a6ff !important; font-size:22px; font-weight:700;
    margin: 4px 0 14px 0; border-bottom:1px solid #21262d; padding-bottom:8px; }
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


# ── Session state ───────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None
if "results" not in st.session_state:
    st.session_state.results = None

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Data Quality Intelligence")
    st.caption("Phase 1 · Multi-Dimensional Evaluation")
    st.markdown("---")

    uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
    use_sample = st.button("Load sample dataset", use_container_width=True)

    st.markdown("---")
    page = st.radio("Navigation", [
        "🏠 Overview",
        "🔍 Quality Analysis",
        "❤️ Health Score",
        "📈 Visualizations",
        "📋 Detailed Metrics",
        "📤 Export Report",
    ])
    st.markdown("---")
    st.caption("Six dimensions: Completeness · Accuracy · Consistency · "
               "Uniqueness · Class Balance · Label Quality")

# ── Load data ───────────────────────────────────────────────────────────────
def _build_sample():
    rng = np.random.default_rng(42)
    n = 600
    df = pd.DataFrame({
        "age": rng.integers(18, 75, n).astype(float),
        "income": rng.normal(55000, 18000, n).round(2),
        "credit_score": rng.integers(300, 850, n).astype(float),
        "loan_amount": rng.normal(15000, 7000, n).round(2),
        "region": rng.choice(["North", "South", "East", "West"], n),
        "default": rng.choice([0, 1], n, p=[0.85, 0.15]),
    })
    # inject quality issues
    df.loc[rng.choice(n, 40, replace=False), "income"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "credit_score"] = np.nan
    df.loc[rng.choice(n, 8, replace=False), "loan_amount"] = rng.normal(90000, 5000, 8)
    df = pd.concat([df, df.iloc[:12]], ignore_index=True)  # duplicates
    return df

if uploaded is not None:
    try:
        st.session_state.df = pd.read_csv(uploaded)
        st.session_state.results = A.run_full_analysis(st.session_state.df)
    except Exception as e:
        st.sidebar.error(f"Could not read CSV: {e}")
elif use_sample:
    st.session_state.df = _build_sample()
    st.session_state.results = A.run_full_analysis(st.session_state.df)

df = st.session_state.df
results = st.session_state.results

# ── Empty state ─────────────────────────────────────────────────────────────
if df is None:
    st.markdown("# Data Quality Intelligence")
    st.markdown("### Phase 1 — Multi-Dimensional Data Quality Evaluation")
    st.info("👈 Upload a CSV dataset or load the sample dataset from the sidebar "
            "to begin the analysis.")
    st.markdown("""
This dashboard evaluates a dataset across **six quality dimensions** and produces
a unified **Dataset Health Score**:

- **Completeness** — missing value analysis
- **Accuracy** — Z-Score & IQR outlier detection
- **Consistency** — type / format checks
- **Uniqueness** — duplicate detection
- **Class Balance** — entropy-based balance of the target column
- **Label Quality** — label noise estimation
""")
    st.stop()

health = results["health"]

# ════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
if page.startswith("🏠"):
    st.markdown('<div class="section-title">Dataset Overview</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Rows", f"{len(df):,}"), unsafe_allow_html=True)
    c2.markdown(kpi("Columns", f"{len(df.columns):,}"), unsafe_allow_html=True)
    c3.markdown(kpi("Total Cells", f"{df.shape[0]*df.shape[1]:,}"),
                unsafe_allow_html=True)
    c4.markdown(kpi("Health Score", f"{health['overall_score']:.1f}%",
                    health["status"]), unsafe_allow_html=True)

    st.markdown("####  ")
    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### Column Data Types")
        dtypes = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Non-Null": df.notna().sum().values,
            "Unique": [df[c].nunique() for c in df.columns],
        })
        st.dataframe(dtypes, use_container_width=True, hide_index=True,
                     height=min(400, 40 + 35 * len(df.columns)))

    with right:
        st.markdown("#### Type Distribution")
        type_counts = df.dtypes.astype(str).value_counts()
        td = pd.DataFrame({"Data Type": type_counts.index,
                           "Count": type_counts.values})
        st.dataframe(td, use_container_width=True, hide_index=True)
        num_cols = len(df.select_dtypes(include=[np.number]).columns)
        st.markdown(kpi("Numeric Columns", num_cols,
                        f"{len(df.columns)-num_cols} non-numeric"),
                    unsafe_allow_html=True)

    st.markdown("#### Dataset Preview")
    n_prev = st.slider("Rows to preview", 5, 50, 10)
    st.dataframe(df.head(n_prev), use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE: QUALITY ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
elif page.startswith("🔍"):
    st.markdown('<div class="section-title">Quality Analysis</div>',
                unsafe_allow_html=True)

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
        st.dataframe(comp["detail"], use_container_width=True, hide_index=True)

    with t2:
        st.markdown(f"**Score: {acc['score_pct']:.1f}%** &nbsp; "
                    f"{badge(acc['status'])}", unsafe_allow_html=True)
        st.caption("Outliers detected using Z-Score (>3σ) and IQR (1.5× rule).")
        a, b, c = st.columns(3)
        a.metric("Z-Score Outliers", f"{acc['total_outliers_zscore']:,}")
        b.metric("IQR Outliers", f"{acc['total_outliers_iqr']:,}")
        c.metric("Numeric Columns", len(acc["numeric_cols"]))
        if not acc["detail"].empty:
            st.dataframe(acc["detail"], use_container_width=True, hide_index=True)
        else:
            st.info("No numeric columns available for outlier analysis.")

    with t3:
        st.markdown(f"**Score: {cons['score_pct']:.1f}%** &nbsp; "
                    f"{badge(cons['status'])}", unsafe_allow_html=True)
        st.caption("Checks for mixed types, whitespace padding, and infinite values.")
        a, b = st.columns(2)
        a.metric("Total Issues", f"{cons['total_issues']:,}")
        b.metric("Columns w/ Issues", cons["columns_with_issues"])
        st.dataframe(cons["detail"], use_container_width=True, hide_index=True)

    with t4:
        st.markdown(f"**Score: {uniq['score_pct']:.1f}%** &nbsp; "
                    f"{badge(uniq['status'])}", unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric("Duplicate Rows", f"{uniq['duplicate_rows']:,}")
        b.metric("Duplicate Rate", f"{uniq['duplicate_rate']:.2f}%")
        c.metric("Unique Rows", f"{uniq['unique_rows']:,}")
        st.dataframe(uniq["detail"], use_container_width=True, hide_index=True)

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
                st.dataframe(bal["detail"], use_container_width=True,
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
                st.dataframe(lq["detail"], use_container_width=True,
                             hide_index=True)
        else:
            st.info("No suitable label column detected.")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: HEALTH SCORE
# ════════════════════════════════════════════════════════════════════════════
elif page.startswith("❤️"):
    st.markdown('<div class="section-title">Overall Dataset Health Score</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1, 1.2])
    with left:
        st.plotly_chart(
            V.plot_gauge(health["overall_score"], health["status"],
                         health["status_color"]),
            use_container_width=True)
        st.markdown(
            f'<div class="hero"><div class="kpi-label">Overall Status</div>'
            f'<div style="font-size:34px;font-weight:800;'
            f'color:{health["status_color"]}">{health["status"]}</div>'
            f'<div class="kpi-sub">Weighted across six dimensions</div></div>',
            unsafe_allow_html=True)

    with right:
        st.plotly_chart(V.plot_radar_chart(health["dimension_scores"]),
                        use_container_width=True)

    st.markdown("#### Dimension Breakdown")
    st.plotly_chart(V.plot_dimension_bars(health["dimension_scores"]),
                    use_container_width=True)

    breakdown = pd.DataFrame({
        "Dimension": list(health["dimension_scores"].keys()),
        "Score (%)": list(health["dimension_scores"].values()),
        "Weight (%)": [w * 100 for w in health["weights"].values()],
        "Contribution": [round(s * w, 2) for s, w in zip(
            health["dimension_scores"].values(), health["weights"].values())],
        "Status": [A._status(s) for s in health["dimension_scores"].values()],
    })
    st.dataframe(breakdown, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE: VISUALIZATIONS
# ════════════════════════════════════════════════════════════════════════════
elif page.startswith("📈"):
    st.markdown('<div class="section-title">Visualizations</div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(V.plot_radar_chart(health["dimension_scores"]),
                        use_container_width=True)
    with c2:
        bal = results["class_balance"]
        st.plotly_chart(
            V.plot_class_distribution(bal["class_counts"],
                                      bal["label_col"] or "N/A"),
            use_container_width=True)

    st.plotly_chart(V.plot_missing_heatmap(df), use_container_width=True)
    st.plotly_chart(V.plot_outliers(df, results["accuracy"]["outlier_data"]),
                    use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# PAGE: DETAILED METRICS
# ════════════════════════════════════════════════════════════════════════════
elif page.startswith("📋"):
    st.markdown('<div class="section-title">Detailed Metrics Panel</div>',
                unsafe_allow_html=True)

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
    st.dataframe(comp["detail"], use_container_width=True, hide_index=True)

    st.markdown("#### Outliers (per numeric column)")
    if not acc["detail"].empty:
        st.dataframe(acc["detail"], use_container_width=True, hide_index=True)
    else:
        st.info("No numeric columns.")

    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("#### Class Distribution")
        if not bal["detail"].empty:
            st.dataframe(bal["detail"], use_container_width=True, hide_index=True)
        else:
            st.info("No label column detected.")
    with cc2:
        st.markdown("#### Label Statistics")
        if not lq["detail"].empty:
            st.dataframe(lq["detail"], use_container_width=True, hide_index=True)
            st.caption(f"Noisy labels: {lq['n_noisy_labels']} · "
                       f"Missing labels: {lq['n_missing_labels']}")
        else:
            st.info("No label column detected.")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: EXPORT
# ════════════════════════════════════════════════════════════════════════════
elif page.startswith("📤"):
    st.markdown('<div class="section-title">Export Report</div>',
                unsafe_allow_html=True)
    st.write("Download the complete Phase 1 quality assessment report.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 📄 PDF Report")
        st.caption("Formatted multi-section report with scores and tables.")
        pdf_bytes = E.export_to_pdf(df, results)
        st.download_button("Download PDF", data=pdf_bytes,
                           file_name=f"DQI_Phase1_Report_{ts}.pdf",
                           mime="application/pdf", use_container_width=True)

    with c2:
        st.markdown("#### 📑 CSV Report")
        st.caption("Structured tabular export of all metrics.")
        csv_bytes = E.export_to_csv(df, results)
        st.download_button("Download CSV", data=csv_bytes,
                           file_name=f"DQI_Phase1_Report_{ts}.csv",
                           mime="text/csv", use_container_width=True)

    st.markdown("---")
    st.markdown("#### Report Summary")
    summary = pd.DataFrame({
        "Metric": ["Overall Health Score", "Status", "Rows", "Columns",
                   "Missing Values", "Duplicate Rows", "IQR Outliers"],
        "Value": [f"{health['overall_score']:.1f}%", health["status"],
                  f"{len(df):,}", len(df.columns),
                  f"{results['completeness']['total_missing']:,}",
                  f"{results['uniqueness']['duplicate_rows']:,}",
                  f"{results['accuracy']['total_outliers_iqr']:,}"],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)
