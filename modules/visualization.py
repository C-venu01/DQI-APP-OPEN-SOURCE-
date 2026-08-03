"""
Phase 1 & 2 - Visualization Module
Light-theme Plotly charts for all quality dimensions + ensemble reliability.
"""

import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import Dict

BG = "#f8fafc"; CARD = "#ffffff"; CARD2 = "#f1f5f9"; BORDER = "#dbe4f0"
TXT = "#0f172a"; TXT2 = "#64748b"; BLUE = "#5b8cff"; GREEN = "#22c55e"
YELLOW = "#f59e0b"; RED = "#ef4444"; PURPLE = "#8b5cf6"; ORANGE = "#f97316"
TEAL = "#14b8a6"

PALETTE = [BLUE, GREEN, YELLOW, RED, PURPLE, ORANGE, TEAL, "#e3b341"]

BASE_LAYOUT = dict(
    paper_bgcolor=CARD, plot_bgcolor=CARD,
    font=dict(color=TXT, family="Inter, Segoe UI, Arial, sans-serif", size=12),
)
DEFAULT_MARGIN = dict(l=50, r=30, t=60, b=50)

AXIS = dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER,
            tickfont=dict(color=TXT2, size=11), title_font=dict(color=TXT2))


def plot_radar_chart(dimension_scores: Dict[str, float]) -> go.Figure:
    cats = list(dimension_scores.keys())
    vals = [round(v, 1) for v in dimension_scores.values()]
    cats_c = cats + [cats[0]]
    vals_c = vals + [vals[0]]

    fig = go.Figure()
    for threshold, col, label in [
        (60, "rgba(239,68,68,0.06)", "Poor / Good (60)"),
        (80, "rgba(34,197,94,0.06)", "Good / Excellent (80)"),
    ]:
        fig.add_trace(go.Scatterpolar(
            r=[threshold] * len(cats_c), theta=cats_c, fill="toself",
            fillcolor=col,
            line=dict(color=col.replace("0.07", "0.4").replace("0.08", "0.4"),
                      width=1, dash="dot"),
            name=label, showlegend=True, hoverinfo="skip"))

    fig.add_trace(go.Scatterpolar(
        r=vals_c, theta=cats_c, fill="toself",
        fillcolor="rgba(91,140,255,0.18)",
        line=dict(color=BLUE, width=2.5), marker=dict(size=7, color=BLUE),
        name="Quality Score",
        hovertemplate="<b>%{theta}</b><br>Score: <b>%{r:.1f}%</b><extra></extra>"))

    fig.update_layout(
        **BASE_LAYOUT,
        polar=dict(
            bgcolor=CARD2,
            radialaxis=dict(range=[0, 100], visible=True, ticksuffix="%",
                            tickvals=[20, 40, 60, 80, 100], gridcolor=BORDER,
                            linecolor=BORDER, tickfont=dict(color=TXT2, size=9)),
            angularaxis=dict(gridcolor=BORDER, linecolor=BORDER,
                             tickfont=dict(color=TXT, size=12))),
        legend=dict(font=dict(color=TXT2, size=10), bgcolor=CARD,
                    bordercolor=BORDER, borderwidth=1, orientation="h",
                    yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        height=480, margin=DEFAULT_MARGIN,
        title=dict(text="Quality Dimensions - Radar Overview",
                   font=dict(color=TXT, size=15), x=0.5))
    return fig


def plot_missing_heatmap(df: pd.DataFrame, max_rows: int = 120) -> go.Figure:
    sample = df.head(max_rows)
    matrix = sample.isnull().astype(int)
    colorscale = [[0.0, "#dbeafe"], [1.0, "#ef4444"]]

    fig = go.Figure(go.Heatmap(
        z=matrix.T.values, x=list(range(len(sample))),
        y=matrix.columns.tolist(), colorscale=colorscale, showscale=True,
        colorbar=dict(title=dict(text="Status", font=dict(color=TXT2)),
                      tickvals=[0, 1], ticktext=["Present", "Missing"],
                      tickfont=dict(color=TXT2), bgcolor=CARD, bordercolor=BORDER),
        hovertemplate="<b>Row %{x}</b> | <b>%{y}</b><br>Status: <b>%{text}</b><extra></extra>",
        text=[["Missing" if v else "Present" for v in row] for row in matrix.T.values]))

    n_shown = len(sample)
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"Missing Value Pattern  (first {n_shown} rows)",
                   font=dict(color=TXT, size=15), x=0),
        xaxis=dict(title="Row Index", **AXIS),
        yaxis=dict(title="Column", autorange="reversed", **AXIS),
        height=max(280, min(600, len(df.columns) * 28 + 100)),
        margin=dict(l=140, r=40, t=60, b=50))
    return fig


def plot_class_distribution(class_counts: pd.Series, label_col: str) -> go.Figure:
    if class_counts is None or len(class_counts) == 0:
        fig = go.Figure()
        fig.update_layout(**BASE_LAYOUT, height=300,
                          title=dict(text="No class data available",
                                     font=dict(color=TXT)))
        return fig

    classes = [str(c) for c in class_counts.index]
    counts = class_counts.values
    pcts = counts / counts.sum() * 100
    cols = (PALETTE * (len(classes) // len(PALETTE) + 1))[:len(classes)]
    ideal = counts.sum() / len(classes)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=classes, y=counts,
        marker=dict(color=cols, line=dict(color=BORDER, width=1)),
        text=[f"{p:.1f}%" for p in pcts], textposition="outside",
        textfont=dict(color=TXT2, size=11),
        hovertemplate="<b>Class: %{x}</b><br>Count: %{y:,}<br>Share: %{text}<extra></extra>",
        name="Count"))
    fig.add_hline(y=ideal, line_dash="dash", line_color=GREEN, line_width=1.5,
                  annotation_text=f"Ideal ({ideal:,.0f})",
                  annotation_font_color=GREEN, annotation_font_size=11)
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"Class Distribution - <i>{label_col}</i>",
                   font=dict(color=TXT, size=15), x=0),
        xaxis=dict(title="Class", **AXIS), yaxis=dict(title="Count", **AXIS),
        height=400, bargap=0.35, showlegend=False, margin=DEFAULT_MARGIN)
    return fig


def plot_outliers(df: pd.DataFrame, outlier_data: Dict, max_cols: int = 8) -> go.Figure:
    if not outlier_data:
        fig = go.Figure()
        fig.update_layout(**BASE_LAYOUT, height=300,
                          title=dict(text="No numeric columns found",
                                     font=dict(color=TXT)))
        return fig

    cols = list(outlier_data.keys())[:max_cols]
    fig = go.Figure()
    for i, col in enumerate(cols):
        color = PALETTE[i % len(PALETTE)]
        data = outlier_data[col]
        fig.add_trace(go.Box(
            y=data["values"], name=col,
            marker=dict(color=color, outliercolor=RED, size=3,
                        line=dict(color=RED, width=1)),
            line=dict(color=color, width=1.5),
            fillcolor=color.replace("ff", "33") if len(color) == 7 else color,
            boxpoints="outliers",
            hovertemplate=f"<b>{col}</b><br>%{{y:.4f}}<extra></extra>"))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Outlier Detection - Box Plots (IQR method)",
                   font=dict(color=TXT, size=15), x=0),
        yaxis=dict(title="Value", **AXIS), xaxis=dict(**AXIS),
        height=450, showlegend=False, margin=DEFAULT_MARGIN)
    return fig


def plot_dimension_bars(dimension_scores: Dict[str, float]) -> go.Figure:
    dims = list(dimension_scores.keys())
    vals = [round(v, 1) for v in dimension_scores.values()]
    cols = [GREEN if v >= 80 else (YELLOW if v >= 60 else RED) for v in vals]

    fig = go.Figure(go.Bar(
        x=vals, y=dims, orientation="h",
        marker=dict(color=cols),
        text=[f"{v:.1f}%" for v in vals], textposition="outside",
        textfont=dict(color=TXT2, size=11),
        hovertemplate="<b>%{y}</b><br>Score: <b>%{x:.1f}%</b><extra></extra>"))
    fig.add_vline(x=60, line_dash="dot", line_color=YELLOW, line_width=1.2,
                  annotation_text="Good (60%)", annotation_font_color=YELLOW,
                  annotation_font_size=10)
    fig.add_vline(x=80, line_dash="dot", line_color=GREEN, line_width=1.2,
                  annotation_text="Excellent (80%)", annotation_font_color=GREEN,
                  annotation_font_size=10)
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Dimension Score Summary",
                   font=dict(color=TXT, size=15), x=0),
        xaxis=dict(range=[0, 115], title="Score (%)", **AXIS),
        yaxis=dict(**AXIS), height=360, showlegend=False, margin=DEFAULT_MARGIN)
    return fig


def plot_gauge(score: float, status: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, domain={"x": [0, 1], "y": [0, 1]},
        number={"suffix": "%",
                "font": {"color": color, "size": 50, "family": "Inter, Arial"}},
        gauge={
            "axis": {"range": [0, 100], "tickfont": {"color": TXT2, "size": 10},
                     "tickcolor": BORDER, "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.22}, "bgcolor": CARD2,
            "bordercolor": BORDER, "borderwidth": 1,
            "steps": [
                {"range": [0, 60], "color": "rgba(239,68,68,0.10)"},
                {"range": [60, 80], "color": "rgba(245,158,11,0.10)"},
                {"range": [80, 100], "color": "rgba(34,197,94,0.10)"}],
            "threshold": {"line": {"color": color, "width": 3},
                          "thickness": 0.82, "value": score}},
        title={"text": f"<b>{status}</b>", "font": {"color": color, "size": 20}}))
    fig.update_layout(**BASE_LAYOUT, height=290,
                      margin=dict(l=20, r=20, t=50, b=10))
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# OBJECTIVE 2 — Ensemble Reliability Visualizations
# ═══════════════════════════════════════════════════════════════════════════════

def plot_reliability_gauge(score: float, predicted_class: str,
                           color: str) -> go.Figure:
    """Gauge chart for the unified reliability score."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, domain={"x": [0, 1], "y": [0, 1]},
        number={"suffix": "%",
                "font": {"color": color, "size": 50, "family": "Inter, Arial"}},
        gauge={
            "axis": {"range": [0, 100], "tickfont": {"color": TXT2, "size": 10},
                     "tickcolor": BORDER, "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.22}, "bgcolor": CARD2,
            "bordercolor": BORDER, "borderwidth": 1,
            "steps": [
                {"range": [0, 45], "color": "rgba(239,68,68,0.12)"},
                {"range": [45, 70], "color": "rgba(245,158,11,0.10)"},
                {"range": [70, 100], "color": "rgba(34,197,94,0.10)"}],
            "threshold": {"line": {"color": color, "width": 3},
                          "thickness": 0.82, "value": score}},
        title={"text": f"<b>{predicted_class}</b>",
               "font": {"color": color, "size": 20}}))
    fig.update_layout(**BASE_LAYOUT, height=290,
                      margin=dict(l=20, r=20, t=50, b=10))
    return fig


def plot_class_probabilities(class_probs: Dict[str, float]) -> go.Figure:
    """Horizontal bar chart showing probability distribution across classes."""
    classes = list(class_probs.keys())
    probs = list(class_probs.values())
    level_colors = {
        "Low": RED, "Medium": YELLOW, "High": GREEN,
    }
    colors = [level_colors.get(c, BLUE) for c in classes]

    fig = go.Figure(go.Bar(
        x=probs, y=classes, orientation="h",
        marker=dict(color=colors, line=dict(color=BORDER, width=1)),
        text=[f"{p:.1f}%" for p in probs], textposition="outside",
        textfont=dict(color=TXT2, size=11),
        hovertemplate="<b>%{y}</b><br>Probability: <b>%{x:.1f}%</b><extra></extra>"))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Class Probability Distribution",
                   font=dict(color=TXT, size=15), x=0),
        xaxis=dict(range=[0, 110], title="Probability (%)", **AXIS),
        yaxis=dict(**AXIS), height=300, showlegend=False,
        margin=DEFAULT_MARGIN)
    return fig


def plot_feature_importance(contributions: Dict[str, Dict]) -> go.Figure:
    """Dual-bar chart: base importance vs actual dynamic weight applied."""
    names = [n.replace("_", " ").title() for n in contributions.keys()]
    base_imps = [v["base_importance"] for v in contributions.values()]
    dynamic_weights = [v["dynamic_weight"] for v in contributions.values()]
    justifications = [v["justification"] for v in contributions.values()]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=base_imps, y=names, orientation="h",
        name="Global Base Importance",
        marker=dict(color=BLUE, line=dict(color=BORDER, width=1)),
        text=[f"{v:.1f}%" for v in base_imps], textposition="outside",
        textfont=dict(color=TXT2, size=10),
        hovertemplate="<b>%{y}</b><br>Base Importance: <b>%{x:.1f}%</b><extra></extra>"))
    fig.add_trace(go.Bar(
        x=dynamic_weights, y=names, orientation="h",
        name="Dynamic Sample Weight",
        marker=dict(color=RED, opacity=0.7, line=dict(color=BORDER, width=1)),
        text=[f"{v:.1f}%" for v in dynamic_weights], textposition="outside",
        textfont=dict(color=TXT2, size=10),
        customdata=justifications,
        hovertemplate="<b>%{y}</b><br>Dynamic Weight: <b>%{x:.1f}%</b><br><i>%{customdata}</i><extra></extra>"))
    fig.update_layout(
        **BASE_LAYOUT, barmode="group",
        title=dict(text="Dynamic Feature Weighting Breakdown",
                   font=dict(color=TXT, size=15), x=0),
        xaxis=dict(title="Percentage (%)", **AXIS),
        yaxis=dict(**AXIS),
        legend=dict(font=dict(color=TXT2, size=11), bgcolor=CARD,
                    bordercolor=BORDER, borderwidth=1, orientation="h",
                    yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        height=400, margin=dict(l=120, r=40, t=60, b=70))
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE 3 — Predictive Degradation XAI
# ─────────────────────────────────────────────────────────────────────────────

def plot_degradation_impacts(impacts: Dict[str, Dict]) -> go.Figure:
    """Waterfall chart explaining which data faults hold back performance recovery."""
    names = [n.replace("_", " ").title() for n in impacts.keys()]
    degradations = [-v["degradation_impact_pct"] for v in impacts.values()]
    
    # Sort by amount of degradation (most negative first)
    sorted_pairs = sorted(zip(names, degradations), key=lambda x: x[1])
    sorted_names = [p[0] for p in sorted_pairs]
    sorted_degs = [p[1] for p in sorted_pairs]
    
    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=["relative"] * len(sorted_names),
        x=sorted_names,
        y=sorted_degs,
        text=[f"{v:.1f}% drop" for v in sorted_degs],
        textposition="outside",
        connector={"line": {"color": BORDER, "width": 1, "dash": "dot"}},
        decreasing={"marker": {"color": RED, "line": {"color": BORDER, "width": 1}}},
        increasing={"marker": {"color": GREEN, "line": {"color": BORDER, "width": 1}}},
    ))
    
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Performance Recovery Contributions", font=dict(color=TXT, size=15), x=0),
        showlegend=False,
        height=400, margin=dict(l=40, r=40, t=60, b=80),
        xaxis=dict(title="Quality Dimension", **AXIS),
        yaxis=dict(title="Recovery Impact (%)", **AXIS),
    )
    return fig

def plot_simulated_degradation_curve(curve_data: Dict[str, list]) -> go.Figure:
    """Line chart showing expected performance as data faults are corrected."""

    progress = curve_data["correction_progress"]
    performance = curve_data["performance_pct"]
    
    fig = go.Figure()
    
    # Add the main curve line
    fig.add_trace(go.Scatter(
        x=progress, y=performance,
        mode="lines+markers",
        line=dict(color=BLUE, width=3, shape="spline"),
        marker=dict(size=6, color=BLUE),
        name="Expected Performance",
        hovertemplate="<b>Corrections Applied: %{x:.1f}%</b><br>Expected Performance: %{y:.1f}%<extra></extra>"
    ))
    
    # Highlight the current dataset state and the fully corrected target state
    actual_idx = curve_data["is_actual"].index(True)
    actual_q = progress[actual_idx]
    actual_p = performance[actual_idx]

    fig.add_trace(go.Scatter(
        x=[actual_q], y=[actual_p],
        mode="markers",
        marker=dict(size=14, color=RED, line=dict(color=BORDER, width=2)),
        name="Current Dataset State",
        hovertemplate="<b>Current State</b><br>Corrections Applied: %{x:.1f}%<br>Expected Performance: %{y:.1f}%<extra></extra>"
    ))

    if "is_corrected" in curve_data and True in curve_data["is_corrected"]:
        corrected_idx = curve_data["is_corrected"].index(True)
        corrected_q = progress[corrected_idx]
        corrected_p = performance[corrected_idx]
        fig.add_trace(go.Scatter(
            x=[corrected_q], y=[corrected_p],
            mode="markers",
            marker=dict(size=14, color=GREEN, symbol="diamond", line=dict(color=BORDER, width=2)),
            name="Fully Corrected State",
            hovertemplate="<b>Fully Corrected</b><br>Corrections Applied: %{x:.1f}%<br>Expected Performance: %{y:.1f}%<extra></extra>"
        ))
    
    fig.add_annotation(
        x=actual_q, y=actual_p,
        text="Your Dataset",
        showarrow=True, arrowhead=1, ax=40, ay=-40,
        font=dict(size=12, color=RED)
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Expected Performance After Data Correction", font=dict(color=TXT, size=15), x=0),
        xaxis=dict(title="Corrections Applied (%)", **AXIS),
        yaxis=dict(title="Expected Performance (%)", **AXIS),
        height=400, margin=dict(l=40, r=40, t=60, b=80),
        showlegend=True
    )
    
    return fig


def plot_estimator_votes(individual_preds: Dict[str, Dict]) -> go.Figure:
    """Grouped bar chart showing each estimator's vote and confidence."""
    estimator_labels = {
        "rf": "Random Forest",
        "gb": "Gradient Boosting",
        "lr": "Logistic Regression",
    }
    names = [estimator_labels.get(k, k) for k in individual_preds.keys()]
    confidences = [v["confidence"] for v in individual_preds.values()]
    predictions = [v["prediction"] for v in individual_preds.values()]
    level_colors = {
        "Low": RED, "Medium": YELLOW, "High": GREEN,
    }
    colors = [level_colors.get(p, BLUE) for p in predictions]

    fig = go.Figure(go.Bar(
        x=confidences, y=names, orientation="h",
        marker=dict(color=colors, line=dict(color=BORDER, width=1)),
        text=[f"{p} ({c:.1f}%)" for p, c in zip(predictions, confidences)],
        textposition="outside",
        textfont=dict(color=TXT2, size=11),
        hovertemplate="<b>%{y}</b><br>Prediction: <b>%{text}</b><extra></extra>"))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Individual Estimator Votes",
                   font=dict(color=TXT, size=15), x=0),
        xaxis=dict(range=[0, 115], title="Confidence (%)", **AXIS),
        yaxis=dict(**AXIS), height=280, showlegend=False,
        margin=dict(l=140, r=40, t=60, b=50))
    return fig
