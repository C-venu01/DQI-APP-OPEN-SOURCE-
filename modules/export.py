"""
Phase 1 - Export Utilities
Generates PDF (via fpdf2) and CSV quality reports.
"""

import io
import pandas as pd
from datetime import datetime
from typing import Dict, Any


def export_to_csv(df: pd.DataFrame, results: Dict[str, Any]) -> bytes:
    rel_data = results.get("ensemble_reliability", {})
    context = results.get("context", {})
    buf = io.StringIO()

    def sep(title: str):
        buf.write(f"\n\n{'='*60}\n{title}\n{'='*60}\n")

    sep("REPORT SUMMARY")
    pd.DataFrame({
        "Metric": ["Analysis Date", "Total Rows", "Total Columns",
                   "Total Cells", "Use Case", "Target Column",
                   "Overall Score (%)", "Health Status"],
        "Value": [datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                  len(df), len(df.columns), df.shape[0] * df.shape[1],
                  context.get("use_case", "N/A"),
                  context.get("label_col") or "Not Detected",
                  rel_data.get("reliability_score", "N/A"), rel_data.get("predicted_class", "N/A")],
    }).to_csv(buf, index=False)

    if rel_data:
        fc = rel_data.get("feature_contributions", {})
        pd.DataFrame({
            "Dimension": list(fc.keys()),
            "Score (%)": [v["score"] for v in fc.values()],
            "Dynamic Weight (%)": [v["dynamic_weight"] for v in fc.values()],
            "Justification": [v["justification"] for v in fc.values()],
        }).to_csv(buf, index=False)

    sep("KEY METRICS")
    c, a, co, u, b, lq = (results["completeness"], results["accuracy"],
                          results["consistency"], results["uniqueness"],
                          results["class_balance"], results["label_quality"])
    pd.DataFrame({
        "Metric": ["Missing Values (total)", "Missing Rate (%)",
                   "Columns with Missing Data", "Outliers - Z-Score",
                   "Outliers - IQR", "Numeric Columns Analysed",
                   "Consistency Issues", "Columns with Issues",
                   "Duplicate Rows", "Duplicate Rate (%)",
                   "Detected Label Column", "Number of Classes",
                   "Class Imbalance Ratio", "Noisy Labels (estimate)",
                   "Noise Rate (%)", "Missing Labels"],
        "Value": [c["total_missing"], c["missing_rate"], c["columns_with_missing"],
                  a["total_outliers_zscore"], a["total_outliers_iqr"],
                  len(a["numeric_cols"]), co["total_issues"],
                  co["columns_with_issues"], u["duplicate_rows"],
                  u["duplicate_rate"], b["label_col"] or "Not Detected",
                  b["n_classes"], b["imbalance_ratio"], lq["n_noisy_labels"],
                  lq["noise_rate"], lq["n_missing_labels"]],
    }).to_csv(buf, index=False)

    sep("PER-COLUMN COMPLETENESS")
    c["detail"].to_csv(buf, index=False)

    if not a["detail"].empty:
        sep("PER-COLUMN OUTLIER STATISTICS")
        a["detail"].to_csv(buf, index=False)

    if not b["detail"].empty:
        sep("CLASS DISTRIBUTION")
        b["detail"].to_csv(buf, index=False)

    return buf.getvalue().encode("utf-8")


def export_to_pdf(df: pd.DataFrame, results: Dict[str, Any]) -> bytes:
    try:
        from fpdf import FPDF
    except ImportError:
        return (b"PDF export requires fpdf2.\nInstall it with:  pip install fpdf2")

    rel_data = results.get("ensemble_reliability", {})
    context = results.get("context", {})
    now = datetime.now().strftime("%Y-%m-%d  %H:%M")

    C_BG = (255, 255, 255); C_CARD = (255, 255, 255); C_CARD2 = (240, 240, 240)
    C_TXT = (0, 0, 0); C_TXT2 = (80, 80, 80); C_BLUE = (0, 0, 0)
    C_GREEN = (34, 197, 94); C_YELLOW = (245, 158, 11); C_RED = (239, 68, 68)
    C_BORDER = (150, 150, 150)

    def dim_color(score: float):
        return C_GREEN if score >= 80 else (C_YELLOW if score >= 60 else C_RED)

    class DQReport(FPDF):
        def header(self):
            self.set_fill_color(*C_CARD)
            self.rect(0, 0, 210, 22, "F")
            self.set_font("Helvetica", "B", 12)
            self.set_text_color(*C_BLUE)
            self.set_y(5)
            self.cell(0, 6, "Data Quality Intelligence (DQI) App Report", align="C", ln=True)
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(*C_TXT2)
            self.cell(0, 6, "Generated Automatically by the DQI Application", align="C", ln=True)
            self.ln(8)

        def footer(self):
            self.set_y(-14)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(*C_TXT2)
            self.cell(0, 8, f"Page {self.page_no()}  |  Generated: {now}",
                      align="C")

        def section(self, title: str, color=None):
            c = C_TXT
            self.set_fill_color(*C_CARD)
            self.rect(self.get_x(), self.get_y(), 190, 9, "F")
            self.set_font("Helvetica", "B", 11)
            self.set_text_color(*c)
            self.cell(0, 9, f"  {title}", ln=True)
            self.ln(2)

        def kv(self, label: str, value: str, vcol=None):
            self.set_font("Helvetica", "", 9)
            self.set_text_color(*C_TXT2)
            self.cell(90, 7, f"  {label}")
            self.set_font("Helvetica", "B", 9)
            self.set_text_color(*(vcol or C_TXT))
            self.cell(0, 7, str(value), ln=True)

        def th(self, headers, widths):
            self.set_font("Helvetica", "B", 8)
            self.set_fill_color(*C_CARD2)
            self.set_text_color(*C_TXT2)
            for h, w in zip(headers, widths):
                self.cell(w, 7, str(h), border=1, fill=True, align="C")
            self.ln()

        def tr(self, vals, widths, alt=False, vcols=None):
            self.set_font("Helvetica", "", 8)
            self.set_fill_color(*(C_CARD if alt else C_BG))
            for i, (v, w) in enumerate(zip(vals, widths)):
                if vcols and vcols[i]:
                    self.set_text_color(*vcols[i])
                else:
                    self.set_text_color(*C_TXT)
                self.cell(w, 6, str(v)[:28], border=1, fill=True, align="C")
            self.ln()

    pdf = DQReport()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_fill_color(*C_BG)
    pdf.add_page()
    pdf.set_draw_color(*C_BORDER)
    pdf.set_draw_color(*C_BORDER)

    if rel_data:
        sc = rel_data["reliability_score"]
        status = rel_data["predicted_class"]
        scol = C_GREEN if status == "High" else (C_YELLOW if status == "Medium" else C_RED)
    else:
        sc = 0.0
        status = "N/A"
        scol = C_TXT

    pdf.set_font("Helvetica", "B", 40)
    pdf.set_text_color(*scol)
    pdf.cell(0, 22, f"{sc:.1f}%", align="C", ln=True)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, status, align="C", ln=True)
    pdf.ln(4)

    pdf.section("Dataset Overview")
    pdf.th(["Metric", "Value"], [95, 95])
    pdf.tr(["Total Rows", f"{len(df):,}"], [95, 95], alt=False)
    pdf.tr(["Total Columns", f"{len(df.columns):,}"], [95, 95], alt=True)
    pdf.tr(["Total Cells", f"{df.shape[0] * df.shape[1]:,}"], [95, 95], alt=False)
    pdf.tr(["Use Case", context.get("use_case", "N/A")], [95, 95], alt=True)
    pdf.tr(["Target Column", context.get("label_col") or "Not Detected"], [95, 95], alt=False)
    pdf.tr(["Analysis Date", now], [95, 95], alt=True)
    pdf.ln(5)

    pdf.section("Quality Dimension Scores")
    if rel_data:
        hdrs = ["Dimension", "Score (%)", "Dyn. Weight (%)", "Justification"]
        wds = [35, 25, 30, 100]
        pdf.th(hdrs, wds)
        for i, (dim, sc_d) in enumerate(rel_data["feature_contributions"].items()):
            pdf.tr([dim.title().replace("_", " "), f"{sc_d['score']:.1f}%", f"{sc_d['dynamic_weight']:.1f}%", sc_d["justification"]], wds, alt=(i % 2 == 0))
    pdf.ln(6)

    sections = [
        ("completeness", "Completeness Analysis", [
            ("Completeness Score", f"{results['completeness']['score_pct']:.1f}%", C_BLUE),
            ("Total Missing Values", f"{results['completeness']['total_missing']:,}", None),
            ("Missing Rate", f"{results['completeness']['missing_rate']:.2f}%", None),
            ("Columns with Missing Data", str(results['completeness']['columns_with_missing']), None)]),
        ("accuracy", "Accuracy Analysis  (Z-Score & IQR)", [
            ("Accuracy Score", f"{results['accuracy']['score_pct']:.1f}%", C_BLUE),
            ("Z-Score Outliers", f"{results['accuracy']['total_outliers_zscore']:,}", None),
            ("IQR Outliers", f"{results['accuracy']['total_outliers_iqr']:,}", None),
            ("Numeric Columns Analysed", str(len(results['accuracy']['numeric_cols'])), None)]),
        ("consistency", "Consistency Analysis", [
            ("Consistency Score", f"{results['consistency']['score_pct']:.1f}%", C_BLUE),
            ("Total Issues", f"{results['consistency']['total_issues']:,}", None),
            ("Columns with Issues", str(results['consistency']['columns_with_issues']), None)]),
        ("uniqueness", "Uniqueness Analysis", [
            ("Uniqueness Score", f"{results['uniqueness']['score_pct']:.1f}%", C_BLUE),
            ("Duplicate Rows", f"{results['uniqueness']['duplicate_rows']:,}", None),
            ("Duplicate Rate", f"{results['uniqueness']['duplicate_rate']:.2f}%", None)]),
        ("class_balance", "Class Balance Analysis", [
            ("Balance Score", f"{results['class_balance']['score_pct']:.1f}%", C_BLUE),
            ("Label Column", str(results['class_balance']['label_col'] or "N/A"), None),
            ("Number of Classes", str(results['class_balance']['n_classes']), None),
            ("Imbalance Ratio (max/min)", str(results['class_balance']['imbalance_ratio']), None)]),
        ("label_quality", "Label Quality Analysis", [
            ("Label Quality Score", f"{results['label_quality']['score_pct']:.1f}%", C_BLUE),
            ("Label Column", str(results['label_quality']['label_col'] or "N/A"), None),
            ("Noisy Labels (estimate)", str(results['label_quality']['n_noisy_labels']), None),
            ("Noise Rate", f"{results['label_quality']['noise_rate']:.2f}%", None),
            ("Missing Labels", str(results['label_quality']['n_missing_labels']), None)]),
    ]

    for key, title, kv_rows in sections:
        sc_val = results[key]["score_pct"]
        pdf.section(title)
        pdf.th(["Metric", "Value"], [110, 80])
        for idx, (label, value, col) in enumerate(kv_rows):
            pdf.tr([label, value], [110, 80], alt=(idx % 2 == 0))
        pdf.ln(5)

    comp_detail = results["completeness"]["detail"]
    if not comp_detail.empty:
        pdf.section("Per-Column Completeness Detail")
        hdrs2 = ["Column", "Data Type", "Missing", "Missing %", "Status"]
        wds2 = [52, 32, 28, 28, 50]
        pdf.th(hdrs2, wds2)
        for i, row in comp_detail.iterrows():
            pdf.tr([row["Column"], row["Data Type"], row["Missing Count"],
                    row["Missing %"], row["Status"]], wds2, alt=(i % 2 == 0))
        pdf.ln(5)

    bal_detail = results["class_balance"]["detail"]
    if not bal_detail.empty:
        pdf.section("Class Distribution Detail")
        hdrs3 = ["Class", "Count", "Actual %", "Expected %"]
        wds3 = [60, 38, 38, 54]
        pdf.th(hdrs3, wds3)
        for i, row in bal_detail.iterrows():
            pdf.tr([row["Class"], row["Count"], row["Percentage %"],
                    row["Expected %"]], wds3, alt=(i % 2 == 0))

    return bytes(pdf.output())
