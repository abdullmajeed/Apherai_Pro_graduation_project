"""
======================================================================
ApherAI — Comprehensive Workflow Report Generator (Cleveland Style)
======================================================================
Builds a publication-quality PDF report that exactly mirrors the
structure and depth of the Cleveland Heart Disease ML analysis report.

Sections (each conditional on user activity):
  1. Executive Summary + Key Findings
  2. Dataset Introduction (filename, shape, first 10 rows preview)
  3. Variable Descriptions (numerical/categorical with examples)
  4. Data Cleaning & Preprocessing
       4.1  Drops
       4.2  Outlier handling
       4.3  Categorical encoding (auto / binary mapping)
       4.4  Type overrides
  5. Missing Value Imputation
       5.1  Strategy (global / per-model)
       5.2  Detailed table: column / missing count / method / final type
  6. Target Variable & Class Balance
       6.1  Class distribution chart
       6.2  Balancing (if applied) — before vs after
  7. Training Configuration
       7.1  Strategy (split / kfold / split_kfold)
       7.2  Selected models (table)
  8. Feature Selection
       8.1  Mode (global / per-model) + scoring metric
       8.2  Ranking results — chart + table
       8.3  Per-model features (if per-model)
  9. Hyperparameter Optimization
       9.1  Configuration
       9.2  Per-model best params table (only if "use optimized" enabled)
 10. Model Training Results
       10.1 Sorted metrics table (by user's preferred metric)
       10.2 Error metrics (binary only)
       10.3 Confusion matrices — table + visual chart
       10.4 Overfitting diagnostics table
 11. Explainable AI (XAI)
       11.1 PIA results (per model)
       11.2 SHAP results (per model)
       11.3 LIME results (global / local)
       11.4 DiCE counterfactuals
 12. Predictions on New Data (if used)
 13. Conclusion & Recommendations
 14. Workflow Timeline (chronological audit log)

Backend dependency: reportlab, matplotlib (for embedded charts)
======================================================================
"""

import os
import io
import datetime
import math
from collections import defaultdict

# --- Matplotlib (headless) ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --- ReportLab ---
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm, inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, KeepTogether, ListFlowable, ListItem,
    PageTemplate, Frame, NextPageTemplate,
)
from reportlab.platypus.flowables import HRFlowable, KeepInFrame
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

print("### REPORT_GENERATOR LOADED FROM:", __file__)
# ======================================================================
# COLOR PALETTE (matches Cleveland report aesthetic)
# ======================================================================
PRIMARY_COLOR = colors.HexColor("#1E3A8A")      # deep navy blue
ACCENT_COLOR = colors.HexColor("#3B82F6")       # vibrant blue
SUCCESS_COLOR = colors.HexColor("#10B981")      # green
SUCCESS_LIGHT = colors.HexColor("#D1FAE5")      # green pale
WARNING_COLOR = colors.HexColor("#F59E0B")      # amber
WARNING_LIGHT = colors.HexColor("#FEF3C7")      # amber pale
DANGER_COLOR = colors.HexColor("#EF4444")       # red
DANGER_LIGHT = colors.HexColor("#FEE2E2")       # red pale
INFO_COLOR = colors.HexColor("#0EA5E9")         # sky blue
NEUTRAL_DARK = colors.HexColor("#1E293B")       # slate-800
NEUTRAL_MED = colors.HexColor("#475569")        # slate-600
NEUTRAL_SOFT = colors.HexColor("#94A3B8")       # slate-400
NEUTRAL_LIGHT = colors.HexColor("#F1F5F9")      # slate-100
NEUTRAL_LIGHTER = colors.HexColor("#F8FAFC")    # slate-50
BORDER_COLOR = colors.HexColor("#E2E8F0")       # slate-200

# Matplotlib palette (matches above)
MPL_COLORS = ["#1E3A8A", "#3B82F6", "#10B981", "#F59E0B", "#EF4444",
              "#8B5CF6", "#EC4899", "#0EA5E9", "#14B8A6", "#F97316",
              "#6366F1", "#84CC16"]


# ======================================================================
# UNICODE FONT REGISTRATION
# Helvetica (built-in) does not support Turkish/non-ASCII characters.
# We try Arial (Windows) then DejaVu as fallbacks.
# ======================================================================
UNICODE_FONT = "Helvetica"
UNICODE_FONT_BOLD = "Helvetica-Bold"

def _register_unicode_fonts():
    global UNICODE_FONT, UNICODE_FONT_BOLD
    candidates = [
        ("ArialUnicode", "ArialUnicodeBd",
         "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("DejaVuSans", "DejaVuSans-Bold",
         "C:/Windows/Fonts/DejaVuSans.ttf", "C:/Windows/Fonts/DejaVuSans-Bold.ttf"),
    ]
    for reg_name, bold_name, reg_path, bold_path in candidates:
        try:
            reg_ok = bold_ok = False
            if os.path.exists(reg_path):
                pdfmetrics.registerFont(TTFont(reg_name, reg_path))
                reg_ok = True
            if os.path.exists(bold_path):
                pdfmetrics.registerFont(TTFont(bold_name, bold_path))
                bold_ok = True
            if reg_ok:
                UNICODE_FONT = reg_name
                UNICODE_FONT_BOLD = bold_name if bold_ok else reg_name
                return
        except Exception:
            continue

_register_unicode_fonts()


def _feature_label(name, ctx=None):
    """Return the original display name for a (possibly safe-encoded) column name."""
    if name is None:
        return "—"
    mapping = {}
    if ctx:
        mapping = ctx.get("feature_display_names") or {}
    return str(mapping.get(name, name))


# ======================================================================
# STYLE BUILDER
# ======================================================================
def _build_styles():
    base = getSampleStyleSheet()

    return {
        # Cover page
        "CoverTitle": ParagraphStyle(
            "CoverTitle", parent=base["Title"],
            fontSize=30, leading=36, alignment=TA_CENTER,
            textColor=PRIMARY_COLOR, spaceAfter=18,
            fontName=UNICODE_FONT_BOLD,
        ),
        "CoverSubtitle": ParagraphStyle(
            "CoverSubtitle", parent=base["Heading2"],
            fontSize=15, leading=22, alignment=TA_CENTER,
            textColor=NEUTRAL_MED, spaceAfter=10,
            fontName=UNICODE_FONT,
        ),
        "CoverTagline": ParagraphStyle(
            "CoverTagline", parent=base["Normal"],
            fontSize=11, leading=16, alignment=TA_CENTER,
            textColor=ACCENT_COLOR, fontName=UNICODE_FONT,
        ),
        "CoverMeta": ParagraphStyle(
            "CoverMeta", parent=base["Normal"],
            fontSize=10, leading=15, alignment=TA_CENTER,
            textColor=NEUTRAL_MED,
        ),

        # Headings
        "H1": ParagraphStyle(
            "H1", parent=base["Heading1"],
            fontSize=18, leading=24, textColor=PRIMARY_COLOR,
            spaceBefore=18, spaceAfter=10, fontName=UNICODE_FONT_BOLD,
        ),
        "H2": ParagraphStyle(
            "H2", parent=base["Heading2"],
            fontSize=13, leading=18, textColor=PRIMARY_COLOR,
            spaceBefore=12, spaceAfter=6, fontName=UNICODE_FONT_BOLD,
        ),
        "H3": ParagraphStyle(
            "H3", parent=base["Heading3"],
            fontSize=11, leading=15, textColor=NEUTRAL_DARK,
            spaceBefore=8, spaceAfter=5, fontName=UNICODE_FONT_BOLD,
        ),

        # Body
        "Body": ParagraphStyle(
            "Body", parent=base["Normal"],
            fontSize=10, leading=15, textColor=NEUTRAL_DARK,
            spaceAfter=6, alignment=TA_JUSTIFY, fontName=UNICODE_FONT,
        ),
        "BodySmall": ParagraphStyle(
            "BodySmall", parent=base["Normal"],
            fontSize=9, leading=13, textColor=NEUTRAL_DARK,
            spaceAfter=4, fontName=UNICODE_FONT,
        ),
        "Caption": ParagraphStyle(
            "Caption", parent=base["Italic"],
            fontSize=8, leading=11, alignment=TA_CENTER,
            textColor=NEUTRAL_MED, spaceAfter=10, spaceBefore=4,
            fontName=UNICODE_FONT,
        ),
        "Note": ParagraphStyle(
            "Note", parent=base["Normal"],
            fontSize=9, leading=13, textColor=NEUTRAL_MED,
            fontName=UNICODE_FONT, spaceAfter=6, leftIndent=8,
        ),
        "Highlight": ParagraphStyle(
            "Highlight", parent=base["Normal"],
            fontSize=10, leading=14, textColor=PRIMARY_COLOR,
            fontName=UNICODE_FONT_BOLD, spaceAfter=4,
        ),
        "KeyFinding": ParagraphStyle(
            "KeyFinding", parent=base["Normal"],
            fontSize=10, leading=14, textColor=NEUTRAL_DARK,
            fontName=UNICODE_FONT, spaceAfter=4, leftIndent=14,
            bulletIndent=4,
        ),
    }


# ======================================================================
# PAGE DECORATIONS (header + footer)
# ======================================================================
def _header_footer(canv, doc):
    canv.saveState()
    page_w, page_h = A4

    # Skip cover
    if doc.page == 1:
        canv.restoreState()
        return

    # Header
    canv.setStrokeColor(BORDER_COLOR)
    canv.setLineWidth(0.5)
    canv.line(2 * cm, page_h - 1.4 * cm, page_w - 2 * cm, page_h - 1.4 * cm)

    canv.setFont(UNICODE_FONT, 8.5)
    canv.setFillColor(NEUTRAL_MED)
    canv.drawRightString(
        page_w - 2 * cm, page_h - 1.05 * cm,
        "ApherAI — ML Workflow Report",
    )

    # Footer
    canv.line(2 * cm, 1.4 * cm, page_w - 2 * cm, 1.4 * cm)
    canv.setFont(UNICODE_FONT, 8.5)
    canv.drawCentredString(page_w / 2.0, 0.95 * cm, f"Page {doc.page}")

    canv.restoreState()


# ======================================================================
# FORMATTING HELPERS
# ======================================================================
def _fmt_pct(v, d=1):
    if v is None:
        return "—"
    try:
        return f"{float(v) * 100:.{d}f}%"
    except Exception:
        return "—"


def _fmt_num(v, d=4):
    if v is None:
        return "—"
    try:
        return f"{float(v):.{d}f}"
    except Exception:
        return str(v)


def _fmt_int(v):
    if v is None:
        return "—"
    try:
        return f"{int(v):,}"
    except Exception:
        return str(v)


def _safe_str(v, default="—"):
    if v is None or v == "":
        return default
    return str(v)


def _trunc(text, max_len=80):
    s = str(text)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _safe_float(v, default=0.0):
    """Convert values safely for charts. None/NaN/invalid values become default."""
    try:
        if v is None:
            return default
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


def _safe_int(v, default=0):
    """Convert values safely for counts. None/NaN/invalid values become default."""
    try:
        if v is None:
            return default
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return default
        return int(round(f))
    except Exception:
        return default

def _ts_to_human(ts_iso):
    """Convert ISO timestamp to readable form."""
    if not ts_iso:
        return "—"
    try:
        dt = datetime.datetime.fromisoformat(str(ts_iso).replace("Z", ""))
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts_iso)


# ======================================================================
# TABLE BUILDERS
# ======================================================================
def _build_data_table(headers, rows, col_widths=None,
                      header_color=None, body_font_size: float = 9,
                      zebra=True, max_height=None):
    """Generic styled data table with header + zebra rows."""
    if header_color is None:
        header_color = PRIMARY_COLOR

    # Wrap headers in Paragraphs for proper styling
    styles = _build_styles()
    header_style = ParagraphStyle(
        "TblHeader", fontName=UNICODE_FONT_BOLD, fontSize=body_font_size,
        textColor=colors.white, alignment=TA_CENTER, leading=body_font_size + 2,
    )
    cell_style = ParagraphStyle(
        "TblCell", fontName=UNICODE_FONT, fontSize=body_font_size,
        textColor=NEUTRAL_DARK, leading=body_font_size + 2,
    )

    table_data = [[Paragraph(str(h), header_style) for h in headers]]
    for row in rows:
        table_data.append([
            Paragraph(_safe_str(c).replace("\n", "<br/>"), cell_style)
            for c in row
        ])

    if col_widths is None:
        n = len(headers)
        col_widths = [(17 * cm) / n] * n

    table = Table(table_data, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("ALIGN", (0, 1), (-1, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 1), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, header_color),
    ]
    if zebra and len(table_data) > 1:
        for i in range(2, len(table_data), 2):
            style_cmds.append(("BACKGROUND", (0, i), (-1, i), NEUTRAL_LIGHTER))

    table.setStyle(TableStyle(style_cmds))
    return table


def _build_kv_table(pairs, col_widths=None, label_color=None):
    """Two-column key-value table for stats blocks."""
    if col_widths is None:
        col_widths = [5.5 * cm, 11.5 * cm]
    if label_color is None:
        label_color = NEUTRAL_LIGHT

    cell_style = ParagraphStyle(
        "KVCell", fontName=UNICODE_FONT, fontSize=9.5,
        textColor=NEUTRAL_DARK, leading=12,
    )
    label_style = ParagraphStyle(
        "KVLabel", fontName=UNICODE_FONT_BOLD, fontSize=9.5,
        textColor=NEUTRAL_DARK, leading=12,
    )

    data = [
        [Paragraph(str(k), label_style),
         Paragraph(str(_safe_str(v)), cell_style)]
        for k, v in pairs
    ]
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), label_color),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ALIGN", (1, 0), (1, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
    ]))
    return t


def _build_callout_box(title, body_text, color="info"):
    """Build a colored highlight callout box (like Cleveland's key findings)."""
    color_map = {
        "info": (ACCENT_COLOR, colors.HexColor("#EFF6FF")),
        "success": (SUCCESS_COLOR, SUCCESS_LIGHT),
        "warning": (WARNING_COLOR, WARNING_LIGHT),
        "danger": (DANGER_COLOR, DANGER_LIGHT),
        "primary": (PRIMARY_COLOR, colors.HexColor("#EFF6FF")),
    }
    border, bg = color_map.get(color, color_map["info"])

    title_style = ParagraphStyle(
        "CalloutTitle", fontName=UNICODE_FONT_BOLD, fontSize=10.5,
        textColor=border, leading=14, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "CalloutBody", fontName=UNICODE_FONT, fontSize=9.5,
        textColor=NEUTRAL_DARK, leading=14, alignment=TA_JUSTIFY,
    )

    inner = []
    if title:
        inner.append(Paragraph(title, title_style))
    inner.append(Paragraph(body_text, body_style))

    t = Table([[inner]], colWidths=[17 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    return t


# ======================================================================
# CHART HELPERS (matplotlib)
# ======================================================================
def _save_chart(fig, name, tmp_dir):
    """Save matplotlib figure to PNG and return path."""
    os.makedirs(tmp_dir, exist_ok=True)
    path = os.path.join(tmp_dir, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    return path

def _report_image(path, width=15 * cm):
    """
    Create a ReportLab Image with proportional height calculated safely.
    ReportLab's Image(kind='proportional') cannot receive height=None.
    """
    if not path or not os.path.exists(path):
        return None

    img = Image(path)
    iw, ih = img.imageWidth, img.imageHeight

    if not iw or not ih:
        return None

    scale = float(width) / float(iw)
    img.drawWidth = width
    img.drawHeight = float(ih) * scale
    return img

def _chart_class_distribution(class_data, tmp_dir, title_suffix=""):
    """Build a horizontal bar chart of class distribution."""
    if not class_data:
        return None

    labels = [str(c.get("label", "")) for c in class_data]
    counts = [c.get("count", 0) for c in class_data]
    total = sum(counts) or 1
    pcts = [100 * c / total for c in counts]

    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.6 * len(labels) + 1.5)))
    palette = MPL_COLORS[:len(labels)]
    bars = ax.barh(labels, counts, color=palette, edgecolor="white", linewidth=1.5)

    for i, (bar, pct, c) in enumerate(zip(bars, pcts, counts)):
        ax.text(bar.get_width() + max(counts) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{c} ({pct:.1f}%)",
                va="center", fontsize=10, color="#1E293B", fontweight="bold")

    ax.set_xlabel("Count", fontsize=10, color="#475569")
    title = "Target Class Distribution"
    if title_suffix:
        title += f" — {title_suffix}"
    ax.set_title(title, fontsize=12, color="#1E3A8A",
                 fontweight="bold", pad=12)
    ax.set_xlim(0, max(counts) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569")
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _save_chart(fig, "class_distribution", tmp_dir)


def _chart_balancing_comparison(before, after, tmp_dir):
    """Side-by-side bar chart: before vs after balancing."""
    if not before or not after:
        return None

    labels_b = [str(c.get("label")) for c in before]
    counts_b = [_safe_int(c.get("count"), 0) for c in before]
    after_map = {str(c.get("label")): _safe_int(c.get("count"), 0) for c in after}
    counts_a = [_safe_int(after_map.get(l), 0) for l in labels_b]

    x = list(range(len(labels_b)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars1 = ax.bar([i - width / 2 for i in x], counts_b, width,
                   label="Before", color="#94A3B8", edgecolor="white")
    bars2 = ax.bar([i + width / 2 for i in x], counts_a, width,
                   label="After", color="#10B981", edgecolor="white")

    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + max(counts_b + counts_a) * 0.01,
                f"{int(h)}", ha="center", fontsize=9, color="#475569")
    for b in bars2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + max(counts_b + counts_a) * 0.01,
                f"{int(h)}", ha="center", fontsize=9, color="#10B981",
                fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel("Count", fontsize=10, color="#475569")
    ax.set_title("Class Balance — Before vs. After Balancing",
                 fontsize=12, color="#1E3A8A", fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _save_chart(fig, "balancing_comparison", tmp_dir)


def _chart_feature_ranking(features, scores, tmp_dir, method_name=""):
    """Horizontal bar chart of feature ranking scores."""
    if not features or not scores:
        return None

    clean_pairs = [
        (str(f), _safe_float(s, 0.0))
        for f, s in zip(features, scores)
    ]
    pairs = sorted(clean_pairs, key=lambda x: x[1], reverse=True)[:25]
    feats = [p[0] for p in pairs][::-1]  # reverse for display
    vals = [p[1] for p in pairs][::-1]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(feats) + 1.5)))
    cmap = plt.cm.Blues
    norm_vals = [v / max(vals) if max(vals) > 0 else 0 for v in vals]
    color_arr = [cmap(0.4 + 0.5 * v) for v in norm_vals]

    bars = ax.barh(feats, vals, color=color_arr, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Importance Score", fontsize=10, color="#475569")
    title = "Feature Ranking"
    if method_name:
        title += f" — {method_name.upper()}"
    ax.set_title(title, fontsize=12, color="#1E3A8A",
                 fontweight="bold", pad=12)

    for b, v in zip(bars, vals):
        ax.text(b.get_width() + max(vals) * 0.01,
                b.get_y() + b.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=8, color="#1E293B")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _save_chart(fig, "feature_ranking", tmp_dir)


def _chart_models_comparison(models, scores, score_label, tmp_dir):
    """Horizontal bar chart comparing model scores."""
    if not models or not scores:
        return None

    clean_pairs = []
    for model, score in zip(models, scores):
        clean_pairs.append((model, _safe_float(score, 0.0)))

    if not clean_pairs:
        return None

    pairs = sorted(clean_pairs, key=lambda x: x[1])
    mdls = [str(p[0]) for p in pairs]
    vals = [p[1] for p in pairs]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(mdls) + 1.5)))
    palette = plt.cm.viridis_r([i / max(1, len(mdls) - 1) for i in range(len(mdls))])
    bars = ax.barh(mdls, vals, color=palette, edgecolor="white", linewidth=1)

    max_val = max(vals) if vals else 0
    label_offset = max_val * 0.005 if max_val > 0 else 0.01

    for b, v in zip(bars, vals):
        ax.text(
            b.get_width() + label_offset,
            b.get_y() + b.get_height() / 2,
            f"{v:.3f}",
            va="center",
            fontsize=9,
            color="#1E293B",
            fontweight="bold",
        )

    ax.set_xlabel(score_label, fontsize=10, color="#475569")
    ax.set_title(
        f"Model Comparison ({score_label})",
        fontsize=12,
        color="#1E3A8A",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, max_val * 1.12 if max_val > 0 else 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _save_chart(fig, "models_comparison", tmp_dir)

def _chart_confusion_matrix(cm_dict, model_name, tmp_dir, class_labels=None):
    """Render a confusion matrix heatmap using numeric class labels (0, 1, 2 …).
    class_labels is accepted but NOT used inside the chart; a legend is shown
    separately in the section builder."""
    if not cm_dict:
        return None

    # Binary case: cm_dict has {tn, fp, fn, tp}
    if "tn" in cm_dict:
        matrix = [
            [cm_dict.get("tn", 0), cm_dict.get("fp", 0)],
            [cm_dict.get("fn", 0), cm_dict.get("tp", 0)],
        ]
    elif "matrix" in cm_dict:
        matrix = cm_dict["matrix"]
    else:
        return None

    n = len(matrix)
    # Always use numeric class labels inside the chart
    labels = [str(i) for i in range(n)]

    fig, ax = plt.subplots(figsize=(max(5, n * 1.8), max(4.5, n * 1.5)))

    import numpy as np
    clean_matrix = [
        [_safe_float(cell, 0.0) for cell in row]
        for row in matrix
    ]
    arr = np.array(clean_matrix, dtype=float)
    im = ax.imshow(arr, cmap="Blues", aspect="equal")

    # Annotate
    max_val = arr.max() if arr.max() > 0 else 1
    for i in range(n):
        for j in range(n):
            val = _safe_int(arr[i, j], 0)
            text_color = "white" if arr[i, j] / max_val > 0.5 else "#1E293B"
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=14, color=text_color, fontweight="bold")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"Pred:\n{l}" for l in labels], fontsize=10)
    ax.set_yticklabels([f"True:\n{l}" for l in labels], fontsize=10)
    ax.set_title(f"Confusion Matrix — {model_name}",
                 fontsize=12, color="#1E3A8A", fontweight="bold", pad=12)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8, colors="#475569")

    ax.set_xticks([x - 0.5 for x in range(1, n)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, n)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    plt.tight_layout()
    safe_name = "".join(c if c.isalnum() else "_" for c in model_name)
    return _save_chart(fig, f"cm_{safe_name}", tmp_dir)


def _chart_prediction_distribution(dist_data, tmp_dir, chart_name="pred_dist"):
    """Horizontal bar chart for prediction class distribution."""
    if not dist_data:
        return None
    labels = [str(d.get("label", "")) for d in dist_data]
    counts = [int(d.get("count", 0)) for d in dist_data]
    total = sum(counts) or 1
    pcts = [100.0 * c / total for c in counts]

    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.5 * len(labels) + 1.5)))
    palette = MPL_COLORS[:len(labels)]
    if len(palette) < len(labels):
        palette = palette * (len(labels) // len(palette) + 1)
    bars = ax.barh(labels, counts, color=palette[:len(labels)], edgecolor="white", linewidth=1.5)
    for bar, pct, c in zip(bars, pcts, counts):
        ax.text(
            c + max(total * 0.005, 0.2),
            bar.get_y() + bar.get_height() / 2,
            f"{c:,}  ({pct:.1f}%)", va="center", ha="left", fontsize=9,
        )
    ax.set_xlabel("Count", fontsize=10)
    ax.set_title("Predicted Class Distribution", fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return _save_chart(fig, chart_name, tmp_dir)


# ======================================================================
# SECTION BUILDERS
# ======================================================================

def _section_cover(styles, ctx):
    """Cover page — Cleveland-style elegant title page."""
    flow = []
    flow.append(Spacer(1, 5 * cm))
    flow.append(Paragraph("ApherAI", styles["CoverTitle"]))
    flow.append(Paragraph(
        "End-to-End Machine Learning Workflow Report",
        styles["CoverSubtitle"],
    ))
    flow.append(Spacer(1, 0.3 * cm))
    flow.append(HRFlowable(
        width="55%", thickness=1.5, lineCap="round",
        color=ACCENT_COLOR, hAlign="CENTER",
    ))
    flow.append(Spacer(1, 0.5 * cm))
    flow.append(Paragraph(
        "Data Cleaning &nbsp;•&nbsp; Imputation &nbsp;•&nbsp; "
        "Feature Selection &nbsp;•&nbsp; Hyperparameter Optimization<br/>"
        "Model Training &nbsp;•&nbsp; Explainable AI &nbsp;•&nbsp; "
        "New-Data Predictions",
        styles["CoverTagline"],
    ))

    flow.append(Spacer(1, 5 * cm))

    # Metadata block
    target = ctx.get("target") or "—"
    n_models = len(ctx.get("model_results") or [])
    n_events = len(ctx.get("workflow_history") or [])
    timestamp = datetime.datetime.now().strftime("%B %d, %Y &nbsp;—&nbsp; %H:%M")
    dataset_name = ctx.get("dataset_filename") or "—"

    meta_html = (
        f"<b>Dataset:</b> {dataset_name}<br/>"
        f"<b>Target Variable:</b> {target}<br/>"
        f"<b>Models Trained:</b> {n_models}<br/>"
        f"<b>Workflow Events Logged:</b> {n_events}<br/>"
        f"<b>Report Generated:</b> {timestamp}"
    )
    flow.append(Paragraph(meta_html, styles["CoverMeta"]))

    flow.append(Spacer(1, 3 * cm))
    flow.append(HRFlowable(width="35%", thickness=0.5, color=BORDER_COLOR,
                           hAlign="CENTER"))
    flow.append(Spacer(1, 0.2 * cm))
    flow.append(Paragraph(
        "<i>Generated by ApherAI — Tabular Machine Learning Platform</i>",
        styles["CoverMeta"],
    ))

    flow.append(PageBreak())
    return flow


def _section_executive_summary(styles, ctx, sec_num=1):
    """Section — Executive Summary with Key Findings."""
    flow = [Paragraph(f"{sec_num}. Executive Summary", styles["H1"])]

    target = ctx.get("target")
    n_classes = ctx.get("n_classes")
    eval_mode = ctx.get("evaluation_mode")
    model_results = ctx.get("model_results") or []
    history = ctx.get("workflow_history") or []
    dataset_filename = ctx.get("dataset_filename")
    initial_rows = ctx.get("initial_rows")
    final_rows = ctx.get("final_rows")
    used_balanced = ctx.get("used_balanced_data")
    use_optimization = ctx.get("use_optimization")
    use_feature_selection = ctx.get("use_feature_selection")

    # Find best model
    best = None
    if model_results:
        best = max(model_results,
                   key=lambda x: (x.get("f1") if x.get("f1") is not None else -1))

    # Intro paragraph
    intro_parts = [
        "This report documents an end-to-end machine learning workflow performed "
        "using <b>ApherAI</b>, a tabular machine learning platform."
    ]
    if dataset_filename:
        intro_parts.append(
            f" The dataset <b>{dataset_filename}</b> was processed through the "
            "complete pipeline including data validation, cleaning, missing-value "
            "imputation, optional feature selection, hyperparameter optimization, "
            "model training, and explainability analysis."
        )
    if best:
        intro_parts.append(
            f" The best-performing model on this dataset was "
            f"<b>{best.get('model_name')}</b>, achieving "
            f"<b>F1 = {_fmt_num(best.get('f1'), 4)}</b> and "
            f"<b>Accuracy = {_fmt_pct(best.get('accuracy'))}</b>."
        )
    flow.append(Paragraph("".join(intro_parts), styles["Body"]))
    flow.append(Spacer(1, 0.3 * cm))

    # Key Findings callout
    findings = []
    if best:
        findings.append(
            f"<b>Best Model:</b> {best.get('model_name')} — "
            f"Accuracy {_fmt_pct(best.get('accuracy'))}, "
            f"F1 {_fmt_num(best.get('f1'), 3)}, "
            f"AUC-ROC {_fmt_num(best.get('auc'), 3)}"
        )
    if dataset_filename and initial_rows:
        rows_str = f"{_fmt_int(initial_rows)} raw records"
        if final_rows and final_rows != initial_rows:
            rows_str += f" → {_fmt_int(final_rows)} after cleaning"
        findings.append(f"<b>Dataset:</b> {dataset_filename} ({rows_str})")
    if target:
        cls_type = ("Binary classification" if n_classes == 2
                    else f"Multi-class classification ({n_classes} classes)")
        findings.append(f"<b>Problem Type:</b> {cls_type} — target = <code>{target}</code>")
    if eval_mode:
        eval_label = {
            "split": "Train/Test Split",
            "kfold": "K-Fold Cross-Validation",
            "split_kfold": "Train/Test Split + K-Fold CV",
        }.get(eval_mode, eval_mode)
        findings.append(f"<b>Evaluation Strategy:</b> {eval_label}")
    if used_balanced:
        findings.append(
            f"<b>Class Balancing:</b> Applied "
            f"({ctx.get('balancing_method') or 'unspecified'})"
        )
    if use_feature_selection:
        n_sel = len(ctx.get("selected_features") or [])
        findings.append(f"<b>Feature Selection:</b> Applied — {n_sel} features used")
    if use_optimization:
        findings.append("<b>Optimization:</b> Hyperparameter tuning applied")
    findings.append(f"<b>Workflow Events Logged:</b> {len(history)}")

    flow.append(Paragraph("Key Findings", styles["H3"]))
    findings_html = "".join([f"• {f}<br/>" for f in findings])
    flow.append(_build_callout_box(None, findings_html, color="primary"))

    return flow


def _section_dataset_intro(styles, ctx, sec_num=2):
    """Section — Dataset Introduction with first-rows preview."""
    flow = []
    history = ctx.get("workflow_history") or []
    upload_event = next((e for e in history if e.get("action") == "file_uploaded"), None)
    dataset_preview = ctx.get("dataset_preview")  # list of dicts (first 10 rows)
    dataset_filename = ctx.get("dataset_filename")
    initial_rows = ctx.get("initial_rows")
    initial_columns = ctx.get("initial_columns") or []

    if not (upload_event or dataset_preview or dataset_filename):
        return flow

    flow.append(Paragraph(f"{sec_num}. Dataset Overview", styles["H1"]))

    # Upload info
    info_pairs = []
    if dataset_filename:
        info_pairs.append(("Source File", dataset_filename))
    if initial_rows is not None:
        info_pairs.append(("Initial Row Count", _fmt_int(initial_rows)))
    if initial_columns:
        info_pairs.append(("Initial Column Count", str(len(initial_columns))))
    if upload_event:
        info_pairs.append(("Upload Timestamp", _ts_to_human(upload_event.get("timestamp"))))

    if info_pairs:
        flow.append(_build_kv_table(info_pairs))
        flow.append(Spacer(1, 0.3 * cm))

    # First rows preview
    if dataset_preview and len(dataset_preview) > 0:
        cols = list(dataset_preview[0].keys())

        if len(cols) <= 8:
            # Show inline as a table
            flow.append(Paragraph("First 10 Rows of the Dataset", styles["H3"]))
            rows = []
            for r in dataset_preview[:10]:
                row = [_trunc(_safe_str(r.get(c)), 22) for c in cols]
                rows.append(row)

            col_w = (17 * cm) / len(cols)
            flow.append(_build_data_table(
                cols, rows,
                col_widths=[col_w] * len(cols),
                body_font_size=7.5,
            ))
            flow.append(Paragraph(
                f"Preview of the first {min(10, len(dataset_preview))} rows; "
                f"{len(cols)} columns shown.",
                styles["Caption"],
            ))
        else:
            # Too many columns to render legibly
            flow.append(Paragraph("Dataset Schema", styles["H3"]))
            flow.append(Paragraph(
                f"This dataset contains <b>{len(cols)} columns</b>, which is too "
                f"wide to render as an inline preview. The columns are: "
                f"{', '.join('<b>' + c + '</b>' for c in cols[:25])}"
                + (f", <i>and {len(cols) - 25} more</i>" if len(cols) > 25 else ""),
                styles["Body"],
            ))

    return flow


def _section_variable_descriptions(styles, ctx, sec_num=3):
    """Section — Variable types with sample values."""
    flow = []
    var_descriptions = ctx.get("variable_descriptions")
    # Expected: list of {"name": str, "type": "numerical"|"categorical",
    #                    "examples": list, "missing": int, "n_unique": int}
    if not var_descriptions:
        return flow

    flow.append(Paragraph(f"{sec_num}. Variable Descriptions", styles["H1"]))
    flow.append(Paragraph(
        "The table below summarizes each variable in the dataset, indicating its "
        "inferred type and a sample of its values. <b>Numerical</b> variables are "
        "continuous quantities; <b>categorical</b> variables represent discrete "
        "groups or labels.",
        styles["Body"],
    ))

    rows = []
    for v in var_descriptions:
        examples = v.get("examples") or []
        examples_str = ", ".join([_trunc(str(e), 18) for e in examples[:4]])
        if not examples_str:
            examples_str = "—"

        rows.append([
            v.get("name", "—"),
            (v.get("type") or "—").capitalize(),
            str(v.get("n_unique", "—")),
            str(v.get("missing", "—")),
            examples_str,
        ])

    flow.append(_build_data_table(
        ["Variable", "Type", "# Unique", "# Missing", "Sample Values"],
        rows,
        col_widths=[4 * cm, 2.6 * cm, 2 * cm, 2 * cm, 6.4 * cm],
        body_font_size=8.5,
    ))

    return flow


def _section_data_cleaning(styles, ctx, sec_num=4):
    """Section — Data Cleaning & Preprocessing."""
    flow = []
    history = ctx.get("workflow_history") or []

    drops = [e for e in history if e.get("action") == "column_dropped"]
    type_changes = [e for e in history if e.get("action") == "feature_types_updated"]
    outliers = [e for e in history if e.get("action") == "outlier_action_applied"]
    encodings = [e for e in history if e.get("action") == "categorical_encoded"]
    fixes = [e for e in history if e.get("action") == "suggested_fixes_applied"]
    invalid_actions = [e for e in history if e.get("action") == "numeric_invalid_action_applied"]

    if not (drops or type_changes or outliers or encodings or fixes or invalid_actions):
        return flow

    flow.append(Paragraph(f"{sec_num}. Data Cleaning & Preprocessing", styles["H1"]))
    flow.append(Paragraph(
        "Before model training, the dataset went through validation and cleaning. "
        "This section documents every cleaning operation performed by the user, "
        "in chronological order.",
        styles["Body"],
    ))

    # ---- Summary callout ----
    summary_items = []
    if drops:
        summary_items.append(f"{len(drops)} column(s) dropped")
    if outliers:
        summary_items.append(f"{len(outliers)} outlier treatment(s)")
    if encodings:
        summary_items.append(f"{len(encodings)} categorical encoding(s)")
    if type_changes:
        summary_items.append(f"{len(type_changes)} feature-type override(s)")
    if fixes:
        summary_items.append(f"{len(fixes)} text-cleaning operation(s)")
    if invalid_actions:
        summary_items.append(f"{len(invalid_actions)} numeric-invalid handling(s)")

    if summary_items:
        flow.append(_build_callout_box(
            "Cleaning Operations Summary",
            ", ".join(summary_items) + ".",
            color="info",
        ))
        flow.append(Spacer(1, 0.3 * cm))

    # ---- Dropped columns ----
    if drops:
        flow.append(Paragraph(f"{sec_num}.1 Dropped Columns", styles["H2"]))
        flow.append(Paragraph(
            f"The user removed <b>{len(drops)}</b> column(s) from the dataset.",
            styles["Body"],
        ))
        rows = []
        for e in drops:
            d = e.get("details") or {}
            before = e.get("before") or {}
            after = e.get("after") or {}
            rows.append([
                d.get("column_display") or d.get("column_internal", "—"),
                _ts_to_human(e.get("timestamp")),
                f"{before.get('cols', '—')} → {after.get('cols', '—')}",
            ])
        flow.append(_build_data_table(
            ["Column", "Time", "Cols Before → After"],
            rows,
            col_widths=[6 * cm, 5 * cm, 6 * cm],
        ))
        flow.append(Spacer(1, 0.3 * cm))

    # ---- Outlier handling ----
    if outliers:
        flow.append(Paragraph(f"{sec_num}.2 Outlier Treatments", styles["H2"]))
        flow.append(Paragraph(
            f"<b>{len(outliers)}</b> outlier-handling action(s) were applied.",
            styles["Body"],
        ))
        rows = []
        for e in outliers:
            d = e.get("details") or {}
            rows.append([
                d.get("column_display") or d.get("column_internal", "—"),
                d.get("action", "—"),
                str(d.get("outliers_affected", "—")),
                f"[{_fmt_num(d.get('lower_bound'), 2)}, "
                f"{_fmt_num(d.get('upper_bound'), 2)}]",
            ])
        flow.append(_build_data_table(
            ["Column", "Action", "# Outliers", "Bounds"],
            rows,
            col_widths=[4 * cm, 5 * cm, 2.5 * cm, 5.5 * cm],
            body_font_size=8.5,
        ))
        flow.append(Spacer(1, 0.3 * cm))

    # ---- Categorical encodings (special handling for binary mapping) ----
    if encodings:
        flow.append(Paragraph(f"{sec_num}.3 Categorical Encodings", styles["H2"]))
        flow.append(Paragraph(
            f"<b>{len(encodings)}</b> categorical column(s) were converted to "
            "numerical values. The mapping below shows how each unique category "
            "was encoded.",
            styles["Body"],
        ))

        for e in encodings:
            d = e.get("details") or {}
            col = d.get("column_display") or d.get("column_internal", "—")
            mode = d.get("mode", "auto")
            mp = d.get("mapping_payload") or {}
            human = mp.get("human_readable") or {}

            # Build mapping description based on mode
            flow.append(Paragraph(
                f"<b>Column: {col}</b> &nbsp;&nbsp;<font color='#475569'>"
                f"(mode: {mode})</font>",
                styles["BodySmall"],
            ))

            mapping_rows = []
            if mode == "binary":
                # Binary: human_readable maps numeric value → list of original labels
                # Show: 0 → [labels grouped as 0], 1 → [labels grouped as 1]
                for num_value, original_labels in human.items():
                    if isinstance(original_labels, list):
                        labels_text = ", ".join([f"<i>{l}</i>" for l in original_labels])
                    else:
                        labels_text = f"<i>{original_labels}</i>"
                    mapping_rows.append([
                        f"<b>{num_value}</b>",
                        labels_text,
                    ])
            else:
                # Auto/ordinal: each original label gets its own number
                for num_value, original in human.items():
                    if isinstance(original, list):
                        original_str = ", ".join(original)
                    else:
                        original_str = str(original)
                    mapping_rows.append([
                        f"<i>{original_str}</i>",
                        f"<b>{num_value}</b>",
                    ])

            if mapping_rows:
                # Headers depend on mode
                if mode == "binary":
                    headers = ["Numeric Value", "Original Categories Grouped"]
                else:
                    headers = ["Original Category", "Encoded Value"]

                flow.append(_build_data_table(
                    headers, mapping_rows,
                    col_widths=[5 * cm, 12 * cm],
                    body_font_size=8.5,
                ))
            flow.append(Spacer(1, 0.2 * cm))

    # ---- Type overrides ----
    if type_changes:
        latest = type_changes[-1]
        overrides = (latest.get("details") or {}).get("overrides") or {}
        if overrides:
            flow.append(Paragraph(f"{sec_num}.4 Feature Type Overrides", styles["H2"]))
            flow.append(Paragraph(
                "The user manually overrode the inferred type for the following "
                "column(s). These overrides take precedence over automatic detection.",
                styles["Body"],
            ))
            rows = [[col, t.capitalize()] for col, t in overrides.items()]
            flow.append(_build_data_table(
                ["Column", "Selected Type"],
                rows,
                col_widths=[10 * cm, 7 * cm],
                body_font_size=9,
            ))

    # ---- Numeric invalid actions (e.g. clipping negatives) ----
    if invalid_actions:
        flow.append(Spacer(1, 0.3 * cm))
        flow.append(Paragraph(f"{sec_num}.5 Invalid Numeric Value Handling", styles["H2"]))
        rows = []
        for e in invalid_actions:
            d = e.get("details") or {}
            rows.append([
                d.get("column_display") or d.get("column_internal", "—"),
                d.get("action", "—"),
                str(d.get("affected", "—")),
            ])
        flow.append(_build_data_table(
            ["Column", "Action", "# Affected"],
            rows,
            col_widths=[7 * cm, 6 * cm, 4 * cm],
            body_font_size=9,
        ))

    return flow


def _section_imputation(styles, ctx, sec_num=5):
    """Section — Missing Value Imputation."""
    flow = []
    history = ctx.get("workflow_history") or []
    imp_events = [e for e in history if e.get("step") == "imputation"]
    imputation_summary = ctx.get("imputation_summary")
    # Expected schema: {"strategy": "global"|"per_model",
    #   "columns": [{"name", "missing_count", "method", "final_type"}]}

    if not (imp_events or imputation_summary):
        return flow

    flow.append(Paragraph(f"{sec_num}. Missing Value Imputation", styles["H1"]))

    # Strategy
    strategy_text = "Global"
    if imputation_summary and imputation_summary.get("strategy"):
        strategy_text = imputation_summary["strategy"].replace("_", " ").title()
    elif imp_events:
        latest = imp_events[-1]
        details = latest.get("details") or {}
        if details.get("per_model"):
            strategy_text = "Per Model"

    flow.append(Paragraph(
        f"Missing values were handled using a <b>{strategy_text}</b> strategy. "
        + (
            "In <i>global</i> mode, the same imputation method is applied across "
            "the whole dataset before model training. In <i>per-model</i> mode, "
            "each model receives its own imputation pipeline embedded in its "
            "preprocessor."
            if strategy_text.lower() in ["global", "per model"]
            else ""
        ),
        styles["Body"],
    ))

    # Detailed per-column table
    cols_data = None
    if imputation_summary and imputation_summary.get("columns"):
        cols_data = imputation_summary["columns"]
    elif imp_events:
        latest = imp_events[-1]
        applied = (latest.get("details") or {}).get("applied_methods") or {}
        cols_data = [{"name": k, "method": v} for k, v in applied.items()]

    if cols_data:
        flow.append(Paragraph("Per-Column Imputation Summary", styles["H3"]))
        rows = []
        for c in cols_data:
            method = c.get("method", "—")
            method_display = method
            if method and method != "—":
                # Note method type (numeric vs categorical)
                if any(k in str(method).lower() for k in
                       ["mean", "median", "knn", "xgboost", "iterative"]):
                    method_display = f"{method} (numeric)"
                elif any(k in str(method).lower() for k in
                         ["frequent", "mode", "constant"]):
                    method_display = f"{method} (categorical)"
            rows.append([
                c.get("name", "—"),
                _fmt_int(c.get("missing_count")) if c.get("missing_count") is not None else "—",
                method_display,
                (c.get("final_type") or "—").capitalize(),
            ])

        flow.append(_build_data_table(
            ["Column", "Missing Count", "Imputation Method", "Final Type"],
            rows,
            col_widths=[5 * cm, 3.5 * cm, 5.5 * cm, 3 * cm],
            body_font_size=8.5,
        ))

    # Type changes triggered during imputation
    type_changes_during_imp = ctx.get("imputation_type_changes")
    if type_changes_during_imp:
        flow.append(Spacer(1, 0.3 * cm))
        flow.append(Paragraph("Type Changes Triggered During Imputation", styles["H3"]))
        rows = [
            [tc.get("column"), tc.get("from"), tc.get("to")]
            for tc in type_changes_during_imp
        ]
        flow.append(_build_data_table(
            ["Column", "From", "To"], rows,
            col_widths=[7 * cm, 5 * cm, 5 * cm],
            body_font_size=9,
        ))

    return flow


def _section_target_and_balancing(styles, ctx, tmp_dir, sec_num=6):
    """Section — Target variable + class distribution + balancing."""
    flow = []

    target = ctx.get("target")
    n_classes = ctx.get("n_classes")
    target_distribution = ctx.get("target_distribution")
    # Expected: list of {"label", "count", "ratio"}
    history = ctx.get("workflow_history") or []
    balance_events = [e for e in history if e.get("action") == "balancing_applied"]
    used_balanced = ctx.get("used_balanced_data")

    if not (target or target_distribution or balance_events):
        return flow

    flow.append(Paragraph(f"{sec_num}. Target Variable & Class Distribution", styles["H1"]))

    if target:
        cls_kind = ("binary classification" if n_classes == 2
                    else f"multi-class classification ({n_classes} classes)")
        flow.append(Paragraph(
            f"The target variable selected for prediction is <b>{target}</b>. "
            f"This is a <b>{cls_kind}</b> problem.",
            styles["Body"],
        ))

        # Binary encoding note: if the target was binary-encoded and one encoded
        # class groups multiple original categories, surface that mapping clearly.
        enc_event = next(
            (e for e in history
             if e.get("action") == "categorical_encoded"
             and (
                 (e.get("details") or {}).get("column_display") == target
                 or (e.get("details") or {}).get("column_internal") == target
             )
             and (e.get("details") or {}).get("mode") == "binary"),
            None,
        )
        if enc_event:
            human = ((enc_event.get("details") or {})
                     .get("mapping_payload", {})
                     .get("human_readable") or {})
            multi_groups = {
                k: v for k, v in human.items()
                if isinstance(v, list) and len(v) > 1
            }
            if multi_groups:
                note_lines = "; ".join(
                    f"Class {k} groups: {', '.join(str(x) for x in v)}"
                    for k, v in multi_groups.items()
                )
                flow.append(_build_callout_box(
                    "Binary Encoding Note",
                    f"The target variable was binary-encoded from multiple original "
                    f"categories. {note_lines}.",
                    color="warning",
                ))

    # Distribution chart (before balancing if balancing applied, otherwise current)
    if target_distribution:
        chart_path = _chart_class_distribution(
            target_distribution, tmp_dir,
            title_suffix="Original" if balance_events else None,
        )
        if chart_path:
            flow.append(Spacer(1, 0.2 * cm))
            img = _report_image(chart_path, width=15 * cm)
            if img:
                flow.append(img)
            flow.append(Paragraph("Figure: Target class distribution.",
                                  styles["Caption"]))

        # Distribution table
        flow.append(Spacer(1, 0.2 * cm))
        rows = []
        for c in target_distribution:
            rows.append([
                str(c.get("label")),
                _fmt_int(c.get("count")),
                _fmt_pct(c.get("ratio"), 1),
            ])
        flow.append(_build_data_table(
            ["Class", "Count", "Percentage"],
            rows,
            col_widths=[5 * cm, 6 * cm, 6 * cm],
            body_font_size=9,
        ))

    # ---- Balancing ----
    if balance_events:
        flow.append(Spacer(1, 0.3 * cm))
        flow.append(Paragraph(f"{sec_num}.1 Class Balancing Applied", styles["H2"]))

        latest = balance_events[-1]
        before = latest.get("before") or {}
        after = latest.get("after") or {}
        details = latest.get("details") or {}

        flow.append(Paragraph(
            f"To address class imbalance, the user applied "
            f"<b>{details.get('method', 'a balancing technique')}</b> with "
            f"<i>strategy={details.get('strategy', 'auto')}</i>.",
            styles["Body"],
        ))

        info_pairs = [
            ("Method", details.get("method", "—")),
            ("Strategy", details.get("strategy", "—")),
            ("Imbalance Ratio Before", _fmt_num(before.get("imbalance_ratio"), 2)),
            ("Imbalance Ratio After", _fmt_num(after.get("imbalance_ratio"), 2)),
            ("Status", "Balanced" if after.get("is_balanced") else "Improved"),
        ]
        flow.append(_build_kv_table(info_pairs))
        flow.append(Spacer(1, 0.3 * cm))

        # Comparison chart
        if before.get("labels") and after.get("labels"):
            chart_path = _chart_balancing_comparison(
                before["labels"], after["labels"], tmp_dir,
            )
            if chart_path:
                img = _report_image(chart_path, width=15 * cm)
                if img:
                    flow.append(img)
                flow.append(Paragraph(
                    "Figure: Class distribution before vs after balancing.",
                    styles["Caption"]))

            # Side-by-side comparison table
            after_map = {str(c["label"]): c for c in after["labels"]}
            rows = []
            for b in before["labels"]:
                lbl = str(b["label"])
                a = after_map.get(lbl, {})
                rows.append([
                    lbl,
                    _fmt_int(b.get("count")),
                    _fmt_pct(b.get("ratio")),
                    _fmt_int(a.get("count")),
                    _fmt_pct(a.get("ratio")),
                ])
            flow.append(Spacer(1, 0.2 * cm))
            flow.append(_build_data_table(
                ["Class", "Count Before", "% Before", "Count After", "% After"],
                rows,
                col_widths=[3 * cm, 3.5 * cm, 3 * cm, 3.5 * cm, 3 * cm],
                body_font_size=9,
            ))
    elif used_balanced:
        flow.append(Spacer(1, 0.3 * cm))
        flow.append(Paragraph(
            f"Class balancing was applied during training using: "
            f"<b>{ctx.get('balancing_method', 'unspecified')}</b>",
            styles["Body"],
        ))
    else:
        flow.append(Spacer(1, 0.2 * cm))
        flow.append(Paragraph(
            "No class balancing was applied; the original class distribution was "
            "used during training.",
            styles["Note"],
        ))

    return flow


def _section_training_config(styles, ctx, sec_num=7):
    """Section — Training Strategy & Selected Models."""
    flow = []

    eval_mode = ctx.get("evaluation_mode")
    test_size = ctx.get("test_size")
    k_folds = ctx.get("k_folds")
    selected_models = ctx.get("selected_models") or []

    if not (eval_mode or selected_models):
        return flow

    flow.append(Paragraph(f"{sec_num}. Training Configuration", styles["H1"]))

    # Strategy explanation
    eval_label = {
        "split": "Train/Test Split",
        "kfold": "K-Fold Cross-Validation",
        "split_kfold": "Train/Test Split + K-Fold Cross-Validation",
    }.get(eval_mode, eval_mode or "—")

    strategy_explanations = {
        "split": (
            "The dataset was divided into a training set (used to fit models) "
            "and a held-out test set (used only for final evaluation). This "
            "approach is fast and well-suited for larger datasets."
        ),
        "kfold": (
            "K-Fold Cross-Validation partitions the data into K equal folds; "
            "in each iteration K-1 folds are used for training and the remaining "
            "fold for evaluation. The final score is averaged across folds, "
            "providing a more robust estimate of generalization performance."
        ),
        "split_kfold": (
            "A hybrid approach: the data is first split into train/test, and "
            "K-Fold CV is performed on the training portion for model selection "
            "and hyperparameter tuning. The held-out test set provides an "
            "unbiased final evaluation."
        ),
    }

    flow.append(Paragraph(f"{sec_num}.1 Evaluation Strategy", styles["H2"]))
    flow.append(Paragraph(
        f"<b>Strategy:</b> {eval_label}<br/>"
        + strategy_explanations.get(eval_mode, ""),
        styles["Body"],
    ))

    config_pairs = [("Strategy", eval_label)]
    if test_size is not None:
        config_pairs.append(("Test Size", f"{int(test_size * 100)}%"))
    if k_folds is not None:
        config_pairs.append(("Number of Folds (K)", str(k_folds)))
    if ctx.get("random_state") is not None:
        config_pairs.append(("Random State", str(ctx.get("random_state"))))

    flow.append(_build_kv_table(config_pairs))
    flow.append(Spacer(1, 0.3 * cm))

    # Selected models
    if selected_models:
        flow.append(Paragraph(f"{sec_num}.2 Selected Models", styles["H2"]))
        flow.append(Paragraph(
            f"The user selected <b>{len(selected_models)}</b> model(s) for "
            f"training and comparison.",
            styles["Body"],
        ))

        # Build model description table
        model_descriptions = {
            "Logistic Regression": "Linear model with regularization; fast and interpretable baseline.",
            "SVM": "Support Vector Machine; finds optimal decision boundary in high dimensions.",
            "KNN": "K-Nearest Neighbors; instance-based, sensitive to feature scaling.",
            "Naive Bayes": "Probabilistic classifier based on Bayes' theorem with feature independence assumption.",
            "Neural Network": "Multi-layer perceptron; learns non-linear patterns via backpropagation.",
            "Decision Tree": "Tree-based model; interpretable but prone to overfitting alone.",
            "Random Forest": "Ensemble of decision trees; robust and handles non-linearity well.",
            "AdaBoost": "Adaptive boosting; sequentially focuses on misclassified samples.",
            "XGBoost": "Gradient-boosted trees; state-of-the-art performance on tabular data.",
            "LightGBM": "Fast gradient boosting; histogram-based, very efficient on large datasets.",
            "CatBoost": "Gradient boosting with native categorical handling.",
        }

        rows = []
        for m in selected_models:
            desc = model_descriptions.get(m, "—")
            rows.append([m, desc])

        flow.append(_build_data_table(
            ["Model", "Description"], rows,
            col_widths=[5 * cm, 12 * cm],
            body_font_size=8.5,
        ))

    return flow


def _section_feature_selection(styles, ctx, tmp_dir, sec_num=8):
    """Section — Feature Selection (ranking + global/per-model)."""
    flow = []
    history = ctx.get("workflow_history") or []
    fs_events = [e for e in history if e.get("step") == "feature_ranking"]
    use_fs = ctx.get("use_feature_selection")
    selected_features = ctx.get("selected_features") or []
    feature_ranking = ctx.get("feature_ranking")
    # Expected: {"method", "scoring", "scores": {feat: score, ...}}
    fs_mode = ctx.get("feature_selection_mode")  # "global" or "per_model"
    per_model_features = ctx.get("per_model_features")
    # Expected: {model_name: [feat1, feat2, ...]}
    selection_origin = ctx.get("feature_selection_origin")  # "auto" or "manual"

    if not (fs_events or use_fs or feature_ranking):
        return flow

    flow.append(Paragraph(f"{sec_num}. Feature Selection", styles["H1"]))

    if not use_fs and feature_ranking:
        flow.append(_build_callout_box(
            "Note",
            "Feature ranking was computed but feature selection was <b>not</b> "
            "applied to training. All available features were used.",
            color="warning",
        ))
        flow.append(Spacer(1, 0.2 * cm))

    # Configuration
    method = None
    if fs_events:
        method = (fs_events[-1].get("details") or {}).get("method")
    if feature_ranking:
        method = method or feature_ranking.get("method")

    config_pairs = []
    if method:
        config_pairs.append(("Ranking Method", method.upper() if isinstance(method, str) else method))
    if feature_ranking and feature_ranking.get("scoring"):
        config_pairs.append(("Scoring Metric", feature_ranking["scoring"]))
    if fs_mode:
        config_pairs.append(("Selection Mode", fs_mode.replace("_", "-").title()))
    if selection_origin:
        config_pairs.append((
            "Selection Source",
            "Manual (user-chosen)" if selection_origin == "manual"
            else "Automatic (system-recommended)",
        ))
    if use_fs and selected_features:
        config_pairs.append(("Features Used in Training", str(len(selected_features))))

    if config_pairs:
        flow.append(Paragraph(f"{sec_num}.1 Configuration", styles["H2"]))
        flow.append(_build_kv_table(config_pairs))
        flow.append(Spacer(1, 0.3 * cm))

    # Ranking chart
    if feature_ranking and feature_ranking.get("scores"):
        scores_dict = feature_ranking["scores"]
        feats = list(scores_dict.keys())
        vals = list(scores_dict.values())

        chart_path = _chart_feature_ranking(feats, vals, tmp_dir,
                                            method_name=method or "")
        if chart_path:
            flow.append(Paragraph(f"{sec_num}.2 Feature Ranking Results", styles["H2"]))
            img = _report_image(chart_path, width=16 * cm)
            if img:
                flow.append(img)
            flow.append(Paragraph(
                f"Figure: Feature importance scores by {method or 'ranking method'}.",
                styles["Caption"],
            ))

        # Top 15 in table
        ranked = sorted(zip(feats, vals), key=lambda x: x[1], reverse=True)[:15]
        rows = [
            [str(i + 1), f, _fmt_num(s, 4)]
            for i, (f, s) in enumerate(ranked)
        ]
        flow.append(_build_data_table(
            ["Rank", "Feature", "Score"], rows,
            col_widths=[2 * cm, 9 * cm, 6 * cm],
            body_font_size=9,
        ))
        flow.append(Spacer(1, 0.3 * cm))

    # Selected features (global mode)
    if use_fs and fs_mode != "per_model" and selected_features:
        flow.append(Paragraph(f"{sec_num}.3 Selected Features (Global)", styles["H2"]))
        flow.append(Paragraph(
            f"The same set of <b>{len(selected_features)}</b> feature(s) was used "
            "for all models:",
            styles["Body"],
        ))
        rows = [[str(i + 1), f] for i, f in enumerate(selected_features)]
        flow.append(_build_data_table(
            ["#", "Feature Name"], rows,
            col_widths=[2 * cm, 15 * cm],
            body_font_size=9,
        ))

    # Per-model features
    if use_fs and fs_mode == "per_model" and per_model_features:
        flow.append(Paragraph(f"{sec_num}.3 Selected Features (Per Model)", styles["H2"]))
        flow.append(Paragraph(
            "Each model received its own optimized feature subset:",
            styles["Body"],
        ))
        rows = []
        for model_name, feats in per_model_features.items():
            if not feats:
                feats_str = "All features"
                n_feats = "—"
            else:
                feats_str = ", ".join(feats[:15])
                if len(feats) > 15:
                    feats_str += f" (+{len(feats) - 15} more)"
                n_feats = str(len(feats))
            rows.append([model_name, n_feats, feats_str])

        flow.append(_build_data_table(
            ["Model", "# Features", "Features"], rows,
            col_widths=[4 * cm, 2 * cm, 11 * cm],
            body_font_size=8.5,
        ))

    return flow


def _section_optimization(styles, ctx, sec_num=9):
    """Section — Hyperparameter Optimization."""
    flow = []
    history = ctx.get("workflow_history") or []
    opt_events = [e for e in history if e.get("step") == "optimization"]
    opt_results = ctx.get("optimization_results") or []
    use_optimization = ctx.get("use_optimization")
    optimized_used_models = ctx.get("optimized_used_models") or []
    use_optimized_params = ctx.get("use_optimized_params")

    if not (opt_events or opt_results):
        return flow

    # Human-friendly label maps
    _metric_labels = {
        "f1": "F1", "accuracy": "Accuracy", "precision": "Precision",
        "recall": "Recall", "auc": "AUC-ROC", "auc_roc": "AUC-ROC",
    }
    _method_labels = {"grid": "Grid Search", "random": "Random Search"}
    _level_labels = {"fast": "Fast", "balanced": "Balanced", "deep": "Deep"}

    flow.append(Paragraph(f"{sec_num}. Hyperparameter Optimization", styles["H1"]))
    flow.append(Paragraph(
        "Hyperparameter optimization searches across parameter combinations to "
        "improve each model's performance. Results for each optimized model are "
        "shown below, including the search configuration, score improvement, and "
        "whether optimized parameters were applied in the final training run.",
        styles["Body"],
    ))

    # ── Optimization Results table ──
    if opt_results:
        flow.append(Paragraph(f"{sec_num}.1 Optimization Results", styles["H2"]))
        rows = []
        for r in opt_results:
            model_nm = r.get("model_name", "—")
            raw_metric = (r.get("optimization_metric") or "f1").lower()
            raw_method = (r.get("optimization_method") or "—").lower()
            raw_level = (r.get("optimization_level") or "—").lower()
            metric_lbl = _metric_labels.get(raw_metric, raw_metric.upper())
            method_lbl = _method_labels.get(raw_method, raw_method.title())
            level_lbl = _level_labels.get(raw_level, raw_level.title())
            trials = str(r.get("num_trials") or "—")
            default_s = _fmt_num(r.get("default_score"), 4)
            best_s = _fmt_num(r.get("best_score"), 4)
            imp = r.get("improvement")
            imp_str = (f"+{imp:.4f}" if imp is not None and imp >= 0
                       else (_fmt_num(imp, 4) if imp is not None else "—"))
            used = "Yes" if model_nm in optimized_used_models else "No"
            status = (r.get("optimization_status") or "—").replace("_", " ").title()
            rows.append([
                model_nm, metric_lbl, method_lbl, level_lbl,
                trials, default_s, best_s, imp_str, used, status,
            ])

        flow.append(_build_data_table(
            ["Model", "Optimized For", "Search Method", "Depth",
             "Trials", "Default", "Best", "Improvement", "Used", "Status"],
            rows,
            col_widths=[3.0*cm, 2.2*cm, 2.6*cm, 2.0*cm,
                        1.5*cm, 1.8*cm, 1.8*cm, 2.2*cm, 1.5*cm, 2.4*cm],
            body_font_size=8,
        ))
        flow.append(Spacer(1, 0.3 * cm))

        if not use_optimized_params:
            flow.append(_build_callout_box(
                "Note",
                "Optimization was performed but the user did <b>not</b> apply "
                "optimized parameters during final training. Default model parameters "
                "were used.",
                color="warning",
            ))

    # ── Best Parameters table ──
    params_to_show = [
        r for r in opt_results
        if (r.get("best_params") or {})
        and r.get("optimization_status") == "success"
    ]
    if params_to_show:
        flow.append(Paragraph(f"{sec_num}.2 Best Parameters Per Model", styles["H2"]))
        if optimized_used_models:
            flow.append(Paragraph(
                "The following optimized hyperparameters were selected by the search "
                "algorithm. Models marked <b>Used in Training</b> had these parameters "
                "applied during the final training run.",
                styles["Body"],
            ))
        else:
            flow.append(Paragraph(
                "The following optimized hyperparameters were found by the search "
                "algorithm (not applied in final training).",
                styles["Body"],
            ))

        param_rows = []
        for r in params_to_show:
            model_nm = r.get("model_name", "—")
            params_clean = {
                k.replace("classifier__", ""): v
                for k, v in (r.get("best_params") or {}).items()
            }
            pairs_str = ", ".join(f"{k}={v}" for k, v in params_clean.items())
            used_lbl = "Yes" if model_nm in optimized_used_models else "No"
            param_rows.append([model_nm, used_lbl, pairs_str])

        flow.append(_build_data_table(
            ["Model", "Used", "Best Parameters"],
            param_rows,
            col_widths=[3.5 * cm, 1.5 * cm, 12 * cm],
            body_font_size=8.5,
        ))
        flow.append(Spacer(1, 0.2 * cm))

    return flow


def _section_training_results(styles, ctx, tmp_dir, sec_num=10):
    """Section — Training Results, Error Metrics, Confusion Matrix, Overfitting."""
    flow = []
    model_results = ctx.get("model_results") or []
    if not model_results:
        return flow

    n_classes = ctx.get("n_classes")
    is_binary = (n_classes == 2)
    sort_metric = ctx.get("sort_metric") or "f1"

    flow.append(Paragraph(f"{sec_num}. Model Training Results", styles["H1"]))
    flow.append(Paragraph(
        "All selected models were trained and evaluated on the configured "
        f"evaluation strategy. Below, results are sorted by <b>{sort_metric.upper()}</b> "
        "(the metric the user selected for ranking).",
        styles["Body"],
    ))

    # Sort by user's chosen metric
    sorted_results = sorted(
        model_results,
        key=lambda r: (r.get(sort_metric) if r.get(sort_metric) is not None else -1),
        reverse=True,
    )

    # ---- Main metrics table ----
    flow.append(Paragraph(f"{sec_num}.1 Performance Metrics", styles["H2"]))
    rows = []
    for i, r in enumerate(sorted_results, start=1):
        rank_label = "★ 1" if i == 1 else str(i)
        rows.append([
            rank_label,
            r.get("model_name", "—"),
            _fmt_pct(r.get("accuracy")),
            _fmt_pct(r.get("precision")),
            _fmt_pct(r.get("recall")),
            _fmt_pct(r.get("f1")),
            _fmt_num(r.get("auc"), 4),
        ])
    flow.append(_build_data_table(
        ["#", "Model", "Accuracy", "Precision", "Recall", "F1", "AUC-ROC"],
        rows,
        col_widths=[1.2 * cm, 4.3 * cm, 2.3 * cm, 2.3 * cm, 2.2 * cm, 2.2 * cm, 2.5 * cm],
        body_font_size=9,
    ))
    flow.append(Spacer(1, 0.3 * cm))

    # ---- Comparison chart ----
    chart_path = _chart_models_comparison(
        [r.get("model_name", "—") for r in sorted_results],
        [r.get(sort_metric) for r in sorted_results],
        sort_metric.upper(),
        tmp_dir,
    )
    if chart_path:
        img = _report_image(chart_path, width=15 * cm)
        if img:
            flow.append(img)
        flow.append(Paragraph(
            f"Figure: Model comparison ranked by {sort_metric.upper()}.",
            styles["Caption"],
        ))
        flow.append(Spacer(1, 0.3 * cm))

    # ---- Error Metrics (binary only) ----
    if is_binary:
        flow.append(Paragraph(f"{sec_num}.2 Error Metrics (Binary Classification)", styles["H2"]))
        flow.append(Paragraph(
            "For binary classification, error decomposition reveals which type "
            "of mistake each model is more prone to: false positives (FP) "
            "indicate over-predicting the positive class, while false negatives (FN) "
            "indicate missing positive cases.",
            styles["Body"],
        ))

        rows = []
        for r in sorted_results:
            cm_counts = r.get("cm") or {}
            tp = cm_counts.get("tp", 0)
            tn = cm_counts.get("tn", 0)
            fp = cm_counts.get("fp", 0)
            fn = cm_counts.get("fn", 0)
            total = tp + tn + fp + fn
            err_rate = (fp + fn) / total if total else 0
            specificity = tn / (tn + fp) if (tn + fp) else 0
            npv = tn / (tn + fn) if (tn + fn) else 0
            rows.append([
                r.get("model_name", "—"),
                str(tp), str(tn), str(fp), str(fn),
                _fmt_pct(err_rate),
                _fmt_pct(specificity),
                _fmt_pct(npv),
            ])

        flow.append(_build_data_table(
            ["Model", "TP", "TN", "FP", "FN", "Error Rate", "Specificity", "NPV"],
            rows,
            col_widths=[3.5 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm,
                        2.3 * cm, 2.3 * cm, 2.3 * cm],
            body_font_size=8,
        ))
        flow.append(Spacer(1, 0.3 * cm))

    # ---- Confusion Matrices ----
    confusion_matrix_count = int(ctx.get("confusion_matrix_count") or 3)
    confusion_matrix_count = max(1, min(10, confusion_matrix_count))
    flow.append(Paragraph(f"{sec_num}.3 Confusion Matrices", styles["H2"]))
    flow.append(Paragraph(
        f"Confusion matrices for the top {min(confusion_matrix_count, len(sorted_results))} model(s) "
        "are shown below — both as a heatmap visualization and as a tabular summary. "
        "Axes always use numeric class labels (0, 1, 2 …). "
        "If a label mapping exists it is shown above each matrix.",
        styles["Body"],
    ))

    class_labels = ctx.get("class_labels")  # optional, e.g. ["Healthy", "Diseased"]

    for r in sorted_results[:confusion_matrix_count]:
        cm_data = r.get("cm")
        if not cm_data and r.get("cm_matrix"):
            cm_data = {"matrix": r.get("cm_matrix")}
        if not cm_data:
            continue

        model_name = r.get("model_name", "—")
        flow.append(Paragraph(f"Confusion Matrix — {model_name}", styles["H3"]))

        # Determine number of classes for this matrix
        if "tn" in cm_data:
            n_cm = 2
        elif "matrix" in cm_data:
            n_cm = len(cm_data["matrix"])
        else:
            n_cm = 0

        # Legend: show class label mapping ABOVE the matrix if available
        if class_labels and n_cm > 0:
            mapping_lines = "  ".join(
                f"<b>{i}</b> = {class_labels[i]}"
                for i in range(min(n_cm, len(class_labels)))
            )
            flow.append(_build_callout_box(
                "Class Label Mapping",
                f"Class index → original label:  {mapping_lines}",
                color="info",
            ))
            flow.append(Spacer(1, 0.15 * cm))

        # Visual chart (always uses numeric labels internally)
        chart_path = _chart_confusion_matrix(cm_data, model_name, tmp_dir)
        if chart_path:
            img = _report_image(chart_path, width=13 * cm)
            if img:
                # Centre the image on the page
                img_table = Table([[img]], colWidths=[17 * cm])
                img_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
                flow.append(img_table)

        # Tabular form — always numeric labels
        if "tn" in cm_data:
            cm_table_data = [
                ["", "Predicted: 0", "Predicted: 1"],
                ["Actual: 0", str(cm_data.get("tn", 0)), str(cm_data.get("fp", 0))],
                ["Actual: 1", str(cm_data.get("fn", 0)), str(cm_data.get("tp", 0))],
            ]
            cm_table = Table(cm_table_data, colWidths=[5 * cm, 5 * cm, 5 * cm])
            cm_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
                ("BACKGROUND", (0, 0), (0, -1), PRIMARY_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), UNICODE_FONT_BOLD),
                ("FONTNAME", (0, 0), (0, -1), UNICODE_FONT_BOLD),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ("BACKGROUND", (1, 1), (1, 1), SUCCESS_LIGHT),
                ("BACKGROUND", (2, 2), (2, 2), SUCCESS_LIGHT),
                ("BACKGROUND", (2, 1), (2, 1), DANGER_LIGHT),
                ("BACKGROUND", (1, 2), (1, 2), DANGER_LIGHT),
            ]))
            flow.append(cm_table)
        elif "matrix" in cm_data and n_cm > 0:
            # Multi-class tabular form
            num_lbls = [str(i) for i in range(n_cm)]
            header_row = [""] + [f"Pred: {l}" for l in num_lbls]
            matrix = cm_data["matrix"]
            cm_table_data = [header_row] + [
                [f"Actual: {num_lbls[i]}"] + [str(_safe_int(matrix[i][j], 0)) for j in range(n_cm)]
                for i in range(n_cm)
            ]
            col_w = (17 * cm) / (n_cm + 1)
            cm_table = Table(cm_table_data, colWidths=[col_w] * (n_cm + 1))
            diag_cmds = [
                ("BACKGROUND", (j + 1, j + 1), (j + 1, j + 1), SUCCESS_LIGHT)
                for j in range(n_cm)
            ]
            cm_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
                ("BACKGROUND", (0, 0), (0, -1), PRIMARY_COLOR),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), UNICODE_FONT_BOLD),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ] + diag_cmds))
            flow.append(cm_table)

        flow.append(Paragraph(
            "Green cells = correct predictions (diagonal). "
            + ("Numeric labels 0/1 correspond to the class mapping shown above."
               if class_labels else ""),
            styles["Caption"]))
        flow.append(Spacer(1, 0.3 * cm))

    # ---- Overfitting & diagnostic checks ----
    flow.append(Paragraph(f"{sec_num}.4 Overfitting & Generalization Diagnostics", styles["H2"]))
    flow.append(Paragraph(
        "Each model's training and evaluation scores are compared to detect "
        "potential overfitting. A small gap between train and test scores "
        "indicates healthy generalization; a large gap signals overfitting.",
        styles["Body"],
    ))

    # Map sort_metric to overfitting dict key suffix (e.g. "auc_roc" -> "auc")
    _metric_key_map = {"auc_roc": "auc", "auc-roc": "auc"}
    _norm_metric = _metric_key_map.get((sort_metric or "f1").lower(), (sort_metric or "f1").lower())
    _train_key = f"train_{_norm_metric}"
    _test_key = f"test_{_norm_metric}"
    _gap_key = f"gap_{_norm_metric}"

    # Determine whether train/test scores are available across any model
    has_train_score = any(
        (r.get("diagnostics") or {}).get("overfitting", {}).get(_train_key) is not None
        for r in sorted_results
    )
    has_test_score = any(
        (r.get("diagnostics") or {}).get("overfitting", {}).get(_test_key) is not None
        for r in sorted_results
    )

    rows = []
    for r in sorted_results:
        diag = r.get("diagnostics") or {}
        over = diag.get("overfitting") or {}
        train_score = over.get(_train_key)
        test_score = over.get(_test_key)
        gap = over.get(_gap_key) if over.get(_gap_key) is not None else over.get("gap_f1") or over.get("gap")

        row = [r.get("model_name", "—")]
        if has_train_score:
            row.append(_fmt_num(train_score, 4) if train_score is not None else "—")
        if has_test_score:
            row.append(_fmt_num(test_score, 4) if test_score is not None else "—")
        row.append(_fmt_num(gap, 4) if gap is not None else "—")
        row.append(over.get("title", "—"))
        rows.append(row)

    _metric_label = _norm_metric.upper()
    headers = ["Model"]
    if has_train_score:
        headers.append(f"Train ({_metric_label})")
    if has_test_score:
        headers.append(f"Test ({_metric_label})")
    headers += [f"Gap ({_metric_label})", "Assessment"]

    # Build column widths so the last column (Assessment) absorbs remaining space
    base_widths = [4.0 * cm]
    if has_train_score:
        base_widths.append(2.3 * cm)
    if has_test_score:
        base_widths.append(2.3 * cm)
    base_widths.append(2.0 * cm)   # Gap
    remaining = 17 * cm - sum(base_widths)
    base_widths.append(max(remaining, 3.5 * cm))

    flow.append(_build_data_table(
        headers, rows,
        col_widths=base_widths,
        body_font_size=8.5,
    ))

    if not has_train_score and not has_test_score:
        flow.append(Paragraph(
            "Note: Train and test scores were not recorded in the diagnostics for "
            "this run. Only the generalization gap is available.",
            styles["Note"],
        ))

    return flow


def _section_xai(styles, ctx, sec_num=11):
    """Section — Explainable AI (PIA, SHAP, LIME, DiCE)."""
    flow = []
    history = ctx.get("workflow_history") or []
    xai_events = [e for e in history if e.get("step") == "xai"]
    xai_results = ctx.get("xai_results") or {}
    # Expected: {"pia": [{model_name, top_features: [(feat, score), ...]}, ...],
    #            "shap": [...], "lime_global": [...], "lime_local": [...],
    #            "dice": [...]}

    flow.append(Paragraph(f"{sec_num}. Explainable AI (XAI) Analysis", styles["H1"]))

    if not xai_events:
        flow.append(Paragraph(
            "No explainability methods were applied in this workflow. The "
            "section is included for completeness; no XAI results are available.",
            styles["Note"],
        ))
        return flow

    flow.append(Paragraph(
        "Explainable AI methods help interpret <i>why</i> a model makes its "
        "predictions. The user applied the following XAI techniques:",
        styles["Body"],
    ))
    flow.append(Spacer(1, 0.2 * cm))

    # Group XAI events by method
    pia_events = [e for e in xai_events if e.get("action") == "pia_analysis_run"]
    shap_events = [e for e in xai_events if e.get("action") == "shap_analysis_run"]
    lime_g_events = [e for e in xai_events if e.get("action") == "lime_global_analysis_run"]
    lime_l_events = [e for e in xai_events if e.get("action") == "lime_local_analysis_run"]
    dice_events = [e for e in xai_events if e.get("action") == "dice_analysis_run"]

    # --- 11.1 PIA ---
    if pia_events:
        models_used = sorted({(e.get("details") or {}).get("model_name", "—")
                              for e in pia_events})
        flow.append(Paragraph(f"{sec_num}.1 Permutation Importance Analysis (PIA)", styles["H2"]))
        flow.append(Paragraph(
            "<b>PIA</b> measures how much a model's performance drops when each "
            "feature's values are randomly shuffled. Larger drops indicate more "
            "important features. <br/>"
            f"<b>Models analyzed:</b> {', '.join(models_used)}",
            styles["Body"],
        ))

        for e in pia_events:
            d = e.get("details") or {}
            model_name = d.get("model_name", "—")
            flow.append(Paragraph(f"PIA — {model_name}", styles["H3"]))

            config_pairs = [
                ("Top N", str(d.get("top_n", "—"))),
                ("Repeats", str(d.get("n_repeats", "—"))),
                ("Run Time", _ts_to_human(e.get("timestamp"))),
            ]
            flow.append(_build_kv_table(config_pairs))

            # Top features for this run if available
            pia_data = xai_results.get("pia") or []
            entry = next((p for p in pia_data if p.get("model_name") == model_name), None)
            if entry:
                result_obj = entry.get("result") or {}
                rows_data = result_obj.get("rows") or []
                if rows_data:
                    flow.append(Spacer(1, 0.15 * cm))
                    rows = []
                    for item in rows_data[:15]:
                        rank = str(item.get("rank", "—"))
                        feat = item.get("display_name") or item.get("name") or "—"
                        importance = _fmt_num(item.get("importance"), 4)
                        std_val = item.get("std")
                        std = _fmt_num(std_val, 4) if std_val is not None else "—"
                        rows.append([rank, feat, importance, std])
                    flow.append(_build_data_table(
                        ["Rank", "Feature", "Importance", "Std"], rows,
                        col_widths=[2 * cm, 9 * cm, 3.5 * cm, 2.5 * cm],
                        body_font_size=8.5,
                    ))
                abs_plots = entry.get("abs_plots") or {}
                bar_img = _report_image(abs_plots.get("bar_plot"), width=16 * cm)
                if bar_img:
                    flow.append(Spacer(1, 0.3 * cm))
                    flow.append(bar_img)
            flow.append(Spacer(1, 0.1 * cm))
            flow.append(Paragraph(
                "<b>Interpretation:</b> Features with larger importance values have a "
                "stronger effect on the model. When these features are randomly shuffled, "
                "the model performance decreases more, indicating that the model relies "
                "on them heavily.",
                styles["Body"],
            ))
            flow.append(Spacer(1, 0.25 * cm))

    # --- 11.2 SHAP ---
    if shap_events:
        models_used = sorted({(e.get("details") or {}).get("model_name", "—")
                              for e in shap_events})
        flow.append(Paragraph(f"{sec_num}.2 SHAP — Global Feature Attribution", styles["H2"]))
        flow.append(Paragraph(
            "<b>SHAP</b> (SHapley Additive exPlanations) decomposes each prediction "
            "into per-feature contributions using a game-theoretic framework. "
            "Aggregated globally, SHAP reveals which features drive the model "
            "across all instances.<br/>"
            f"<b>Models analyzed:</b> {', '.join(models_used)}",
            styles["Body"],
        ))

        for e in shap_events:
            d = e.get("details") or {}
            model_name = d.get("model_name", "—")
            flow.append(Paragraph(f"SHAP — {model_name}", styles["H3"]))

            shap_data = xai_results.get("shap") or []
            entry = next((s for s in shap_data if s.get("model_name") == model_name), None)
            result_obj = (entry.get("result") or {}) if entry else {}
            sample_info = result_obj.get("sample_size_info") or {}
            class_info = result_obj.get("class_explained") or {}
            eff_samples = sample_info.get("effective_sample_size") or d.get("max_samples", "—")
            exp_class = str(class_info.get("explained_class", "—"))
            clamped = sample_info.get("sample_size_clamped", False)
            req_samples = sample_info.get("requested_sample_size")
            sample_label = str(eff_samples)
            if clamped and req_samples:
                sample_label += f" (requested {req_samples}, clamped to dataset)"
            config_pairs = [
                ("Top N", str(d.get("top_n", "—"))),
                ("Sample Size", sample_label),
                ("Explained Class", exp_class),
                ("Run Time", _ts_to_human(e.get("timestamp"))),
            ]
            flow.append(_build_kv_table(config_pairs))

            if entry:
                gi_data = result_obj.get("global_importance") or []
                if gi_data:
                    flow.append(Spacer(1, 0.15 * cm))
                    rows = []
                    for item in gi_data[:15]:
                        rank = str(item.get("rank", "—"))
                        feat = item.get("display_name") or item.get("name") or "—"
                        importance = _fmt_num(item.get("importance"), 4)
                        rows.append([rank, feat, importance])
                    flow.append(_build_data_table(
                        ["Rank", "Feature", "Mean |SHAP|"], rows,
                        col_widths=[2 * cm, 9 * cm, 6 * cm],
                        body_font_size=8.5,
                    ))
                abs_plots = entry.get("abs_plots") or {}
                bar_img = _report_image(abs_plots.get("bar_plot"), width=16 * cm)
                if bar_img:
                    flow.append(Spacer(1, 0.3 * cm))
                    flow.append(bar_img)
                beeswarm_img = _report_image(abs_plots.get("beeswarm_plot"), width=16 * cm)
                if beeswarm_img:
                    flow.append(Spacer(1, 0.2 * cm))
                    flow.append(beeswarm_img)
            flow.append(Spacer(1, 0.1 * cm))
            flow.append(Paragraph(
                "<b>Interpretation:</b> A higher mean |SHAP| value means the feature has a "
                "stronger average impact on the model's predictions. This does not mean the "
                "feature always increases the prediction; it means the feature is influential overall.",
                styles["Body"],
            ))
            flow.append(Spacer(1, 0.25 * cm))

    # --- 11.3 LIME (Global + Local) ---
    if lime_g_events or lime_l_events:
        flow.append(Paragraph(f"{sec_num}.3 LIME — Local Interpretability", styles["H2"]))
        flow.append(Paragraph(
            "<b>LIME</b> (Local Interpretable Model-agnostic Explanations) "
            "approximates the model locally with a simple surrogate to reveal "
            "which features drove a specific prediction.",
            styles["Body"],
        ))

        lime_g_data = xai_results.get("lime_global") or []
        lime_l_data = xai_results.get("lime_local") or []

        if lime_g_events:
            for e in lime_g_events:
                d = e.get("details") or {}
                model_name = d.get("model_name", "—")
                flow.append(Paragraph(f"LIME Global — {model_name}", styles["H3"]))
                entry = next((g for g in lime_g_data if g.get("model_name") == model_name), None)
                lime_result_obj = (entry.get("result") or {}) if entry else {}
                lime_class_info = lime_result_obj.get("class_explained") or {}
                exp_class = str(lime_class_info.get("explained_class", "—"))
                config_pairs = [
                    ("Model", model_name),
                    ("Mode", "Global"),
                    ("# Samples", str(d.get("n_samples", "—"))),
                    ("Top N", str(d.get("top_n", "—"))),
                    ("Explained Class", exp_class),
                    ("Run Time", _ts_to_human(e.get("timestamp"))),
                ]
                flow.append(_build_kv_table(config_pairs))
                if entry:
                    result_obj = entry.get("result") or {}
                    gi_data = result_obj.get("global_importance") or []
                    if gi_data:
                        flow.append(Spacer(1, 0.15 * cm))
                        rows = []
                        for item in gi_data[:15]:
                            rank = str(item.get("rank", "—"))
                            feat = item.get("display_name") or item.get("name") or "—"
                            importance = _fmt_num(item.get("importance"), 4)
                            feat_type = str(item.get("type", "—"))
                            rows.append([rank, feat, importance, feat_type])
                        flow.append(_build_data_table(
                            ["Rank", "Feature", "Mean |Contribution|", "Type"], rows,
                            col_widths=[2 * cm, 8 * cm, 4 * cm, 3 * cm],
                            body_font_size=8.5,
                        ))
                    abs_plots = entry.get("abs_plots") or {}
                    bar_img = _report_image(abs_plots.get("bar_plot"), width=16 * cm)
                    if bar_img:
                        flow.append(Spacer(1, 0.3 * cm))
                        flow.append(bar_img)
                flow.append(Spacer(1, 0.1 * cm))
                flow.append(Paragraph(
                    "<b>Interpretation:</b> LIME Global summarizes how often and how strongly "
                    "features contribute across many local explanations. Larger mean absolute "
                    "contribution values indicate features that frequently influence the "
                    "model's decisions.",
                    styles["Body"],
                ))
                flow.append(Spacer(1, 0.25 * cm))

        if lime_l_events:
            for e in lime_l_events:
                d = e.get("details") or {}
                model_name = d.get("model_name", "—")
                sample_index = d.get("sample_index", "—")
                entry = next(
                    (lx for lx in lime_l_data
                     if lx.get("model_name") == model_name
                     and str(lx.get("sample_index", "")) == str(sample_index)),
                    None,
                )
                predicted_class = "—"
                if entry:
                    result_obj = entry.get("result") or {}
                    predicted_class = result_obj.get("predicted_class_name") or "—"
                flow.append(Paragraph(f"LIME Local — {model_name} (Sample #{sample_index})", styles["H3"]))
                config_pairs = [
                    ("Model", model_name),
                    ("Mode", "Local"),
                    ("Sample Index", f"#{sample_index}"),
                    ("Predicted Class", predicted_class),
                    ("Run Time", _ts_to_human(e.get("timestamp"))),
                ]
                flow.append(_build_kv_table(config_pairs))
                if entry:
                    result_obj = entry.get("result") or {}
                    contributions = result_obj.get("contributions") or []
                    if contributions:
                        flow.append(Spacer(1, 0.15 * cm))
                        rows = []
                        for item in contributions[:15]:
                            rule = str(item.get("rule") or item.get("display_feature") or item.get("feature") or "—")
                            if len(rule) > 45:
                                rule = rule[:42] + "..."
                            weight = _fmt_num(item.get("weight"), 4)
                            direction_raw = item.get("direction", "")
                            if direction_raw == "towards_explained_class":
                                direction = "Positive"
                            elif direction_raw == "away_from_explained_class":
                                direction = "Negative"
                            else:
                                direction = str(direction_raw) or "—"
                            val = item.get("value")
                            if val is None:
                                val_str = "—"
                            elif isinstance(val, float):
                                val_str = _fmt_num(val, 3)
                            else:
                                val_str = str(val)[:15]
                            rows.append([rule, weight, direction, val_str])
                        flow.append(_build_data_table(
                            ["Feature / Rule", "Weight", "Direction", "Value"], rows,
                            col_widths=[8 * cm, 3 * cm, 3 * cm, 3 * cm],
                            body_font_size=8.5,
                        ))
                    abs_plots = entry.get("abs_plots") or {}
                    bar_img = _report_image(abs_plots.get("bar_plot"), width=16 * cm)
                    if bar_img:
                        flow.append(Spacer(1, 0.3 * cm))
                        flow.append(bar_img)
                flow.append(Spacer(1, 0.1 * cm))
                flow.append(Paragraph(
                    "<b>Interpretation:</b> This local explanation describes one prediction only. "
                    "Positive weights push the model toward the predicted class, while negative "
                    "weights push against it. Larger absolute weights indicate stronger influence "
                    "for this specific sample.",
                    styles["Body"],
                ))
                flow.append(Spacer(1, 0.25 * cm))

    # --- 11.4 DiCE counterfactuals ---
    # dice_data is the authoritative rich source; dice_events is the fallback
    dice_data = xai_results.get("dice") or []
    print("DICE RICH ENTRIES:", len(dice_data))

    if dice_data or dice_events:
        flow.append(Paragraph(f"{sec_num}.4 DiCE — Counterfactual Explanations", styles["H2"]))
        flow.append(Paragraph(
            "<b>DiCE</b> generates counterfactual examples — minimally-different "
            "feature combinations that flip the model's decision. They answer the "
            "question: <i>'What would need to change for the model to predict "
            "differently?'</i>",
            styles["Body"],
        ))
        flow.append(Spacer(1, 0.15 * cm))

        dice_class_labels = ctx.get("class_labels") or []

        if dice_data:
            # ── Rich rendering: iterate over stored XAI result entries ────
            for e_idx, entry in enumerate(dice_data, start=1):
                result_obj = entry.get("result") or {}
                ev_model = entry.get("model_name", "—")
                ev_sample = entry.get("sample_index", "—")

                flow.append(Paragraph(
                    f"{sec_num}.4.{e_idx} DiCE Run — {ev_model} (Sample #{ev_sample})",
                    styles["H3"],
                ))

                # Metadata table
                orig_class = (
                    result_obj.get("original_class_name")
                    or result_obj.get("original_prediction")
                    or "—"
                )
                target_class = result_obj.get("target_class") or "—"
                bounds_mode = result_obj.get("bounds_mode") or "—"
                ranking_strategy = result_obj.get("ranking_strategy") or "—"
                ranking_source = result_obj.get("ranking_source") or "—"
                n_cfs = len(result_obj.get("counterfactuals") or [])

                # Pull run timestamp from matching workflow event if available
                run_time = "—"
                for ev in dice_events:
                    ed = ev.get("details") or {}
                    if (ed.get("model_name") == ev_model
                            and str(ed.get("sample_index", "")) == str(ev_sample)):
                        run_time = _ts_to_human(ev.get("timestamp"))
                        break

                meta_pairs = [
                    ("Model", ev_model),
                    ("Sample Index", f"#{ev_sample}"),
                    ("Original Prediction", orig_class),
                    ("Target Class", target_class),
                    ("Bounds Mode", bounds_mode.capitalize()),
                    ("Ranking Strategy", ranking_strategy.replace("_", " ").title()),
                    ("Feature Ranking Source", str(ranking_source)),
                    ("Counterfactuals Found", str(n_cfs)),
                    ("Run Time", run_time),
                ]
                flow.append(_build_kv_table(meta_pairs))

                # Class mapping note
                if dice_class_labels:
                    mapping_str = " · ".join(
                        f"{i} = {n}" for i, n in enumerate(dice_class_labels)
                    )
                    flow.append(Spacer(1, 0.08 * cm))
                    flow.append(Paragraph(
                        f"<b>Class mapping:</b> {mapping_str}",
                        styles["Body"],
                    ))

                # Actionable features table
                actionable = result_obj.get("actionable_features_ranked") or []
                search_space = result_obj.get("search_space") or []
                ss_map = {item["feature"]: item for item in search_space}
                if actionable:
                    flow.append(Spacer(1, 0.15 * cm))
                    flow.append(Paragraph("Actionable Features", styles["H3"]))
                    af_rows = []
                    for rank_i, feat in enumerate(actionable, start=1):
                        ss = ss_map.get(feat, {})
                        feat_disp = ss.get("display_name") or feat
                        feat_type = ss.get("type", "—")
                        bounds = ss.get("bounds") or {}
                        lo = bounds.get("active_lo")
                        hi = bounds.get("active_hi")
                        bounds_str = (
                            f"{_fmt_num(lo, 3)} – {_fmt_num(hi, 3)}"
                            if lo is not None and hi is not None else "—"
                        )
                        af_rows.append([str(rank_i), feat_disp, feat_type.capitalize(), bounds_str])
                    flow.append(_build_data_table(
                        ["Rank", "Feature", "Type", "Active Bounds"],
                        af_rows,
                        col_widths=[1.5 * cm, 8 * cm, 3 * cm, 4.5 * cm],
                        body_font_size=8.5,
                    ))

                # Query sample table
                original_values = result_obj.get("original_values") or {}
                if original_values and actionable:
                    flow.append(Spacer(1, 0.15 * cm))
                    flow.append(Paragraph("Query Sample — Actionable Features", styles["H3"]))
                    qs_rows = []
                    for feat in actionable:
                        val = original_values.get(feat)
                        feat_disp = (ss_map.get(feat) or {}).get("display_name") or feat
                        qs_rows.append([feat_disp, str(val) if val is not None else "—"])
                    flow.append(_build_data_table(
                        ["Feature", "Current Value"],
                        qs_rows,
                        col_widths=[9 * cm, 8 * cm],
                        body_font_size=8.5,
                    ))

                # Plots — use abs_plots (filesystem paths resolved by _aggregate_report_context)
                abs_plots = entry.get("abs_plots") or {}
                recipe_img = _report_image(abs_plots.get("recipe"), width=16 * cm)
                if recipe_img:
                    flow.append(Spacer(1, 0.15 * cm))
                    flow.append(Paragraph("Counterfactual Recipe Plot", styles["H3"]))
                    flow.append(recipe_img)

                heatmap_img = _report_image(abs_plots.get("heatmap"), width=16 * cm)
                if heatmap_img:
                    flow.append(Spacer(1, 0.15 * cm))
                    flow.append(Paragraph("Counterfactual Heatmap", styles["H3"]))
                    flow.append(heatmap_img)

                # Counterfactual summary table
                counterfactuals = result_obj.get("counterfactuals") or []
                if counterfactuals:
                    flow.append(Spacer(1, 0.15 * cm))
                    flow.append(Paragraph("Counterfactual Summary", styles["H3"]))
                    cf_sum_rows = []
                    for cf in counterfactuals:
                        cf_sum_rows.append([
                            cf.get("option_id", f"Option {cf.get('rank', '—')}"),
                            str(cf.get("num_changes", "—")),
                            _fmt_pct(cf.get("target_probability")),
                            _fmt_pct(cf.get("probability_gain")),
                            _fmt_num(cf.get("plausibility"), 3),
                        ])
                    flow.append(_build_data_table(
                        ["Option", "# Changes", "Target Prob.", "Prob. Gain", "Plausibility"],
                        cf_sum_rows,
                        col_widths=[3 * cm, 2.5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm],
                        body_font_size=8.5,
                    ))

                    # Per-CF feature-change tables
                    for cf in counterfactuals:
                        changes = cf.get("changes") or []
                        if not changes:
                            continue
                        cf_id = cf.get("option_id", f"Option {cf.get('rank', '—')}")
                        flow.append(Spacer(1, 0.12 * cm))
                        flow.append(Paragraph(f"{cf_id} — Feature Changes", styles["H3"]))
                        change_rows = []
                        for ch in changes:
                            feat_disp = ch.get("display_name") or ch.get("feature") or "—"
                            from_v = ch.get("from_value")
                            to_v = ch.get("to_value")
                            delta = ch.get("delta")
                            direction = (ch.get("direction") or "—").capitalize()
                            change_rows.append([
                                _trunc(str(feat_disp), 30),
                                str(from_v) if from_v is not None else "—",
                                str(to_v) if to_v is not None else "—",
                                _fmt_num(delta, 3) if delta is not None else "—",
                                direction,
                            ])
                        flow.append(_build_data_table(
                            ["Feature", "Original", "New Value", "Δ", "Direction"],
                            change_rows,
                            col_widths=[5 * cm, 3 * cm, 3 * cm, 2.5 * cm, 3.5 * cm],
                            body_font_size=8.5,
                        ))

                # Interpretation paragraph
                flow.append(Spacer(1, 0.12 * cm))
                if counterfactuals:
                    best_cf = counterfactuals[0]
                    n_best = best_cf.get("num_changes", "?")
                    conf_best = best_cf.get("target_probability", 0)
                    flow.append(Paragraph(
                        f"<b>Interpretation:</b> The DiCE analysis identified <b>{n_cfs}</b> "
                        f"counterfactual(s) that could move the prediction for sample "
                        f"<b>#{ev_sample}</b> from <b>{orig_class}</b> to "
                        f"<b>{target_class}</b>. The best option requires changing "
                        f"<b>{n_best}</b> feature(s) and achieves a target-class probability "
                        f"of <b>{_fmt_pct(conf_best)}</b>. Fewer changes with higher "
                        "confidence indicate a more actionable counterfactual. These results "
                        "highlight which features have the most leverage over the model's "
                        "decision boundary.",
                        styles["Body"],
                    ))
                else:
                    flow.append(Paragraph(
                        f"<b>Interpretation:</b> No counterfactuals were found for sample "
                        f"<b>#{ev_sample}</b> targeting class <b>{target_class}</b>. "
                        "This may indicate a strong decision boundary around this sample, "
                        "or that the actionable feature set and bounds were too restrictive. "
                        "Consider expanding the actionable features or widening the bounds.",
                        styles["Body"],
                    ))
                flow.append(Spacer(1, 0.3 * cm))

        else:
            # ── Fallback: no rich data stored; show workflow-event summary ─
            rows = []
            for e in dice_events:
                d = e.get("details") or {}
                rows.append([
                    d.get("model_name", "—"),
                    f"#{d.get('sample_index', '—')}",
                    str(d.get("target_class", "—")),
                    str(d.get("n_counterfactuals", "—")),
                    _ts_to_human(e.get("timestamp")),
                ])
            flow.append(_build_data_table(
                ["Model", "Sample", "Target Class", "# Counterfactuals", "Time"],
                rows,
                col_widths=[4 * cm, 2 * cm, 4 * cm, 3.5 * cm, 3.5 * cm],
                body_font_size=8.5,
            ))
            if dice_class_labels:
                mapping_str = " · ".join(
                    f"{i} = {n}" for i, n in enumerate(dice_class_labels)
                )
                flow.append(Spacer(1, 0.1 * cm))
                flow.append(Paragraph(f"<b>Class mapping:</b> {mapping_str}", styles["Body"]))
            flow.append(Spacer(1, 0.1 * cm))
            flow.append(Paragraph(
                "<b>Interpretation:</b> DiCE counterfactuals show the minimum feature "
                "changes that could move the prediction from the current class to the "
                "desired class. Fewer and smaller changes usually mean a more actionable "
                "counterfactual.",
                styles["Body"],
            ))

    return flow


def _section_predictions(styles, ctx, tmp_dir, sec_num=12):
    """Section — Predictions on New Data (only if used)."""
    flow = []
    history = ctx.get("workflow_history") or []
    pred_events = [e for e in history if e.get("step") == "prediction"]
    prediction_details = ctx.get("prediction_details") or []

    if not prediction_details:
        return flow

    flow.append(Paragraph(f"{sec_num}. Predictions on New Data", styles["H1"]))
    flow.append(Paragraph(
        "After training, the user applied the trained model(s) to make predictions "
        "on new (unseen) data. Each prediction session is summarized below.",
        styles["Body"],
    ))
    flow.append(Spacer(1, 0.2 * cm))

    # ── Sessions summary table ──────────────────────────────────────────
    total_preds = 0
    summary_rows = []
    sessions = prediction_details or []
    for i, sess in enumerate(sessions, start=1):
        n = int(sess.get("n_rows", 0) or 0)
        total_preds += n
        dist = sess.get("prediction_distribution") or []
        classes_str = ", ".join(str(d.get("label", "—")) for d in dist[:4])
        if len(dist) > 4:
            classes_str += ", …"
        summary_rows.append([
            str(i),
            _ts_to_human(sess.get("timestamp")),
            sess.get("model_name", "—"),
            sess.get("input_type", "—"),
            _fmt_int(n),
            _trunc(classes_str, 34) if classes_str else "—",
            f"{len(sess.get('warnings') or [])} warning(s)" if sess.get("warnings") else "—",
        ])

    if not summary_rows:
        for i, e in enumerate(pred_events, start=1):
            d = e.get("details") or {}
            n = int(d.get("n_rows", 0) or 0)
            total_preds += n
            summary_rows.append([
                str(i), _ts_to_human(e.get("timestamp")),
                d.get("model_name", "—"), d.get("input_type", "—"),
                _fmt_int(n), "—", "—",
            ])

    flow.append(_build_data_table(
        ["#", "Timestamp", "Model", "Input Type", "Rows", "Predicted Classes", "Notes"],
        summary_rows,
        col_widths=[0.8 * cm, 3.8 * cm, 3.2 * cm, 2.2 * cm, 1.5 * cm, 4.0 * cm, 2.5 * cm],
        body_font_size=8.5,
    ))
    flow.append(Spacer(1, 0.15 * cm))
    flow.append(_build_callout_box(
        "Summary",
        f"<b>Total prediction sessions:</b> {len(summary_rows)}<br/>"
        f"<b>Total rows predicted:</b> {_fmt_int(total_preds)}",
        color="success",
    ))

    if not sessions:
        return flow

    # ── Per-session detailed subsections ───────────────────────────────
    for i, sess in enumerate(sessions, start=1):
        input_type = sess.get("input_type", "manual")
        model_name = sess.get("model_name", "—")
        n_rows = int(sess.get("n_rows", 0) or 0)
        preds = sess.get("predictions") or []
        input_preview = sess.get("input_preview") or []
        dist_data = sess.get("prediction_distribution") or []
        sess_warnings = sess.get("warnings") or []

        label_suffix = "Manual Input" if input_type == "manual" else "Batch / CSV Input"
        flow.append(Spacer(1, 0.25 * cm))
        flow.append(Paragraph(
            f"{sec_num}.{i} Prediction Session {i} — {label_suffix}",
            styles["H2"],
        ))

        # ── Manual (single row) ────────────────────────────────────────
        if input_type == "manual" and input_preview:
            row_in = input_preview[0]
            pred_row = preds[0] if preds else {}

            flow.append(Paragraph("Input Sample", styles["H3"]))
            flow.append(_build_data_table(
                ["Feature", "Value"],
                [[_feature_label(k, ctx), _trunc(str(v), 60)] for k, v in row_in.items()],
                col_widths=[8 * cm, 9 * cm],
                body_font_size=9,
            ))
            flow.append(Spacer(1, 0.2 * cm))

            pred_label = pred_row.get("predicted_label", "—")
            pred_encoded = pred_row.get("predicted_encoded", "—")
            conf = pred_row.get("confidence")

            flow.append(Paragraph("Prediction Output", styles["H3"]))
            flow.append(_build_data_table(
                ["Field", "Value"],
                [
                    ["Model", model_name],
                    ["Predicted Class", str(pred_label)],
                    ["Class Index", str(pred_encoded)],
                    ["Confidence", _fmt_pct(conf) if conf is not None else "—"],
                ],
                col_widths=[5 * cm, 12 * cm],
                body_font_size=9,
            ))
            flow.append(Spacer(1, 0.2 * cm))

            probs = pred_row.get("probabilities")
            if probs:
                flow.append(Paragraph("Class Probabilities", styles["H3"]))
                flow.append(_build_data_table(
                    ["Class", "Probability"],
                    [[str(lbl), _fmt_pct(p)] for lbl, p in sorted(probs.items(), key=lambda x: -x[1])],
                    col_widths=[10 * cm, 7 * cm],
                    body_font_size=9,
                ))
                flow.append(Spacer(1, 0.15 * cm))

            conf_text = f" with a confidence of <b>{_fmt_pct(conf)}</b>." if conf is not None else "."
            flow.append(Paragraph(
                f"<b>Interpretation:</b> The model predicted class <b>{pred_label}</b>{conf_text} "
                "The confidence score represents the probability assigned to the top class. "
                "Higher confidence suggests the model is more certain about this prediction.",
                styles["Body"],
            ))

        # ── Batch / CSV (multiple rows) ────────────────────────────────
        else:
            most_common = dist_data[0] if dist_data else {}
            unique_classes = len(dist_data)

            flow.append(Paragraph("Batch Prediction Summary", styles["H3"]))
            flow.append(_build_data_table(
                ["Field", "Value"],
                [
                    ["Model", model_name],
                    ["Rows Predicted", _fmt_int(n_rows)],
                    ["Most Common Prediction", str(most_common.get("label", "—"))],
                    ["Unique Predicted Classes", str(unique_classes)],
                ],
                col_widths=[6 * cm, 11 * cm],
                body_font_size=9,
            ))
            flow.append(Spacer(1, 0.2 * cm))

            if dist_data:
                flow.append(Paragraph("Predicted Class Distribution", styles["H3"]))
                flow.append(_build_data_table(
                    ["Predicted Class", "Count", "Percentage"],
                    [
                        [str(d.get("label", "—")), _fmt_int(d.get("count", 0)), _fmt_pct(d.get("pct", 0))]
                        for d in dist_data
                    ],
                    col_widths=[8 * cm, 3 * cm, 6 * cm],
                    body_font_size=9,
                ))
                flow.append(Spacer(1, 0.2 * cm))

                chart_path = _chart_prediction_distribution(
                    dist_data, tmp_dir, chart_name=f"pred_dist_{i}"
                )
                chart_img = _report_image(chart_path, width=14 * cm)
                if chart_img:
                    flow.append(chart_img)
                    flow.append(Spacer(1, 0.2 * cm))

            if preds:
                preview_limit = min(len(preds), 20)
                flow.append(Paragraph(
                    f"Prediction Preview (first {preview_limit} rows)", styles["H3"]
                ))

                first_in = input_preview[0] if input_preview else {}
                all_in_keys = list(first_in.keys())
                input_cols = all_in_keys[:4]
                extra_cols = len(all_in_keys) - len(input_cols)

                header = (
                    ["Row #"]
                    + [_feature_label(c, ctx) for c in input_cols]
                    + ["Predicted Class", "Confidence"]
                )
                preview_rows = []
                for j, pred_row in enumerate(preds[:preview_limit]):
                    row_in = input_preview[j] if j < len(input_preview) else {}
                    in_vals = [_trunc(str(row_in.get(c, "—")), 18) for c in input_cols]
                    lbl = pred_row.get("predicted_label", "—")
                    conf = pred_row.get("confidence")
                    preview_rows.append(
                        [str(pred_row.get("row_index", j))]
                        + in_vals
                        + [str(lbl), _fmt_pct(conf) if conf is not None else "—"]
                    )

                n_in = len(input_cols)
                base_w = [1.2 * cm] + [max(2.5 * cm, (12.0 / max(n_in, 1)) * cm)] * n_in + [3.5 * cm, 2.5 * cm]
                total_w = sum(base_w)
                if total_w > 17 * cm:
                    scale = 17 * cm / total_w
                    base_w = [w * scale for w in base_w]

                flow.append(_build_data_table(
                    header, preview_rows,
                    col_widths=base_w,
                    body_font_size=8.5,
                ))
                if n_rows > preview_limit:
                    flow.append(Paragraph(
                        f"<i>Only the first {preview_limit} prediction rows are shown. "
                        f"The model processed {_fmt_int(n_rows)} rows in total.</i>",
                        styles["Body"],
                    ))
                if extra_cols > 0:
                    flow.append(Paragraph(
                        f"<i>Input columns abbreviated ({n_in} of {n_in + extra_cols} shown).</i>",
                        styles["Body"],
                    ))
                flow.append(Spacer(1, 0.15 * cm))

            top_pct = _fmt_pct(most_common.get("pct", 0))
            flow.append(Paragraph(
                f"<b>Interpretation:</b> The model processed <b>{_fmt_int(n_rows)} rows</b> "
                f"and predicted <b>{unique_classes} distinct class(es)</b>. "
                f"The most frequent prediction was <b>{most_common.get('label', 'N/A')}</b> "
                f"({top_pct} of all rows). Review the distribution chart to assess whether "
                "the prediction balance is expected.",
                styles["Body"],
            ))

        if sess_warnings:
            flow.append(Spacer(1, 0.1 * cm))
            flow.append(_build_callout_box(
                "Warnings",
                "<br/>".join([_trunc(str(w), 120) for w in sess_warnings]),
                color="warning",
            ))

        flow.append(Spacer(1, 0.3 * cm))

    return flow


def _section_conclusion(styles, ctx, sec_num=13):
    """Section — Conclusion & Recommendations."""
    flow = []
    flow.append(Paragraph(f"{sec_num}. Conclusion", styles["H1"]))

    model_results = ctx.get("model_results") or []
    if model_results:
        sort_metric = ctx.get("sort_metric") or "f1"
        best = max(
            model_results,
            key=lambda x: (x.get(sort_metric) if x.get(sort_metric) is not None else -1),
        )
        sort_label = sort_metric.upper()
        text = (
            f"This report documents an end-to-end machine learning workflow "
            f"executed in ApherAI. A total of <b>{len(model_results)}</b> model(s) "
            f"were trained and compared, with <b>{best.get('model_name')}</b> "
            f"achieving the best {sort_label} score "
            f"(<b>{_fmt_num(best.get(sort_metric), 4)}</b>) "
            f"and an Accuracy of <b>{_fmt_pct(best.get('accuracy'))}</b>."
        )
    else:
        text = (
            "This report documents the workflow performed in ApherAI. All "
            "preprocessing and configuration steps were tracked."
        )

    flow.append(Paragraph(text, styles["Body"]))

    # Recommendations
    flow.append(Paragraph("Recommendations & Next Steps", styles["H3"]))
    recs = []

    if model_results:
        sort_metric = ctx.get("sort_metric") or "f1"
        best = max(
            model_results,
            key=lambda x: (x.get(sort_metric) if x.get(sort_metric) is not None else -1),
        )
        diag = best.get("diagnostics") or {}
        over = diag.get("overfitting") or {}

        if over.get("status") == "attention" or over.get("status") == "bad":
            recs.append(
                "The best model shows signs of overfitting; consider tightening "
                "regularization, reducing model complexity, or collecting more data."
            )
        else:
            recs.append(
                "The best model demonstrates healthy generalization. It can be "
                "moved to production after further validation on real-world data."
            )

    if not ctx.get("use_optimization"):
        recs.append(
            "Hyperparameter optimization was not applied. Running optimization "
            "on top models could yield further performance improvements."
        )

    if not ctx.get("workflow_history") or \
       not any(e.get("step") == "xai" for e in (ctx.get("workflow_history") or [])):
        recs.append(
            "No XAI methods were applied. Running SHAP or PIA on the best model "
            "would help interpret its decisions and validate feature importance."
        )

    if not recs:
        recs.append("The workflow is comprehensive; no immediate gaps identified.")

    rec_html = "".join([f"• {r}<br/>" for r in recs])
    flow.append(_build_callout_box(None, rec_html, color="info"))

    # Closing line
    flow.append(Spacer(1, 0.4 * cm))
    flow.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_COLOR))
    flow.append(Spacer(1, 0.2 * cm))
    timestamp = datetime.datetime.now().strftime("%B %d, %Y at %H:%M")
    flow.append(Paragraph(
        f"<i>Generated by ApherAI on {timestamp}. "
        "This report is a complete audit log of the user's workflow.</i>",
        styles["Note"],
    ))

    return flow


def _section_workflow_timeline(styles, ctx):
    """Appendix — Complete chronological audit log."""
    flow = []
    history = ctx.get("workflow_history") or []
    if not history:
        return flow

    flow.append(PageBreak())
    flow.append(Paragraph("Appendix A — Complete Workflow Timeline", styles["H1"]))
    flow.append(Paragraph(
        "Below is the complete chronological audit log of every action "
        "performed in the workflow. This serves as a complete record for "
        "reproducibility and auditing purposes.",
        styles["Body"],
    ))

    rows = []
    for i, e in enumerate(history, start=1):
        rows.append([
            str(i),
            _ts_to_human(e.get("timestamp")),
            (e.get("step") or "—").replace("_", " ").title(),
            (e.get("action") or "—").replace("_", " ").title(),
            _trunc(e.get("summary", "—"), 70),
        ])
    flow.append(_build_data_table(
        ["#", "Timestamp", "Stage", "Action", "Summary"],
        rows,
        col_widths=[1 * cm, 3.2 * cm, 2.8 * cm, 3.5 * cm, 6.5 * cm],
        body_font_size=7.5,
    ))

    return flow


# ======================================================================
# MAIN BUILDER
# ======================================================================
def build_workflow_report(output_path, context, tmp_dir=None):
    """
    Build the complete Cleveland-style PDF workflow report.

    Args:
        output_path (str): full filesystem path for the output PDF.
        context (dict): aggregated workflow data (see context schema below).
        tmp_dir (str): optional dir for intermediate chart images.

    Context schema (all keys optional unless used):
        # Dataset
        dataset_filename, initial_rows, initial_columns, final_rows,
        dataset_preview (list of dicts; first 10 rows),
        variable_descriptions (list of {name, type, n_unique, missing, examples}),

        # Target
        target, n_classes, class_labels (list of human-readable class names),
        target_distribution (list of {label, count, ratio}),

        # Cleaning / imputation
        imputation_summary ({strategy, columns: [{name, missing_count, method, final_type}]}),
        imputation_type_changes (list of {column, from, to}),

        # Training config
        evaluation_mode, test_size, k_folds, random_state,
        selected_models (list of model names),

        # Feature selection
        use_feature_selection, feature_selection_mode ("global"|"per_model"),
        feature_selection_origin ("auto"|"manual"),
        selected_features (list),
        per_model_features (dict: model_name -> list of features),
        feature_ranking ({method, scoring, scores: {feat: score}}),

        # Balancing
        used_balanced_data, balancing_method,

        # Optimization
        use_optimization, use_optimized_params,
        optimization_results (list),

        # Training
        sort_metric ("f1"|"accuracy"|...),
        model_results (list),

        # XAI
        xai_results ({pia: [...], shap: [...], lime_global: [...],
                      lime_local: [...], dice: [...]}),

        # Predictions
        prediction_details (list of {timestamp, model, results: [...]}),

        # Workflow log
        workflow_history (list of events).
    """
    print("### build_workflow_report CALLED")
    print("### output_path:", output_path)
    print("### tmp_dir:", tmp_dir)
    if tmp_dir is None:
        tmp_dir = os.path.join(os.path.dirname(output_path) or ".",
                               "_apherai_report_tmp")

    styles = _build_styles()

    doc = SimpleDocTemplate(
        output_path, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title="ApherAI Workflow Report", author="ApherAI",
    )

    story = []

    # Cover page
    story.extend(_section_cover(styles, context))

    # Build sections in order with sequential numbering.
    # Each entry: (display_name, builder_fn, numbered)
    # numbered=True  → section gets the next sequential number when it has content
    # numbered=False → section is an appendix, no sequential number
    section_builders = [
        ("Executive Summary",    lambda n: _section_executive_summary(styles, context, n),    True),
        ("Dataset Intro",        lambda n: _section_dataset_intro(styles, context, n),        True),
        ("Variable Descriptions",lambda n: _section_variable_descriptions(styles, context, n),True),
        ("Data Cleaning",        lambda n: _section_data_cleaning(styles, context, n),        True),
        ("Imputation",           lambda n: _section_imputation(styles, context, n),           True),
        ("Target & Balancing",   lambda n: _section_target_and_balancing(styles, context, tmp_dir, n), True),
        ("Training Config",      lambda n: _section_training_config(styles, context, n),      True),
        ("Feature Selection",    lambda n: _section_feature_selection(styles, context, tmp_dir, n), True),
        ("Optimization",         lambda n: _section_optimization(styles, context, n),         True),
        ("Training Results",     lambda n: _section_training_results(styles, context, tmp_dir, n), True),
        ("XAI",                  lambda n: _section_xai(styles, context, n),                  True),
        ("Predictions",          lambda n: _section_predictions(styles, context, tmp_dir, n), True),
        ("Conclusion",           lambda n: _section_conclusion(styles, context, n),           True),
        ("Timeline",             lambda _: _section_workflow_timeline(styles, context),        False),
    ]

    sec_counter = 0
    for name, builder, numbered in section_builders:
        try:
            tentative_num = sec_counter + 1 if numbered else 0
            new_flowables = builder(tentative_num)
            if new_flowables:
                if numbered:
                    sec_counter += 1
                story.extend(new_flowables)
                story.append(Spacer(1, 0.4 * cm))
        except Exception as exc:
            err = (
                f"<i>Section '{name}' could not be rendered: "
                f"{type(exc).__name__}: {exc}</i>"
            )
            story.append(Paragraph(err, styles["Note"]))
            continue

    doc.build(
        story,
        onFirstPage=_header_footer,
        onLaterPages=_header_footer,
    )

    return output_path
