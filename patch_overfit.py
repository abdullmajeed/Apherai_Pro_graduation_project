import sys

path = (
    r"c:\Users\user\OneDrive\Documents\My university's study"
    r"\SENG4_SEM_8\SENG402 - GRADUATION PROJECT 2"
    r"\ApherAI\Desktop Application\ApherAI-Frontend\src\App.jsx"
)

with open(path, "rb") as f:
    raw = f.read()

content = raw.decode("utf-8")
content = content.replace("\r\n", "\n")


def find_line_indent(text, search_str):
    idx = text.index(search_str)
    line_start = text.rfind("\n", 0, idx) + 1
    return text[line_start:idx]


# ── Extract base indent unit I(1) from the overfittingGapMetric state line ──
i1 = find_line_indent(
    content,
    'const [overfittingGapMetric, setOverfittingGapMetric] = useState("f1");',
)
print(f"i1 repr: {repr(i1)}")

# ════════════════════════════════════════════════════════════
# CHANGE 1 — add isDownloadingOverfitting state
# ════════════════════════════════════════════════════════════
marker1 = 'const [overfittingGapMetric, setOverfittingGapMetric] = useState("f1");'
count1 = content.count(marker1)
assert count1 == 1, f"C1: expected 1 occurrence, found {count1}"

content = content.replace(
    marker1,
    marker1
    + f"\n{i1}const [isDownloadingOverfitting, setIsDownloadingOverfitting] = useState(false);",
    1,
)
assert "isDownloadingOverfitting" in content, "C1: replacement failed"
print("C1 done")

# ════════════════════════════════════════════════════════════
# CHANGE 2 — add handleDownloadOverfittingResults handler
# ════════════════════════════════════════════════════════════
anchor2 = 'alert("Failed to download confusion matrices image.");'
count2 = content.count(anchor2)
assert count2 == 1, f"C2: expected 1, found {count2}"

idx2 = content.index(anchor2)
line_start2 = content.rfind("\n", 0, idx2) + 1
i3h = content[line_start2:idx2]          # indent of the alert line  = I(3)
i2h = i3h[: -len(i1)]                   # I(2)
i1h = i2h[: -len(i1)]                   # I(1)
print(f"i3h={repr(i3h)}  i2h={repr(i2h)}  i1h={repr(i1h)}")

old2 = anchor2 + "\n" + i2h + "}\n" + i1h + "};"
assert old2 in content, "C2: old2 anchor not found in content"

handler = (
    "\n\n"
    + i1h + "const handleDownloadOverfittingResults = async () => {\n"
    + i2h + "setIsDownloadingOverfitting(true);\n"
    + i2h + "try {\n"
    + i3h + "const res = await axios.post(`${API}/export-overfitting-results/`, {\n"
    + i3h + i1 + "selected_metric: overfittingGapMetric,\n"
    + i3h + "});\n"
    + i3h + "if (res.data?.download_url) {\n"
    + i3h + i1 + "triggerFileDownload(\n"
    + i3h + i1 + i1 + "res.data.download_url,\n"
    + i3h + i1 + i1 + 'res.data.filename || "apherai_overfitting_results.xlsx"\n'
    + i3h + i1 + ");\n"
    + i3h + "}\n"
    + i2h + "} catch (err) {\n"
    + i3h + 'alert("Export failed: " + (err.response?.data?.error || err.message));\n'
    + i2h + "} finally {\n"
    + i3h + "setIsDownloadingOverfitting(false);\n"
    + i2h + "}\n"
    + i1h + "};"
)
content = content.replace(old2, old2 + handler, 1)
assert "handleDownloadOverfittingResults" in content, "C2: handler not inserted"
print("C2 done")

# ════════════════════════════════════════════════════════════
# CHANGE 3a — reorder vars + add localStatus IIFE
# ════════════════════════════════════════════════════════════
theme_marker = "const theme = getDiagnosticTheme(item.status);"
count3a = content.count(theme_marker)
assert count3a == 1, f"C3a: expected 1, found {count3a}"

i6 = find_line_indent(content, theme_marker)
i7 = i6 + i1
print(f"i6 repr: {repr(i6)}")

old3 = (
    i6 + 'const theme = getDiagnosticTheme(item.status);\n'
    + i6 + 'const trainValue = getMetricValue(item, "train");\n'
    + i6 + 'const evalValue = getMetricValue(item, "eval");\n'
    + i6 + 'const gapValue = getMetricValue(item, "gap");'
)
assert old3 in content, "C3a: old3 block not found in content"

new3 = (
    i6 + 'const trainValue = getMetricValue(item, "train");\n'
    + i6 + 'const evalValue = getMetricValue(item, "eval");\n'
    + i6 + 'const gapValue = getMetricValue(item, "gap");\n'
    + i6 + "const localStatus = (() => {\n"
    + i7 + "const tv = trainValue != null ? Number(trainValue) : null;\n"
    + i7 + "const ev = evalValue != null ? Number(evalValue) : null;\n"
    + i7 + "const gv = gapValue != null ? Math.abs(Number(gapValue)) : (tv != null && ev != null ? Math.abs(tv - ev) : null);\n"
    + i7 + 'if (tv === null || ev === null) return { status: "good", title: "No Data", message: "Metric not available for this model." };\n'
    + i7 + 'if (tv < 0.65 && ev < 0.65) return { status: "attention", title: "Weak Model / Possible Underfitting", message: "Both training and evaluation scores are low for the selected metric." };\n'
    + i7 + 'if (gv !== null && gv >= 0.12 && tv > ev) return { status: "warning", title: "Possible Overfitting", message: "The selected metric is noticeably higher on training data than evaluation data." };\n'
    + i7 + 'if (gv !== null && gv >= 0.07 && tv > ev) return { status: "attention", title: "Slight Training Gap", message: "There is a mild gap between training and evaluation performance for the selected metric." };\n'
    + i7 + 'return { status: "good", title: "Healthy Generalization", message: "Training and evaluation performance are reasonably close for the selected metric." };\n'
    + i6 + "})();\n"
    + i6 + "const theme = getDiagnosticTheme(localStatus.status);"
)
content = content.replace(old3, new3, 1)
assert "localStatus" in content, "C3a: localStatus not inserted"
print("C3a done")

# ════════════════════════════════════════════════════════════
# CHANGE 3b — replace {item.title || "Status available"}
# ════════════════════════════════════════════════════════════
title_marker = '{item.title || "Status available"}'
count3b = content.count(title_marker)
assert count3b == 1, f"C3b: expected 1, found {count3b}"
content = content.replace(title_marker, "{localStatus.title}", 1)
print("C3b done")

# ════════════════════════════════════════════════════════════
# CHANGE 3c — replace {item.message && (...)}
# ════════════════════════════════════════════════════════════
msg_open = "{item.message && ("
count3c = content.count(msg_open)
assert count3c == 1, f"C3c: expected 1 occurrence of msg_open, found {count3c}"

i_msg = find_line_indent(content, msg_open)
i_msg_in = i_msg + i1        # I(9) for <p> / </p>
i_msg_txt = i_msg_in + i1    # I(10) for {item.message}
print(f"i_msg={repr(i_msg)}")

old3c = (
    i_msg + "{item.message && (\n"
    + i_msg_in + '<p className="text-xs font-bold text-slate-600 leading-relaxed mb-3">\n'
    + i_msg_txt + "{item.message}\n"
    + i_msg_in + "</p>\n"
    + i_msg + ")}"
)
assert old3c in content, f"C3c: old3c block not found. i_msg={repr(i_msg)}"

new3c = (
    i_msg + "{localStatus.message && (\n"
    + i_msg_in + '<p className="text-xs font-bold text-slate-600 leading-relaxed mb-3">\n'
    + i_msg_txt + "{localStatus.message}\n"
    + i_msg_in + "</p>\n"
    + i_msg + ")}"
)
content = content.replace(old3c, new3c, 1)
print("C3c done")

# ════════════════════════════════════════════════════════════
# CHANGE 4 — add Download button in overfitting section header
# ════════════════════════════════════════════════════════════
# Use a unique anchor: the accuracy+auc option sequence, only in the overfitting select
# (the feature-selection select has recall+auc, a different order)
acc_auc_anchor = (
    '<option value="accuracy">Accuracy</option>\n'
)
assert acc_auc_anchor.strip() in content, "C4: accuracy option not found"

# Find setOverfittingGapMetric to locate the exact select element
overfit_select_marker = "setOverfittingGapMetric(e.target.value)"
assert overfit_select_marker in content, "C4: overfitting select marker not found"
idx_sel_marker = content.index(overfit_select_marker)

# Find the AUC option after the overfitting select marker
auc_opt = '<option value="auc">AUC</option>'
idx_auc = content.index(auc_opt, idx_sel_marker)

# Extract the indent of this specific auc option line
auc_line_start = content.rfind("\n", 0, idx_auc) + 1
i_opt = content[auc_line_start:idx_auc]            # I(14) for this option

i_sel = i_opt[: -len(i1)]                           # I(13) for </select>
i_minw = i_sel[: -len(i1)]                          # I(12) for </div> min-w
i_flex = i_minw[: -len(i1)]                         # I(11) for </div> flex
i_btn = i_minw                                       # I(12) button is sibling of min-w div
i_btn_attr = i_btn + i1                              # I(13) button attributes
print(f"i_opt={repr(i_opt)} i_sel={repr(i_sel)} i_minw={repr(i_minw)} i_flex={repr(i_flex)}")

# Build old4 with the unique accuracy+auc option context
old4 = (
    '<option value="accuracy">Accuracy</option>\n'
    + i_opt + auc_opt + "\n"
    + i_sel + "</select>\n"
    + i_minw + "</div>\n"
    + i_flex + "</div>"
)
assert old4 in content, f"C4: old4 block not found"

download_btn = (
    i_btn + "<button\n"
    + i_btn_attr + 'type="button"\n'
    + i_btn_attr + "onClick={handleDownloadOverfittingResults}\n"
    + i_btn_attr + "disabled={isDownloadingOverfitting || !trainingResults?.length}\n"
    + i_btn_attr + 'className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-slate-900 text-white font-black hover:bg-slate-800 shadow-lg transition-all disabled:opacity-50 disabled:cursor-not-allowed"\n'
    + i_btn + ">\n"
    + i_btn_attr + '<Download className="w-4 h-4" />\n'
    + i_btn_attr + '{isDownloadingOverfitting ? "Preparing..." : "Download Overfitting Results"}\n'
    + i_btn + "</button>\n"
)
new4 = (
    '<option value="accuracy">Accuracy</option>\n'
    + i_opt + auc_opt + "\n"
    + i_sel + "</select>\n"
    + i_minw + "</div>\n"
    + download_btn
    + i_flex + "</div>"
)
content = content.replace(old4, new4, 1)
assert "Download Overfitting Results" in content, "C4: button not inserted"
print("C4 done")

# ════════════════════════════════════════════════════════════
# Write back with CRLF
# ════════════════════════════════════════════════════════════
content = content.replace("\n", "\r\n")
with open(path, "wb") as f:
    f.write(content.encode("utf-8"))
print("\nAll changes applied. File written successfully!")
