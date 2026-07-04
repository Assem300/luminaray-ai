"""
LuminaRay AI — Exploratory Data Analysis
Indiana University Chest X-Ray Dataset
Run: python analysis/eda_indiana.py  (from LuminaRay AI/ folder)
Outputs: analysis/plots/*.png
"""

import os, sys, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from collections import Counter

warnings.filterwarnings("ignore")
os.makedirs("analysis/plots", exist_ok=True)

# ── Palette ──────────────────────────────────────────────────────────────────
BG      = "#020817"
CARD    = "#0a1628"
ACCENT  = "#38bdf8"
RED     = "#ef4444"
AMBER   = "#f59e0b"
GREEN   = "#10b981"
VIOLET  = "#8b5cf6"
GRAY    = "#374151"
TEXT    = "#e2e8f0"
SUBTEXT = "#64748b"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    CARD,
    "axes.edgecolor":    GRAY,
    "axes.labelcolor":   TEXT,
    "xtick.color":       SUBTEXT,
    "ytick.color":       SUBTEXT,
    "text.color":        TEXT,
    "grid.color":        GRAY,
    "grid.alpha":        0.3,
    "font.family":       "DejaVu Sans",
    "font.size":         10,
})

# ── Load ─────────────────────────────────────────────────────────────────────
proj = pd.read_csv("../data/indiana_projections.csv")
rep  = pd.read_csv("../data/indiana_reports.csv")

mesh_text = rep["MeSH"].fillna("") + " " + rep["Problems"].fillna("")

DISEASE_MAP = {
    "Atelectasis":        ["Pulmonary Atelectasis", "Atelectasis"],
    "Cardiomegaly":       ["Cardiomegaly"],
    "Effusion":           ["Pleural Effusion", "Effusion"],
    "Infiltration":       ["Infiltration", "Airspace Disease"],
    "Mass":               ["Mass", "Neoplasm"],
    "Nodule":             ["Nodule", "Calcified Granuloma", "Granuloma"],
    "Pneumonia":          ["Pneumonia", "Infection"],
    "Pneumothorax":       ["Pneumothorax"],
    "Consolidation":      ["Consolidation", "Opacity"],
    "Edema":              ["Pulmonary Edema", "Edema", "Congestion"],
    "Emphysema":          ["Emphysema", "Pulmonary Disease, Chronic Obstructive"],
    "Fibrosis":           ["Fibrosis", "Cicatrix"],
    "Pleural Thickening": ["Pleural Thickening", "Pleural"],
    "Hernia":             ["Hernia", "Diaphragm"],
}

TOTAL = len(rep)
disease_counts = {}
for disease, kws in DISEASE_MAP.items():
    pattern = "|".join(kws)
    disease_counts[disease] = mesh_text.str.contains(pattern, case=False, na=False).sum()

disease_s = pd.Series(disease_counts).sort_values(ascending=False)
normal_n  = (rep["Problems"].str.strip() == "normal").sum()


def save(name):
    path = f"analysis/plots/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Dataset Overview  (2×2 dashboard)
# ════════════════════════════════════════════════════════════════════════════
print("Generating Fig 1: Dataset Overview…")
fig = plt.figure(figsize=(16, 10), facecolor=BG)
fig.suptitle("LuminaRay AI — Indiana Chest X-Ray Dataset Overview",
             fontsize=16, fontweight="bold", color=TEXT, y=0.98)
gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

# ── 1A: Dataset size cards (text-only) ──────────────────────────────────────
ax0 = fig.add_subplot(gs[0, 0])
ax0.set_facecolor(BG)
ax0.axis("off")
cards = [
    ("3,851", "Unique Patients",    ACCENT),
    ("7,466", "Total X-Ray Images", VIOLET),
    ("3,388", "Paired Views",       GREEN),
    ("1,681", "Unique MeSH Terms",  AMBER),
]
for i, (val, label, color) in enumerate(cards):
    y = 0.82 - i * 0.22
    ax0.add_patch(mpatches.FancyBboxPatch((0.02, y - 0.07), 0.96, 0.18,
        boxstyle="round,pad=0.02", facecolor=color + "18",
        edgecolor=color + "55", transform=ax0.transAxes))
    ax0.text(0.5, y + 0.04, val,  transform=ax0.transAxes,
             ha="center", fontsize=18, fontweight="bold", color=color)
    ax0.text(0.5, y - 0.04, label, transform=ax0.transAxes,
             ha="center", fontsize=8,  color=SUBTEXT)
ax0.set_title("Dataset Summary", color=TEXT, fontsize=11, pad=8)

# ── 1B: Normal vs Abnormal donut ────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 1])
abnormal_n = TOTAL - normal_n
sizes  = [normal_n, abnormal_n]
colors = [GREEN, RED]
wedges, _ = ax1.pie(sizes, colors=colors, startangle=90,
                    wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2))
ax1.text(0, 0.08,  f"{normal_n:,}",   ha="center", fontsize=14,
         fontweight="bold", color=GREEN)
ax1.text(0, -0.08, "Normal",          ha="center", fontsize=8, color=SUBTEXT)
ax1.legend(
    [f"Normal {normal_n/TOTAL*100:.1f}%", f"Abnormal {abnormal_n/TOTAL*100:.1f}%"],
    loc="lower center", fontsize=8, frameon=False,
    labelcolor=TEXT, bbox_to_anchor=(0.5, -0.12)
)
ax1.set_title("Normal vs Abnormal", color=TEXT, fontsize=11, pad=8)

# ── 1C: Projection view distribution ────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
view_counts = proj["projection"].value_counts()
bars = ax2.bar(view_counts.index, view_counts.values,
               color=[ACCENT, VIOLET], edgecolor=BG, linewidth=1.5,
               width=0.5)
for bar, val in zip(bars, view_counts.values):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
             f"{val:,}", ha="center", fontsize=10,
             fontweight="bold", color=TEXT)
ax2.set_title("X-Ray View Type Distribution", color=TEXT, fontsize=11, pad=8)
ax2.set_ylabel("Count", color=SUBTEXT, fontsize=9)
ax2.yaxis.grid(True, alpha=0.2)
ax2.set_axisbelow(True)

# ── 1D: Labels per patient histogram ────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
label_counts = rep["MeSH"].str.split(";").apply(len)
bins = range(1, label_counts.max() + 2)
n, _, patches = ax3.hist(label_counts, bins=bins, color=ACCENT,
                         edgecolor=BG, linewidth=1, align="left")
ax3.set_title("Labels per Patient", color=TEXT, fontsize=11, pad=8)
ax3.set_xlabel("Number of MeSH Labels", color=SUBTEXT, fontsize=9)
ax3.set_ylabel("Patients", color=SUBTEXT, fontsize=9)
ax3.yaxis.grid(True, alpha=0.2)
ax3.set_axisbelow(True)
ax3.text(0.68, 0.82, f"Mean: {label_counts.mean():.1f}\nMedian: {int(label_counts.median())}",
         transform=ax3.transAxes, fontsize=8, color=SUBTEXT,
         bbox=dict(facecolor=CARD, edgecolor=GRAY, boxstyle="round,pad=0.3"))

# ── 1E: Missing data heatmap ─────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
miss = rep.isnull().sum()
miss = miss[miss > 0].sort_values(ascending=True)
colors_miss = [RED if v > 500 else AMBER if v > 50 else GREEN for v in miss.values]
hbars = ax4.barh(miss.index, miss.values, color=colors_miss,
                 edgecolor=BG, linewidth=1)
for bar, val in zip(hbars, miss.values):
    ax4.text(val + 10, bar.get_y() + bar.get_height() / 2,
             str(val), va="center", fontsize=9,
             fontweight="bold", color=TEXT)
ax4.set_title("Missing Values per Column", color=TEXT, fontsize=11, pad=8)
ax4.set_xlabel("Missing Count", color=SUBTEXT, fontsize=9)
ax4.xaxis.grid(True, alpha=0.2)
ax4.set_axisbelow(True)

# ── 1F: View coverage per patient ───────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
both_views = proj.groupby("uid")["projection"].apply(set)
coverage = {
    "Both Views": both_views.apply(lambda x: {"Frontal","Lateral"}.issubset(x)).sum(),
    "Frontal Only": both_views.apply(lambda x: x == {"Frontal"}).sum(),
    "Lateral Only": both_views.apply(lambda x: x == {"Lateral"}).sum(),
}
cvg_s = pd.Series(coverage)
bars5 = ax5.bar(cvg_s.index, cvg_s.values,
                color=[GREEN, AMBER, RED],
                edgecolor=BG, linewidth=1.5, width=0.5)
for bar, val in zip(bars5, cvg_s.values):
    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
             f"{val:,}", ha="center", fontsize=9,
             fontweight="bold", color=TEXT)
ax5.set_title("X-Ray View Coverage per Patient", color=TEXT, fontsize=11, pad=8)
ax5.set_ylabel("Patients", color=SUBTEXT, fontsize=9)
ax5.yaxis.grid(True, alpha=0.2)
ax5.set_axisbelow(True)

save("01_dataset_overview")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — 14-Disease Distribution (horizontal bar)
# ════════════════════════════════════════════════════════════════════════════
print("Generating Fig 2: Disease Distribution…")
fig, ax = plt.subplots(figsize=(13, 7), facecolor=BG)
ax.set_facecolor(CARD)
fig.suptitle("CheXNet 14-Disease Prevalence in Indiana Dataset",
             fontsize=14, fontweight="bold", color=TEXT, y=1.01)

diseases_sorted = disease_s.sort_values()
pcts = (diseases_sorted / TOTAL * 100).round(1)
bar_colors = [RED if p >= 8 else AMBER if p >= 4 else ACCENT for p in pcts.values]

hbars = ax.barh(diseases_sorted.index, diseases_sorted.values,
                color=bar_colors, edgecolor=BG, linewidth=1, height=0.65)

for bar, val, pct in zip(hbars, diseases_sorted.values, pcts.values):
    ax.text(val + 4, bar.get_y() + bar.get_height() / 2,
            f"{val:,}  ({pct}%)", va="center", fontsize=9.5,
            fontweight="bold", color=TEXT)

# Normal reference line
ax.axvline(normal_n, color=GREEN, linestyle="--", linewidth=1.2, alpha=0.7)
ax.text(normal_n + 8, 0.3, f"Normal baseline\n({normal_n:,} cases)",
        color=GREEN, fontsize=8, va="bottom")

ax.set_xlabel("Number of Cases", color=SUBTEXT, fontsize=10)
ax.xaxis.grid(True, alpha=0.2)
ax.set_axisbelow(True)

legend_patches = [
    mpatches.Patch(color=RED,   label="High prevalence (≥8%)"),
    mpatches.Patch(color=AMBER, label="Medium prevalence (4–8%)"),
    mpatches.Patch(color=ACCENT,label="Low prevalence (<4%)"),
]
ax.legend(handles=legend_patches, loc="lower right", frameon=True,
          facecolor=CARD, edgecolor=GRAY, labelcolor=TEXT, fontsize=8)
plt.tight_layout()
save("02_disease_distribution")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Report Text Analysis
# ════════════════════════════════════════════════════════════════════════════
print("Generating Fig 3: Report Text Analysis…")
rep["findings_words"]   = rep["findings"].fillna("").apply(lambda x: len(x.split()))
rep["impression_words"] = rep["impression"].fillna("").apply(lambda x: len(x.split()))
rep["indication_words"] = rep["indication"].fillna("").apply(lambda x: len(x.split()))

fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=BG)
fig.suptitle("Radiology Report — Text Length Distribution",
             fontsize=14, fontweight="bold", color=TEXT, y=1.02)

cfg = [
    ("findings_words",   "Findings Section",   ACCENT),
    ("impression_words", "Impression Section",  VIOLET),
    ("indication_words", "Indication Section",  AMBER),
]

for ax, (col, title, color) in zip(axes, cfg):
    ax.set_facecolor(CARD)
    data = rep[col][rep[col] > 0]
    ax.hist(data, bins=40, color=color, edgecolor=BG, linewidth=0.5, alpha=0.85)
    ax.axvline(data.mean(),   color="white", linestyle="--", linewidth=1.2,
               label=f"Mean {data.mean():.0f}w")
    ax.axvline(data.median(), color=GREEN,   linestyle=":",  linewidth=1.2,
               label=f"Median {data.median():.0f}w")
    ax.set_title(title, color=TEXT, fontsize=11, pad=8)
    ax.set_xlabel("Word Count", color=SUBTEXT, fontsize=9)
    ax.set_ylabel("Reports", color=SUBTEXT, fontsize=9)
    ax.legend(fontsize=8, frameon=False, labelcolor=TEXT)
    ax.yaxis.grid(True, alpha=0.2)
    ax.set_axisbelow(True)

    stats = f"Max: {data.max()}\nEmpty: {(rep[col]==0).sum()}"
    ax.text(0.97, 0.95, stats, transform=ax.transAxes,
            fontsize=7.5, color=SUBTEXT, ha="right", va="top",
            bbox=dict(facecolor=BG, edgecolor=GRAY, boxstyle="round,pad=0.3"))

plt.tight_layout()
save("03_text_length_distribution")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Clinical Indication Keywords
# ════════════════════════════════════════════════════════════════════════════
print("Generating Fig 4: Indication Keywords…")
indication_kws = {
    "Pain":         "pain",
    "Dyspnea":      "dyspnea|shortness of breath",
    "Pre-op":       "preop|pre-op|pre op",
    "Cancer/Follow":"cancer|follow.up|follow up",
    "Pneumonia":    "pneumonia",
    "TB screen":    r"\btb\b|tuberculosis",
    "Cough":        "cough",
    "Fever":        "fever",
    "Trauma":       "trauma|injury|fall",
    "Routine":      "routine|screen|annual",
}

ind_text = rep["indication"].fillna("").str.lower()
kw_counts = {k: ind_text.str.contains(v, na=False).sum()
             for k, v in indication_kws.items()}
kw_s = pd.Series(kw_counts).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG)
ax.set_facecolor(CARD)
fig.suptitle("Clinical Indication Keywords in Referral Text",
             fontsize=14, fontweight="bold", color=TEXT, y=1.01)

kw_colors = [ACCENT if v > 200 else VIOLET if v > 50 else SUBTEXT
             for v in kw_s.values]
hb = ax.barh(kw_s.index, kw_s.values, color=kw_colors,
             edgecolor=BG, linewidth=1, height=0.6)
for bar, val in zip(hb, kw_s.values):
    ax.text(val + 5, bar.get_y() + bar.get_height() / 2,
            str(val), va="center", fontsize=10,
            fontweight="bold", color=TEXT)
ax.set_xlabel("Occurrence Count", color=SUBTEXT, fontsize=10)
ax.xaxis.grid(True, alpha=0.2)
ax.set_axisbelow(True)
plt.tight_layout()
save("04_indication_keywords")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Co-occurrence heatmap of top diseases
# ════════════════════════════════════════════════════════════════════════════
print("Generating Fig 5: Disease Co-occurrence…")
top_diseases = disease_s.head(8).index.tolist()
binary = pd.DataFrame(index=rep.index)
for d in top_diseases:
    pattern = "|".join(DISEASE_MAP[d])
    binary[d] = mesh_text.str.contains(pattern, case=False, na=False).astype(int)

cooc = binary.T.dot(binary)
cooc_arr = cooc.values.copy()
np.fill_diagonal(cooc_arr, 0)
cooc = pd.DataFrame(cooc_arr, index=cooc.index, columns=cooc.columns)

fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG)
ax.set_facecolor(CARD)
fig.suptitle("Top-8 Disease Co-occurrence Matrix",
             fontsize=14, fontweight="bold", color=TEXT, y=1.01)

import matplotlib.colors as mcolors
cmap = mcolors.LinearSegmentedColormap.from_list(
    "lumina", [CARD, "#164e63", ACCENT, AMBER, RED])

im = ax.imshow(cooc.values, cmap=cmap, aspect="auto")
ax.set_xticks(range(len(top_diseases)))
ax.set_yticks(range(len(top_diseases)))
ax.set_xticklabels(top_diseases, rotation=35, ha="right", fontsize=9)
ax.set_yticklabels(top_diseases, fontsize=9)

for i in range(len(top_diseases)):
    for j in range(len(top_diseases)):
        val = cooc.values[i, j]
        if val > 0:
            text_color = "white" if val < cooc.values.max() * 0.6 else BG
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=9, color=text_color, fontweight="bold")

plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02,
             label="Co-occurrence Count")
plt.tight_layout()
save("05_cooccurrence_heatmap")


# ════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Dataset Readiness Summary
# ════════════════════════════════════════════════════════════════════════════
print("Generating Fig 6: Readiness Summary…")
fig, ax = plt.subplots(figsize=(13, 6), facecolor=BG)
ax.set_facecolor(BG)
ax.axis("off")
fig.suptitle("LuminaRay AI — Dataset Readiness Report",
             fontsize=15, fontweight="bold", color=TEXT, y=0.97)

metrics = [
    # (label, value, detail, status_color)
    ("Total Patients",        "3,851",   "Unique UIDs",              ACCENT),
    ("Total Images",          "7,466",   "PNG format, normalized",   ACCENT),
    ("Normal Cases",          "35.8%",   "1,379 scans",              GREEN),
    ("Abnormal Cases",        "64.2%",   "2,472 scans",              AMBER),
    ("Paired Views",          "88.0%",   "Frontal + Lateral",        GREEN),
    ("Missing Findings",      "13.3%",   "514 empty — needs fill",   AMBER),
    ("Missing Comparisons",   "30.3%",   "1,166 empty — expected",   GREEN),
    ("Top Disease",           "Nodule",  "12.5% prevalence",         ACCENT),
    ("Most Critical Disease", "Pneumonia","Only 1.0% — imbalanced",  RED),
    ("Avg Report Length",     "27 words", "Findings section",        ACCENT),
    ("Label Density",         "2.06",    "Avg MeSH labels/patient",  ACCENT),
    ("Unique MeSH Terms",     "1,681",   "High vocabulary richness", VIOLET),
]

cols = 3
rows = (len(metrics) + cols - 1) // cols
cell_w, cell_h = 1.0 / cols, 1.0 / rows

for idx, (label, val, detail, color) in enumerate(metrics):
    row, col = divmod(idx, cols)
    x = col * cell_w + 0.01
    y = 1.0 - (row + 1) * cell_h + 0.01
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), cell_w - 0.02, cell_h - 0.02,
        boxstyle="round,pad=0.01",
        facecolor=color + "14", edgecolor=color + "44",
        transform=ax.transAxes))
    ax.text(x + (cell_w - 0.02) / 2, y + cell_h * 0.62, val,
            transform=ax.transAxes, ha="center",
            fontsize=15, fontweight="bold", color=color)
    ax.text(x + (cell_w - 0.02) / 2, y + cell_h * 0.35, label,
            transform=ax.transAxes, ha="center",
            fontsize=8.5, color=TEXT, fontweight="600")
    ax.text(x + (cell_w - 0.02) / 2, y + cell_h * 0.12, detail,
            transform=ax.transAxes, ha="center",
            fontsize=7.5, color=SUBTEXT)

save("06_readiness_summary")

print("\nAll 6 figures saved to analysis/plots/")
print("\n=== KEY FINDINGS ===")
print(f"  Dataset:    {TOTAL:,} patients, 7,466 images")
print(f"  Balance:    {normal_n/TOTAL*100:.1f}% normal / {(TOTAL-normal_n)/TOTAL*100:.1f}% abnormal")
print(f"  Top disease: Nodule (12.5%) | Rarest: Mass (0.4%)")
print(f"  Paired views: 88% of patients have both Frontal + Lateral")
print(f"  Missing data: findings 13.3% (needs imputation), comparison 30.3% (acceptable)")
print(f"  Imbalance alert: Pneumonia (1.0%), Pneumothorax (0.7%), Mass (0.4%) — need oversampling")
