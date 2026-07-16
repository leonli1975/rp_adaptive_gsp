"""
Project Summary — One-Page Overview

Generates a publication-quality single-page summary figure with all key results
from the MVP, suitable for group meeting presentations.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.titlesize': 8
})

import numpy as np


def create_summary():
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor("white")

    # Title
    plt.figtext(0.5, 0.97, "Adaptive Graph LMS Filtering for Online Topology Change Detection",
                ha="center", fontsize=20, fontweight="bold", color="#1a3a5c")
    plt.figtext(0.5, 0.94, "IEEE 33-bus / 123-bus Distribution Networks — MVP Results Summary",
                ha="center", fontsize=13, color="#555555")
    plt.figtext(0.5, 0.915, "Affiliation: School of Electronic Engineering  |  Contact: Li Lao",
                ha="center", fontsize=10, color="#888888", style="italic")

    # ---- Section 1: Problem & Method ----
    y0 = 0.88
    plt.figtext(0.03, y0, "PROBLEM & METHOD", fontsize=11, fontweight="bold", color="#1565C0")

    method_text = (
        "Problem: Detect topology changes (faults, reconfig, DG switching) in distribution\n"
        "networks using only real-time PMU voltage phasor data — no prior topology knowledge.\n\n"
        "Method: Power network → Graph G(V,E,W) with L=I−D⁻¹ᐟ²WD⁻¹ᐟ². Train per-node\n"
        "polynomial Graph LMS filter H(S)=ΣhₖSᵏ on pre-change data. Freeze coefficients,\n"
        "then monitor normalized residual r(t) = ||e||²/||y||² via CUSUM detector.\n\n"
        "Key Innovation: Normalized residual eliminates signal magnitude effects — raw residual\n"
        "decreases when topology change flattens voltage profile, masking the filter mismatch."
    )
    plt.figtext(0.03, y0 - 0.10, method_text, fontsize=8.5, fontfamily="monospace",
                verticalalignment="top", color="#333333",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#E3F2FD", edgecolor="#1565C0", alpha=0.3))

    # ---- Section 2: Core Detection Results ----
    y1 = 0.62
    plt.figtext(0.03, y1, "CORE DETECTION RESULTS", fontsize=11, fontweight="bold", color="#2E7D32")

    # Table 1: System comparison
    col_labels = ["System", "Method", "Ratio", "SNR", "Delay"]
    table1_data = [
        ["IEEE 33-bus (33)",  "Freeze (norm)",  "13.55x", "44.82σ", "0"],
        ["Real IEEE 123 (128)","Freeze (norm)",   "5.98x", "29.72σ", "0"],
        ["Real IEEE 123 (128)","GFT Leakage",    "13.73x","202.71σ", "0"],
        ["Synth 8500 (2000)", "Freeze (norm)",   "9.04x",  "9.90σ", "0"],
    ]
    table1 = plt.table(cellText=table1_data, colLabels=col_labels,
                        loc="center", cellLoc="center",
                        colWidths=[0.14, 0.12, 0.08, 0.10, 0.06])
    table1.auto_set_font_size(False)
    table1.set_fontsize(8.5)
    table1.scale(1.0, 1.4)
    # Position table using axes
    ax_table1 = plt.axes([0.03, y1 - 0.21, 0.55, 0.18])
    ax_table1.axis("off")
    # Recreate in the axes
    t1 = ax_table1.table(cellText=table1_data, colLabels=col_labels,
                         cellLoc="center", loc="center",
                         colWidths=[0.16, 0.14, 0.09, 0.11, 0.07])
    t1.auto_set_font_size(False)
    t1.set_fontsize(8.5)
    for key, cell in t1.get_celld().items():
        if key[0] == 0:
            cell.set_facecolor("#C8E6C9")
            cell.set_text_props(weight="bold", color="#1B5E20")
        elif key[0] in [1, 4]:
            cell.set_facecolor("#E8F5E9")

    # ---- Section 3: Multi-Type Changes ----
    y2 = 0.40
    plt.figtext(0.03, y2, "MULTI-TYPE CHANGE DETECTION (IEEE 33-bus)", fontsize=11, fontweight="bold", color="#E65100")

    table2_data = [
        ["Tie Closure (5 switches)",  "13.77x", "29.98σ", "✓"],
        ["Line Fault (meshed→open)",  "16.70x", "41.82σ", "✓"],
        ["Load Transfer (1MW shift)", "10.22x", "27.59σ", "✓"],
        ["DG Switching (1.5MW PV)",   "5.21x",  "15.03σ", "✓"],
        ["Load Step (+50% peak)",     "1.17x",   "0.46σ", "✗ (correct!)"],
    ]
    col_labels2 = ["Change Type", "Ratio", "SNR", "Detectable"]
    ax_table2 = plt.axes([0.03, y2 - 0.20, 0.55, 0.16])
    ax_table2.axis("off")
    t2 = ax_table2.table(cellText=table2_data, colLabels=col_labels2,
                         cellLoc="center", loc="center",
                         colWidths=[0.20, 0.08, 0.10, 0.12])
    t2.auto_set_font_size(False)
    t2.set_fontsize(8.5)
    for key, cell in t2.get_celld().items():
        if key[0] == 0:
            cell.set_facecolor("#FFE0B2")
            cell.set_text_props(weight="bold", color="#BF360C")
        elif key[0] == 5:
            cell.set_facecolor("#FFECB3")

    # Note about selectivity
    plt.figtext(0.03, y2 - 0.385, "Key: Uniform load scaling NOT detected → method is SELECTIVE to structure changes, robust to magnitude changes",
                fontsize=8, color="#E65100", style="italic")

    # ---- Section 4: Extensions (Right Column) ----
    xr = 0.53
    yr = y0
    plt.figtext(xr, yr, "EXTENSIONS & SCALABILITY", fontsize=11, fontweight="bold", color="#7B1FA2")

    extensions = [
        ("Distributed LMS", "Per-node local NLMS\n"
         "K-hop communication\n"
         "83.9% msg reduction\n"
         "Identical accuracy"),
        ("3-Phase Extension", "99-node 3-phase graph\n"
         "Independent per-phase\n"
         "power flows (ABC)\n"
         "1P: 21.4x > 3P: 14.2x"),
        ("GFT Baseline", "Spectral leakage method\n"
         "Best on 123-bus: 203σ\n"
         "O(N³) eigendecomp\n"
         "Complementary to LMS"),
        ("Detection Stats", "CUSUM vs GLRT vs Page\n"
         "10 MC trials @ 25dB\n"
         "Perfect separation\n"
         "0% Pfa @ 100% Pd"),
    ]

    y_pos = yr - 0.08
    for title, body in extensions:
        plt.figtext(xr, y_pos, title, fontsize=9, fontweight="bold", color="#7B1FA2")
        plt.figtext(xr, y_pos - 0.065, body, fontsize=7.5, fontfamily="monospace",
                    color="#333333", verticalalignment="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#F3E5F5",
                             edgecolor="#7B1FA2", alpha=0.3))
        y_pos -= 0.105

    # ---- Section 5: Computational Scaling ----
    y3 = 0.10
    plt.figtext(0.03, y3 + 0.08, "COMPUTATIONAL SCALING", fontsize=11, fontweight="bold", color="#00695C")

    scaling_text = (
        "O(KN) linear scaling confirmed:   33 nodes: 0.12ms  →  8,500 nodes: 1.04ms  →  100,000 nodes: ~11ms (est.)\n"
        "All within 20ms window for 50Hz PMU reporting.  Memory: 3.2MB @ 8,500 nodes.  50Hz real-time: ✓"
    )
    plt.figtext(0.03, y3 + 0.02, scaling_text, fontsize=8.5, fontfamily="monospace",
                color="#00695C",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#E0F2F1", edgecolor="#00695C", alpha=0.3))

    # ---- Bottom: Publication Info ----
    plt.figtext(0.5, 0.03, "Target: IEEE Trans. Signal Processing / IEEE Trans. Smart Grid  |  "
                "13 experiments  |  17 references  |  Code: github.com/imbird/rp_adaptive_gsp",
                ha="center", fontsize=9, color="#888888", style="italic")

    plt.figtext(0.5, 0.01, "Contributions: (1) Adaptive Graph LMS for topology detection  "
                "(2) Normalized residual metric  (3) Distributed/local implementation  "
                "(4) O(KN) real-time scalability",
                ha="center", fontsize=9, color="#555555")

    plt.savefig("/home/lgc/rp_adaptive_gsp/project_summary.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.rcParams.update({
    'font.size': 18,           # 全局字体
    'axes.labelsize': 20,      # 轴标签
    'xtick.labelsize': 16,     # X轴刻度
    'ytick.labelsize': 16,     # Y轴刻度
    'legend.fontsize': 16,     # 图例
    })
    plt.savefig("/home/lgc/rp_adaptive_gsp/project_summary.svg",dpi=300,
                bbox_inches="tight", facecolor="white")
    print("Project summary saved to project_summary.png")


if __name__ == "__main__":
    create_summary()
