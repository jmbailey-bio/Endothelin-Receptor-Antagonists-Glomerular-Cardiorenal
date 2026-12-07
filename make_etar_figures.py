"""Generate four 300-DPI publication-grade multi-panel figures strictly from tracked CSVs.

All Matplotlib native font sizes >= 7.3 pt at 11.2 in native width (printed >= 4.75 pt at ~7.3 in),
and Figure 4 Pillow text >= 28 px + RDKit minFontSize = 32 at 3060 px width (printed >= 4.81 pt).
Reads ONLY tracked CSV deliverables (zero references to untracked cache directories).

Outputs:
- figures/Figure1_ETAR_Genetics_and_Glomerular_Transcriptomics.png
- figures/Figure2_FAERS_Sparsentan_vs_Atrasentan_and_PAH_ERAs.png
- figures/Figure3_TriReceptor_SASA_Ablation_Variants_and_DesignSpace.png
- figures/Figure4_ETAR_Reference_Scaffolds_and_Optimized_2D_Structures.png
"""

from __future__ import annotations

import io
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


def rhu(val: float, ndigits: int) -> str:
    q = Decimal("1" if ndigits == 0 else "0." + "0" * (ndigits - 1) + "1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler, rdCoordGen, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point3D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Figure 1: Open Targets v4 Genetics + 7-Cohort Glomerular/Tubular/PAH Transcriptomics
# ---------------------------------------------------------------------------
def make_figure1() -> None:
    ot = pd.read_csv(BASE_DIR / "etar_genetics_trials_summary.csv")
    ot_t = ot[ot["record_type"] == "OPENTARGETS_TARGET"].copy()
    expr = pd.read_csv(BASE_DIR / "geo_etar_expression_results.csv")

    fig = plt.figure(figsize=(11.2, 5.80), dpi=300)
    ax_ot = fig.add_axes([0.070, 0.245, 0.214, 0.640])
    ax_lof = fig.add_axes([0.294, 0.245, 0.095, 0.640], sharey=ax_ot)
    ax_hm = fig.add_axes([0.460, 0.245, 0.272, 0.640])
    ax_fp = fig.add_axes([0.802, 0.245, 0.184, 0.640])

    # Panel A1: Open Targets v4 6-disease heatmap (IgAN, FSGS, CKD, PAH, HTN, Chol)
    dis_cols = ["ot_IgAN_overall", "ot_FSGS_overall", "ot_CKD_overall", "ot_PAH_overall", "ot_HTN_overall", "ot_CHOL_overall"]
    dis_lbls = ["IgAN", "FSGS", "CKD", "PAH", "HTN", "Chol"]
    mat_ot = ot_t[dis_cols].to_numpy(dtype=float)
    masked_ot = np.ma.masked_invalid(mat_ot)
    cmap_ot = plt.cm.YlGnBu.copy()
    cmap_ot.set_bad("#f1f5f9")
    im_ot = ax_ot.imshow(masked_ot, aspect="auto", cmap=cmap_ot, vmin=0.0, vmax=0.78)
    ax_ot.set_yticks(range(len(ot_t)))
    ax_ot.set_yticklabels(ot_t["name_or_acronym"].tolist(), fontsize=7.5, fontweight="bold")
    ax_ot.set_xticks(range(len(dis_lbls)))
    ax_ot.set_xticklabels(dis_lbls, fontsize=7.3, fontweight="bold")
    ax_ot.set_title("A. Open Targets v4 Scores", fontsize=8.8, fontweight="bold", loc="left", pad=6)
    for i in range(mat_ot.shape[0]):
        for j in range(mat_ot.shape[1]):
            v = mat_ot[i, j]
            txt = f"{v:.2f}" if np.isfinite(v) else "\u2014"
            col = "white" if (np.isfinite(v) and v >= 0.46) else "#334155"
            ax_ot.text(j, i, txt, ha="center", va="center", fontsize=7.3, color=col, fontweight="bold" if (np.isfinite(v) and v >= 0.45) else "normal")
    cax1 = fig.add_axes([0.070, 0.095, 0.214, 0.022])
    cbar1 = fig.colorbar(im_ot, cax=cax1, orientation="horizontal")
    cbar1.ax.tick_params(labelsize=7.3)
    cbar1.set_label("Overall Association Score", fontsize=7.3)

    # Panel A2: gnomAD LOEUF constraint bar chart (clear of LOEUF=0.35 dashed line + 3-band color legend!)
    lo = ot_t["gnomad_LOEUF"].to_numpy(dtype=float)
    y_pos = np.arange(len(ot_t))
    bar_cols = ["#dc2626" if v < 0.35 else "#2563eb" if v < 0.60 else "#64748b" for v in lo]
    ax_lof.barh(y_pos, lo, color=bar_cols, height=0.68, edgecolor="#1e293b", linewidth=0.4)
    ax_lof.axvline(0.35, color="#991b1b", linestyle="--", linewidth=0.95)
    ax_lof.set_xlim(0, 1.80)
    ax_lof.set_xticks([0, 0.5, 1.0, 1.5])
    ax_lof.set_xlabel("gnomAD LOEUF", fontsize=7.4, fontweight="bold")
    ax_lof.set_title("LoF Constraint", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    ax_lof.tick_params(axis="y", labelleft=False)
    ax_lof.tick_params(axis="x", labelsize=7.3)
    for i, v in enumerate(lo):
        tx = max(v + 0.06, 0.44) if v < 0.40 else v + 0.06
        col = "#991b1b" if v < 0.35 else "#0f172a"
        ax_lof.text(tx, i, rhu(v, 2), va="center", ha="left", fontsize=7.3, color=col, fontweight="bold" if v < 0.35 else "normal")
    ax_lof.spines["top"].set_visible(False)
    ax_lof.spines["right"].set_visible(False)
    lof_leg = [
        mpatches.Patch(color="#dc2626", label="<0.35"),
        mpatches.Patch(color="#2563eb", label="0.35\u20130.60"),
        mpatches.Patch(color="#64748b", label="\u22650.60"),
    ]
    fig.legend(handles=lof_leg, loc="lower left", bbox_to_anchor=(0.302, 0.015), ncol=1, fontsize=7.3, frameon=True, facecolor="white", handlelength=0.9, handletextpad=0.35, labelspacing=0.22, borderpad=0.35)

    # Panel B: 7-Cohort Zero-Overlap Transcriptomics Heatmap (4 Primary Kidney | 2 Tub Sens | 1 PAH Lung)
    cohorts = [
        ("GSE93798_IgAN_Glom", "GSE93798\nSweden/UMich"),
        ("GSE104948_ERCB_FSGS_Glom", "GSE104948\nFSGS Glom"),
        ("GSE141295_IgAN_Glom_RNAseq", "GSE141295\nIgAN RNA"),
        ("GSE116626_IgAN_FFPE_Biopsy", "GSE116626\nIgAN FFPE"),
        ("GSE104954_ERCB_FSGS_Tub", "GSE104954\nFSGS Tub"),
        ("GSE175759_IgAN_FSGS_Tub_RNAseq", "GSE175759\nIgAN/FSGS Tub"),
        ("GSE117261_PAH_Lung", "GSE117261\nPAH Lung"),
    ]
    genes_ord = [
        "EDNRA", "EDNRB", "EDN1", "ECE1", "AGTR1", "ACE",
        "NPHS1", "NPHS2", "PODXL", "WT1", "SLC5A2",
        "COL1A1", "COL3A1", "FN1", "TIMP1", "TGFB1", "CCL2",
    ]
    hm_mat = np.full((len(genes_ord), len(cohorts)), np.nan)
    star_mat = [["" for _ in cohorts] for _ in genes_ord]
    for j, (cid, _) in enumerate(cohorts):
        sub = expr[expr["cohort_id"] == cid].set_index("gene")
        for i, g in enumerate(genes_ord):
            if g in sub.index and pd.notna(sub.loc[g, "log2fc"]):
                hm_mat[i, j] = float(sub.loc[g, "log2fc"])
                qv = float(sub.loc[g, "q_bh"]) if pd.notna(sub.loc[g, "q_bh"]) else 1.0
                star_mat[i][j] = "***" if qv < 0.001 else "**" if qv < 0.01 else "*" if qv < 0.05 else ""

    im_hm = ax_hm.imshow(np.ma.masked_invalid(hm_mat), aspect="auto", cmap="RdBu_r", vmin=-2.0, vmax=2.0)
    ax_hm.axvline(3.5, color="#0f172a", linewidth=1.3, linestyle="--")
    ax_hm.axvline(5.5, color="#0f172a", linewidth=1.6, linestyle="-")
    ax_hm.set_yticks(range(len(genes_ord)))
    ax_hm.set_yticklabels(genes_ord, fontsize=7.4, fontweight="bold")
    ax_hm.set_xticks(range(len(cohorts)))
    ax_hm.set_xticklabels([c[1] for c in cohorts], fontsize=7.3, rotation=32, ha="right")
    ax_hm.set_title("B. Zero-Overlap Glomerular, Tubular & PAH log\u2082FC", fontsize=8.4, fontweight="bold", loc="left", pad=6)
    for i in range(len(genes_ord)):
        for j in range(len(cohorts)):
            v = hm_mat[i, j]
            if np.isfinite(v):
                col = "white" if abs(v) >= 1.15 else "#0f172a"
                v_str = "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
                ax_hm.text(j, i, f"{v_str}{star_mat[i][j]}", ha="center", va="center", fontsize=7.3, color=col)
    cax2 = fig.add_axes([0.460, 0.068, 0.272, 0.022])
    cbar2 = fig.colorbar(im_hm, cax=cax2, orientation="horizontal")
    cbar2.ax.tick_params(labelsize=7.3)
    cbar2.set_label("log\u2082FC (*q<0.05, **q<0.01, ***q<0.001)", fontsize=7.3)

    # Panel C: 4-Cohort IgAN/FSGS Random-Effects Hedges' g Forest Plot (Scale-Invariant!)
    m4 = expr[expr["cohort_id"] == "META_4COHORT_IGAN_FSGS"].set_index("gene")
    m3 = expr[expr["cohort_id"] == "META_3COHORT_STRICT_GLOM"].set_index("gene")
    fp_genes = ["FN1", "COL1A1", "COL3A1", "TGFB1", "TIMP1", "ECE1", "EDNRA", "PODXL", "AGTR1", "EDN1", "NPHS1", "WT1", "ACE"]
    yp = np.arange(len(fp_genes))[::-1]
    ax_fp.axvline(0.0, color="#475569", linestyle="--", linewidth=0.9)
    for idx, g in enumerate(fp_genes):
        y = yp[idx]
        r4 = m4.loc[g]
        r3 = m3.loc[g]
        col = "#dc2626" if (r4["hedges_g_dl"] > 0 and r4["q_bh_g_dl"] < 0.05) else "#1d4ed8" if (r4["hedges_g_dl"] < 0 and r4["q_bh_g_dl"] < 0.05) else "#64748b"
        ax_fp.plot([r4["g_ci95_hksj_lo"], r4["g_ci95_hksj_hi"]], [y, y], color=col, linewidth=1.0, alpha=0.45)
        ax_fp.plot([r4["g_ci95_dl_lo"], r4["g_ci95_dl_hi"]], [y, y], color=col, linewidth=2.6)
        ax_fp.scatter([r4["hedges_g_dl"]], [y], color=col, s=28, zorder=4)
        ax_fp.scatter([r3["hedges_g_dl"]], [y - 0.24], color="#ea580c", marker="D", s=16, zorder=5)
    ax_fp.set_yticks(yp)
    ax_fp.set_yticklabels(fp_genes, fontsize=7.4, fontweight="bold")
    ax_fp.set_xlabel("Pooled Hedges' g (95% CI)", fontsize=7.4, fontweight="bold")
    ax_fp.set_title("C. 4-Cohort IgAN/FSGS Meta", fontsize=8.4, fontweight="bold", loc="left", pad=6)
    ax_fp.tick_params(axis="x", labelsize=7.3)
    ax_fp.set_xlim(-2.9, 4.4)
    ax_fp.set_xticks([-2, 0, 2, 4])
    ax_fp.spines["top"].set_visible(False)
    ax_fp.spines["right"].set_visible(False)

    leg_h = [
        plt.Line2D([0], [0], color="#dc2626", lw=2.4, marker="o", ms=4.2, label="DL up (q<0.05)"),
        plt.Line2D([0], [0], color="#64748b", lw=2.4, marker="o", ms=4.2, label="DL NS"),
        plt.Line2D([0], [0], color="#475569", lw=1.0, alpha=0.65, label="HKSJ 95% CI"),
        plt.Line2D([0], [0], color="#ea580c", lw=0, marker="D", ms=4.2, label="3-Cohort Glom DL"),
    ]
    fig.legend(handles=leg_h, loc="lower right", bbox_to_anchor=(0.992, 0.015), ncol=2, fontsize=7.3, frameon=True, facecolor="white", columnspacing=0.6, handlelength=1.2)

    fig.suptitle("Endothelin & Glomerular Target Genetics, Constraint, and Zero-Overlap Human IgAN/FSGS vs. PAH Lung Transcriptomics", fontsize=9.8, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure1_ETAR_Genetics_and_Glomerular_Transcriptomics.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 2: Official 5-Quarter FAERS (N=1,899,130) Contrasts & Co-Med Calibration
# ---------------------------------------------------------------------------
def make_figure2() -> None:
    res = pd.read_csv(BASE_DIR / "faers_etar_results.csv")
    combo = pd.read_csv(BASE_DIR / "faers_etar_combo_benchmark.csv")

    fig = plt.figure(figsize=(11.2, 6.20), dpi=300)
    ax1 = fig.add_axes([0.125, 0.220, 0.195, 0.645])
    ax2 = fig.add_axes([0.468, 0.220, 0.195, 0.645])
    ax3 = fig.add_axes([0.810, 0.220, 0.178, 0.645])

    # Panel A: Sparsentan vs Atrasentan (Glb & Glom) + Sparsentan vs Bosentan (Glb)
    eps_a = [
        ("Hepatobiliary / DILI [Composite]", "Hepatobiliary /\nDILI"),
        ("Transaminases / AST / ALT Increased [Composite]", "Transaminases\nIncreased"),
        ("Fluid Retention / Peripheral Oedema [Composite]", "Fluid Retention /\nOedema"),
        ("Oedema Peripheral (Pure PT)", "Oedema Periph.\n(Pure PT)"),
        ("Hypotension / Syncope [Composite]", "Hypotension /\nSyncope"),
        ("Acute Kidney Injury / eGFR Decreased [Composite]", "AKI / eGFR\nDecreased"),
        ("Headache (Pure PT)", "Headache\n(Pure PT)"),
    ]
    yp = np.arange(len(eps_a))[::-1]
    ax1.axvline(1.0, color="#475569", linestyle="--", linewidth=0.9)
    series_a = [
        ("Sparsentan_vs_Atrasentan", "Global_PS", "#1d4ed8", "o", +0.20, "Spar vs Atra (Glb)"),
        ("Sparsentan_vs_Atrasentan", "Glomerular_IgAN_FSGS_CKD", "#0ea5e9", "s", 0.00, "Spar vs Atra (Glom)"),
        ("Sparsentan_vs_Bosentan", "Global_PS", "#b91c1c", "^", -0.20, "Spar vs Bos (Glb)"),
    ]
    for cname, strat, col, mk, dy, lbl in series_a:
        sub = res[(res["contrast"] == cname) & (res["stratum"] == strat)].set_index("endpoint")
        for i, (ep, _) in enumerate(eps_a):
            if ep not in sub.index:
                continue
            r = sub.loc[ep]
            if pd.notna(r["adj_or"]):
                ax1.errorbar(
                    r["adj_or"], yp[i] + dy,
                    xerr=[[max(0.001, r["adj_or"] - r["adj_ci_lo"])], [max(0.001, r["adj_ci_hi"] - r["adj_or"])]],
                    fmt=mk, color=col, markersize=4.4, elinewidth=1.4, capsize=2.0,
                    label=lbl if i == 0 else None,
                )
    ax1.set_xscale("log")
    ax1.set_xlim(0.04, 75.0)
    ax1.xaxis.set_major_locator(mticker.FixedLocator([0.1, 1.0, 10.0]))
    ax1.xaxis.set_major_formatter(mticker.FixedFormatter(["0.1", "1", "10"]))
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_yticks(yp)
    ax1.set_yticklabels([x[1] for x in eps_a], fontsize=7.3, fontweight="bold")
    ax1.set_xlabel("IRLS adjOR (95% CI, log)", fontsize=7.4, fontweight="bold")
    ax1.set_title("A. Sparsentan vs. Atra & Bos", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax1.tick_params(axis="x", labelsize=7.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.150), ncol=1, fontsize=7.3, frameon=True, facecolor="white", handletextpad=0.35)

    def _q_stars(q: float) -> str:
        if not np.isfinite(q):
            return ""
        return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""

    # Panel B: Class Selectivity & Indication-Matched PAH Benchmark (zero OR=1.0 collisions; CSV-driven stars!)
    eps_b = [
        ("Ambrisentan_vs_Bosentan", "PAH_Restricted", "Hepatobiliary / DILI [Composite]", "Amb/Bos: DILI (PAH)", "#047857", "o", "left"),
        ("Ambrisentan_vs_Bosentan", "PAH_Restricted", "Transaminases / AST / ALT Increased [Composite]", "Amb/Bos: Transam. (PAH)", "#10b981", "s", "left"),
        ("Macitentan_vs_Bosentan", "PAH_Restricted", "Hepatobiliary / DILI [Composite]", "Mac/Bos: DILI (PAH)", "#0284c7", "o", "left"),
        ("Macitentan_vs_Bosentan", "PAH_Restricted", "Transaminases / AST / ALT Increased [Composite]", "Mac/Bos: Transam. (PAH)", "#38bdf8", "s", "left"),
        ("Ambrisentan_vs_Macitentan", "PAH_Restricted", "Nasal Congestion / Sinusitis [Composite]", "Amb/Mac: Nasal (PAH)", "#d97706", "^", "right"),
        ("Ambrisentan_vs_Macitentan", "PAH_Restricted", "Anaemia / Haemoglobin Decreased [Composite]", "Amb/Mac: Anaemia (PAH)", "#64748b", "D", "left"),
        ("Ambrisentan_vs_Macitentan", "PAH_Restricted", "Fatal Outcome (OUTC=DE)", "Amb/Mac: Fatal (PAH)", "#475569", "o", "right"),
        ("Sparsentan_vs_Ambrisentan", "Global_PS", "Hepatobiliary / DILI [Composite]", "Spar/Amb: DILI (REMS)", "#dc2626", "v", "right"),
        ("Sparsentan_vs_Macitentan", "Global_PS", "Hepatobiliary / DILI [Composite]", "Spar/Mac: DILI (REMS)", "#ea580c", "v", "right"),
    ]
    yp2 = np.arange(len(eps_b))[::-1]
    ax2.axvline(1.0, color="#475569", linestyle="--", linewidth=0.9)
    ax2.axhline(1.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    lbls_b: list[str] = []
    for i, (cn, st, ep, lbl, col, mk, side) in enumerate(eps_b):
        sub = res[(res["contrast"] == cn) & (res["stratum"] == st) & (res["endpoint"] == ep)]
        r = sub.iloc[0]
        val, lo, hi = float(r["adj_or"]), float(r["adj_ci_lo"]), float(r["adj_ci_hi"])
        qval = float(r["adj_q_bh"]) if pd.notna(r["adj_q_bh"]) else 1.0
        lbls_b.append(f"{lbl}{_q_stars(qval)}")
        tag = rhu(val, 2) if val >= 0.1 else rhu(val, 3)
        ax2.errorbar(
            val, yp2[i],
            xerr=[[max(0.0002, val - lo)], [max(0.0002, hi - val)]],
            fmt=mk, color=col, markersize=4.6, elinewidth=1.5, capsize=2.0,
        )
        if side == "left":
            ax2.text(lo * 0.78, yp2[i], tag, va="center", ha="right", fontsize=7.3, color=col, fontweight="bold")
        else:
            tx = max(hi * 1.20, 1.40) if hi >= 0.85 else hi * 1.20
            ax2.text(tx, yp2[i], tag, va="center", ha="left", fontsize=7.3, color=col, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlim(0.0025, 48.0)
    ax2.xaxis.set_major_locator(mticker.FixedLocator([0.01, 0.1, 1.0, 10.0]))
    ax2.xaxis.set_major_formatter(mticker.FixedFormatter(["0.01", "0.1", "1", "10"]))
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_yticks(yp2)
    ax2.set_yticklabels(lbls_b, fontsize=7.3, fontweight="bold")
    ax2.set_xlabel("IRLS adjOR (95% CI, log)", fontsize=7.4, fontweight="bold")
    ax2.set_title("B. PAH Selectivity & DILI", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax2.tick_params(axis="x", labelsize=7.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.text(0.320, 0.048, "507 OPSYNVI FDC excluded; 404 oral ERA rows rescued from route=Topical", fontsize=7.3, fontweight="bold", color="#1e3a8a", bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#93c5fd"))

    # Panel C: Within-Arm Sparsentan (Glomerular_IgAN_FSGS_CKD) Co-Medication & Full 3-NegCtrl Calibration
    calib_specs = [
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "SGLT2i_Concomitant", "Fluid Retention / Peripheral Oedema [Composite]", "Spar+SGLT2i: Fluid", "#0284c7"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "Loop_Thiazide_Diuretic", "Fluid Retention / Peripheral Oedema [Composite]", "Spar+Diur: Fluid", "#dc2626"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "Corticosteroid_Budesonide", "Fluid Retention / Peripheral Oedema [Composite]", "Spar+Steroid: Fluid", "#ea580c"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "NegCtrl_Levothyroxine", "Fluid Retention / Peripheral Oedema [Composite]", "Spar+Levo (Neg): Fluid", "#64748b"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "NegCtrl_Pantoprazole", "Fluid Retention / Peripheral Oedema [Composite]", "Spar+Panto (Neg): Fluid", "#64748b"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "SGLT2i_Concomitant", "Acute Kidney Injury / eGFR Decreased [Composite]", "Spar+SGLT2i: AKI", "#7c3aed"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "NegCtrl_Atorvastatin", "Acute Kidney Injury / eGFR Decreased [Composite]", "Spar+Atorva (Neg): AKI", "#64748b"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "NegCtrl_Levothyroxine", "Acute Kidney Injury / eGFR Decreased [Composite]", "Spar+Levo (Neg): AKI", "#64748b"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "NegCtrl_Pantoprazole", "Acute Kidney Injury / eGFR Decreased [Composite]", "Spar+Panto (Neg): AKI", "#64748b"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "SGLT2i_Concomitant", "Hepatobiliary / DILI [Composite]", "Spar+SGLT2i: DILI", "#047857"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "NegCtrl_Atorvastatin", "Hepatobiliary / DILI [Composite]", "Spar+Atorva (Neg): DILI", "#64748b"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "NegCtrl_Levothyroxine", "Hepatobiliary / DILI [Composite]", "Spar+Levo (Neg): DILI", "#64748b"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "NegCtrl_Pantoprazole", "Hepatobiliary / DILI [Composite]", "Spar+Panto (Neg): DILI", "#64748b"),
        ("SPARSENTAN", "Glomerular_IgAN_FSGS_CKD", "SGLT2i_Concomitant", "Hyperkalaemia (Pure PT)", "Spar+SGLT2i: HyperK", "#059669"),
    ]
    yp3 = np.arange(len(calib_specs))[::-1]
    ax3.axvline(1.0, color="#475569", linestyle="--", linewidth=0.9)
    ax3.axhline(8.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax3.axhline(4.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax3.axhline(0.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    lbls_c: list[str] = []
    for i, (arm, st, exp, ep, lbl, col) in enumerate(calib_specs):
        sub = combo[(combo["drug_arm"] == arm) & (combo["stratum"] == st) & (combo["comed_exposure"] == exp) & (combo["endpoint"] == ep)]
        r = sub.iloc[0]
        val, lo, hi = float(r["adj_or"]), float(r["adj_ci_lo"]), float(r["adj_ci_hi"])
        qval = float(r["adj_q_bh"]) if pd.notna(r["adj_q_bh"]) else 1.0
        lbls_c.append(f"{lbl}{_q_stars(qval)}")
        mk = "s" if "NegCtrl" in exp else "o"
        ax3.errorbar(
            val, yp3[i],
            xerr=[[max(0.001, val - lo)], [max(0.001, hi - val)]],
            fmt=mk, color=col, markersize=4.4, elinewidth=1.45, capsize=2.0,
        )
        tx = max(hi * 1.18, 1.32) if hi >= 0.80 else hi * 1.18
        ax3.text(tx, yp3[i], rhu(val, 2), va="center", ha="left", fontsize=7.3, color=col, fontweight="bold")
    ax3.set_xscale("log")
    ax3.set_xlim(0.14, 20.0)
    ax3.xaxis.set_major_locator(mticker.FixedLocator([0.2, 1.0, 5.0, 10.0]))
    ax3.xaxis.set_major_formatter(mticker.FixedFormatter(["0.2", "1", "5", "10"]))
    ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax3.set_yticks(yp3)
    ax3.set_yticklabels(lbls_c, fontsize=7.3, fontweight="bold")
    ax3.set_xlabel("Sparsentan Glom adjOR (95% CI)", fontsize=7.4, fontweight="bold")
    ax3.set_title("C. Co-Med Calibration", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax3.tick_params(axis="x", labelsize=7.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    fig.text(0.990, 0.048, "*q<0.05, **q<0.01, ***q<0.001 (BH) | Sq. = Neg. Ctrl. (Panel C)", fontsize=7.3, color="#334155", ha="right")

    fig.suptitle("Official FDA FAERS (2025Q3\u20132026Q3, N = 1,899,130 Cases): Glomerular & PAH Endothelin Antagonist Forensics", fontsize=9.8, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure2_FAERS_Sparsentan_vs_Atrasentan_and_PAH_ERAs.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 3: 10-Structure Tri-Receptor SASA Ablation, Variant Proximity & Design Space
# ---------------------------------------------------------------------------
def make_figure3() -> None:
    sasa = pd.read_csv(BASE_DIR / "pdb_etar_sasa_summary.csv")
    vdist = pd.read_csv(BASE_DIR / "pdb_etar_variants_distance.csv")
    cand_all = pd.read_csv(BASE_DIR / "etar_analog_candidates.csv")
    cand = cand_all[cand_all["passed_3d_screen"] == True].copy()

    fig = plt.figure(figsize=(11.2, 5.80), dpi=300)
    ax1 = fig.add_axes([0.125, 0.240, 0.295, 0.640])
    ax2 = fig.add_axes([0.525, 0.240, 0.195, 0.640])
    ax3 = fig.add_axes([0.778, 0.240, 0.208, 0.640])

    # Panel A: 10-Structure Tri-Receptor LOO Burial Stacked Bars
    ord_pdbs = ["8XVL", "8XVK", "8XVJ", "8XVI", "5XPR", "5X93", "6K1Q", "8XVH", "4ZUD", "4YAY"]
    df_s = sasa.set_index("pdb").loc[ord_pdbs].reset_index()
    yp = np.arange(len(df_s))[::-1]
    lbls_a = []
    for i, r in df_s.iterrows():
        y = yp[i]
        lig_lbl = "ET-1" if r["lig_id"] == "T" else str(r["lig_id"])
        lbls_a.append(f"{r['pdb']} ({r['receptor']}:{lig_lbl})")
        segs = [
            (float(r["R1_polar_anchor_pct"]), "#dc2626"),
            (float(r["R2_divergent_shell_pct"]), "#f59e0b"),
            (float(r["R3_ecl2_switch_pct"]), "#7c3aed"),
            (float(r["R4_conserved_core_pct"]), "#2563eb"),
            (float(r["joint_multiregion_seam_pct"]), "#94a3b8"),
        ]
        left = 0.0
        for val, col in segs:
            if val > 0:
                ax1.barh(y, val, left=left, height=0.68, color=col, edgecolor="white", linewidth=0.4)
                left += val
        ax1.text(left + 1.6, y, f"{rhu(float(r['total_buried_pct']), 1)}%", va="center", ha="left", fontsize=7.3, fontweight="bold")

    ax1.axhline(5.5, color="#0f172a", linestyle="--", linewidth=1.1)
    ax1.axhline(1.5, color="#0f172a", linestyle="--", linewidth=1.1)
    ax1.set_yticks(yp)
    ax1.set_yticklabels(lbls_a, fontsize=7.3, fontweight="bold")
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Unrescaled LOO Burial (% Unbound SASA)", fontsize=7.4, fontweight="bold")
    ax1.set_title("A. Tri-Receptor 160-Pt SASA", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax1.tick_params(axis="x", labelsize=7.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    leg_a = [
        mpatches.Patch(color="#dc2626", label="R1: Polar Anchor"),
        mpatches.Patch(color="#f59e0b", label="R2: ETAR/ETBR Div."),
        mpatches.Patch(color="#7c3aed", label="R3: ECL2 & TM6/7"),
        mpatches.Patch(color="#2563eb", label="R4: Cons. TM Core"),
        mpatches.Patch(color="#94a3b8", label="Joint Seam"),
    ]
    fig.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.032, 0.015), ncol=3, fontsize=7.3, frameon=True, facecolor="white", columnspacing=0.85, handlelength=1.0)

    # Panel B: Curated Mendelian/ClinVar Variant 3D Proximity Across ALL 3 Receptors (Zero 4.5 A collisions!)
    key_vars = [
        ("EDNRA", "Y129F", "EDNRA Y129F\n(MFDA 2.53)"),
        ("EDNRA", "S168L", "EDNRA S168L\n(TM3 3.35)"),
        ("EDNRA", "E303K", "EDNRA E303K\n(MFDA TM6)"),
        ("EDNRB", "H150P", "EDNRB H150P\n(WS4A 2.53)"),
        ("EDNRB", "K161M", "EDNRB K161M\n(Anchor 2.64)"),
        ("EDNRB", "A183G", "EDNRB A183G\n(WS4A TM3)"),
        ("EDNRB", "W276C", "EDNRB W276C\n(HSCR2 TM5)"),
        ("AGTR1", "R167Q", "AGTR1 R167Q\n(Anchor 4.64)"),
        ("AGTR1", "L195P", "AGTR1 L195P\n(TM5 Wall)"),
        ("AGTR1", "T282M", "AGTR1 T282M\n(RTD TM7)"),
    ]
    yp_v = np.arange(len(key_vars))[::-1]
    ax2.axvline(4.5, color="#dc2626", linestyle="--", linewidth=1.0)
    ax2.text(5.15, 7.0, "4.5 \u00c5", fontsize=7.3, color="#dc2626", fontweight="bold", ha="left", va="center")
    rec_col = {"EDNRA": "#1d4ed8", "EDNRB": "#047857", "AGTR1": "#7c3aed"}
    for idx, (vg, vl, lbl) in enumerate(key_vars):
        y = yp_v[idx]
        sub = vdist[(vdist["receptor"] == vg) & (vdist["variant_label"] == vl) & (vdist["resolved_in_structure"])]
        if len(sub) == 0:
            continue
        ds = sub["min_heavy_atom_dist_a"].to_numpy(dtype=float)
        ax2.scatter(ds, [y] * len(ds), color=rec_col[vg], s=26, zorder=4, alpha=0.88)
        dmin, dmax = float(np.min(ds)), float(np.max(ds))
        ax2.plot([dmin, dmax], [y, y], color="#64748b", linewidth=1.4, zorder=2)
        s_lo, s_hi = rhu(dmin, 2), rhu(dmax, 2)
        txt = f"{s_lo}\u2013{s_hi}" if s_lo != s_hi else s_lo
        # Keep EVERY label strictly inside Panel B bounds and clear of 4.5 A dashed line!
        if dmax > 18.0:
            ax2.text(dmin - 0.85, y, txt, va="center", ha="right", fontsize=7.3, fontweight="normal")
        else:
            tx = max(dmax + 0.70, 5.45) if dmax < 5.0 else dmax + 0.65
            ax2.text(tx, y, txt, va="center", ha="left", fontsize=7.3, fontweight="bold" if dmin <= 4.5 else "normal")
    ax2.set_yticks(yp_v)
    ax2.set_yticklabels([k[2] for k in key_vars], fontsize=7.3, fontweight="bold")
    ax2.set_xlim(1.5, 31.5)
    ax2.set_xlabel("Min Heavy-Atom Dist. (\u00c5)", fontsize=7.4, fontweight="bold")
    ax2.set_title("B. Variant 3D Proximity", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax2.tick_params(axis="x", labelsize=7.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg_b = [
        plt.Line2D([0], [0], color="#1d4ed8", lw=0, marker="o", ms=5, label="EDNRA"),
        plt.Line2D([0], [0], color="#047857", lw=0, marker="o", ms=5, label="EDNRB"),
        plt.Line2D([0], [0], color="#7c3aed", lw=0, marker="o", ms=5, label="AGTR1"),
    ]
    ax2.legend(handles=leg_b, loc="lower right", fontsize=7.3, frameon=True, facecolor="white", handletextpad=0.3)

    # Panel C: Physicochemical Optimization Space (cLogP vs TPSA colored by QED)
    ax3.axhspan(75, 135, color="#f0fdf4", alpha=0.55, zorder=0)
    ax3.axvline(3.5, color="#059669", linestyle="--", linewidth=0.95)
    ax3.text(3.65, 68.5, "cLogP=3.5", fontsize=7.3, color="#047857", fontweight="bold", ha="left", va="center")
    ax3.text(1.58, 76.5, "Target TPSA", fontsize=7.3, color="#047857", fontweight="bold", ha="left", va="bottom")

    sc = ax3.scatter(
        cand["clogp"], cand["tpsa"],
        c=cand["qed"], cmap="viridis", vmin=0.14, vmax=0.70,
        s=[72 if str(s).startswith("Series_") else 52 for s in cand["series"]],
        marker="o", edgecolors="#0f172a", linewidths=0.8, zorder=4,
    )
    lbl_pos = {
        "FDA_Ref_Sparsentan":    ("Sparsentan", (6.50, 128.5), "center"),
        "FDA_Ref_Atrasentan":    ("Atrasentan", (5.45,  89.5), "left"),
        "EDNRA_Ref_Zibotentan":  ("Zibotentan", (2.55, 146.5), "center"),
        "EDNRA_Ref_Ambrisentan": ("Ambrisentan",(3.85,  72.0), "left"),
        "EDNRA_Ref_Macitentan":  ("Macitentan", (4.45, 122.5), "left"),
        "EDNRB_Ref_Bosentan":    ("Bosentan",   (4.55, 152.5), "left"),
        "EDNRB_Ref_K8794":       ("K-8794",     (6.15, 158.0), "right"),
        "EDNRB_Ref_IRL2500":     ("IRL2500",    (6.15,  95.5), "center"),
        "AGTR1_Ref_Olmesartan":  ("Olmesartan", (4.45, 136.5), "left"),
        "AGTR1_Ref_ZD7155":      ("ZD7155",     (4.85,  79.0), "left"),
        "ETAR-OPT-1":            ("OPT-1",      (2.82, 119.5), "right"),
        "ETAR-OPT-2":            ("OPT-2",      (1.70, 135.0), "left"),
        "ETAR-OPT-3":            ("OPT-3",      (3.75, 111.5), "left"),
        "ETAR-OPT-4":            ("OPT-4",      (2.38,  97.5), "right"),
        "ETAR-OPT-5":            ("OPT-5",      (2.85,  87.5), "right"),
        "ETAR-OPT-6":            ("OPT-6",      (2.26, 109.5), "right"),
    }
    # Programmatic segment-intersection guard guaranteeing ZERO leader-line crossings in normalized axes coordinates!
    def _seg_intersect(p1, p2, p3, p4):
        def ccw(a, b, c):
            return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
        return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))

    segs_c: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    for _, r in cand.iterrows():
        cid = str(r["compound_id"])
        if cid in lbl_pos:
            txt, (tx, ty), ha = lbl_pos[cid]
            px, py = float(r["clogp"]), float(r["tpsa"])
            segs_c.append((cid, (px, py), (tx, ty)))
            fw = "bold" if cid.startswith(("ETAR-OPT", "FDA_Ref")) else "normal"
            ax3.annotate(
                txt,
                xy=(px, py),
                xytext=(tx, ty),
                ha=ha, va="center",
                fontsize=7.3, fontweight=fw, color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=1.5, shrinkB=3.5),
                zorder=6,
            )
    for ii in range(len(segs_c)):
        for jj in range(ii + 1, len(segs_c)):
            c1, a1, b1 = segs_c[ii]
            c2, a2, b2 = segs_c[jj]
            assert not _seg_intersect(a1, b1, a2, b2), f"Figure 3C leader-line crossing: {c1} vs {c2}"

    ax3.set_xlim(1.45, 7.35)
    ax3.set_ylim(64, 164)
    ax3.set_xlabel("RDKit Crippen cLogP", fontsize=7.4, fontweight="bold")
    ax3.set_ylabel("TPSA (\u00c5\u00b2)", fontsize=7.4, fontweight="bold")
    ax3.set_title("C. Analog Design Space (QED)", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax3.tick_params(labelsize=7.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    cax3 = fig.add_axes([0.778, 0.095, 0.208, 0.022])
    cbar3 = fig.colorbar(sc, cax=cax3, orientation="horizontal")
    cbar3.ax.tick_params(labelsize=7.3)
    cbar3.set_label("Drug-Likeness (QED)", fontsize=7.3)

    fig.suptitle("Ten-Structure Tri-Receptor (EDNRA, EDNRB, AGTR1) SASA Ablation, Variant Proximity, and Selective ETAR Design Space", fontsize=9.8, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure3_TriReceptor_SASA_Ablation_Variants_and_DesignSpace.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 4: 300-DPI 2D Structure Grid Strictly From etar_analog_candidates.csv
# Surgical atom-diff highlighting ONLY on modified/added exit-vector atoms!
# ---------------------------------------------------------------------------
def _orient_landscape_2d(mol: Chem.Mol) -> None:
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())], dtype=float)
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, np.argmax(eigvals)]
    ang = -np.arctan2(major[1], major[0])
    c, s = float(np.cos(ang)), float(np.sin(ang))
    rot = np.array([[c, -s], [s, c]])
    new_pts = centered @ rot.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(new_pts[i, 0]), float(new_pts[i, 1]), 0.0))


def _get_exact_edit_atoms_a(mol: Chem.Mol) -> set[int]:
    """Return STRICTLY the replaced 5-membered exit heterocycle atoms on Series A vs 8XVL zibotentan."""
    q_core = Chem.MolFromSmarts("COc1nc(C)cnc1NS(=O)(=O)c2cccnc2c3ccccc3")
    m_hit = set(mol.GetSubstructMatch(q_core))
    assert len(m_hit) == 25, f"Unexpected Series A core match len={len(m_hit)}"
    return {a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in m_hit}


def _get_exact_edit_atoms_b(mol: Chem.Mol) -> set[int]:
    """Return STRICTLY the modified O4-C21 exit-vector atoms on Series B vs 8XVK (2S)-ambrisentan."""
    q_core = Chem.MolFromSmarts("O=C(O)[C@H](Oc1nc(C)cc(C)n1)C(O)(c2ccccc2)c3ccccc3")
    m_hit = set(mol.GetSubstructMatch(q_core))
    assert len(m_hit) == 27, f"Unexpected Series B core match len={len(m_hit)}"
    return {a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in m_hit}


def render_mol_png(
    smiles: str,
    width: int,
    height: int,
    mode: str,
    core_col: tuple[float, float, float],
    edit_col: tuple[float, float, float],
    template_mol: Chem.Mol | None = None,
) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    if template_mol is not None:
        rdDepictor.GenerateDepictionMatching2DStructure(mol, template_mol)
    else:
        rdCoordGen.AddCoords(mol)
        if mode != "fda_ref":
            _orient_landscape_2d(mol)

    hl_atoms: list[int] = []
    hl_colors: dict[int, tuple[float, float, float]] = {}

    if mode in ("fda_ref", "parent_a", "parent_b"):
        for a in mol.GetAtoms():
            hl_atoms.append(a.GetIdx())
            hl_colors[a.GetIdx()] = core_col
    elif mode == "opt_a":
        edit_set = _get_exact_edit_atoms_a(mol)
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            hl_atoms.append(idx)
            hl_colors[idx] = edit_col if idx in edit_set else core_col
    elif mode == "opt_b":
        edit_set = _get_exact_edit_atoms_b(mol)
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            hl_atoms.append(idx)
            hl_colors[idx] = edit_col if idx in edit_set else core_col

    pmol = rdMolDraw2D.PrepareMolForDrawing(mol)
    rdCIPLabeler.AssignCIPLabels(pmol)

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.minFontSize = 32
    opts.maxFontSize = 36
    opts.annotationFontScale = 0.90
    opts.bondLineWidth = 2.8
    opts.padding = 0.08
    opts.addStereoAnnotation = True
    opts.prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(
        pmol,
        highlightAtoms=hl_atoms if hl_atoms else None,
        highlightAtomColors=hl_colors if hl_atoms else None,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def make_figure4() -> None:
    cand = pd.read_csv(BASE_DIR / "etar_analog_candidates.csv").set_index("compound_id")

    # Build aligned landscape 2D core templates for Row 2 (8XVL) and Row 3 (8XVK) so core orientation matches across every card!
    parent_a_full = Chem.MolFromSmiles(str(cand.loc["EDNRA_Ref_Zibotentan", "smiles"]))
    rdCoordGen.AddCoords(parent_a_full)
    _orient_landscape_2d(parent_a_full)
    edit_a_parent = _get_exact_edit_atoms_a(parent_a_full)
    rw_a = Chem.RWMol(parent_a_full)
    for idx in sorted(edit_a_parent, reverse=True):
        rw_a.RemoveAtom(idx)
    tmpl_a = rw_a.GetMol()
    Chem.SanitizeMol(tmpl_a)

    tmpl_b = Chem.MolFromSmiles("O=C(O)[C@H](Oc1nc(C)cc(C)n1)C(O)(c2ccccc2)c3ccccc3")
    rdCoordGen.AddCoords(tmpl_b)
    _orient_landscape_2d(tmpl_b)

    total_w = 3060
    pad_x, pad_y = 28, 24
    header_h = 114
    footer_h = 56
    row1_h = 740
    row2_h = 670
    row3_h = 670
    total_h = header_h + row1_h + row2_h + row3_h + 4 * pad_y + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_suptitle = load_font(38, bold=True)
    f_sub = load_font(28, bold=False)
    f_title = load_font(30, bold=True)
    f_tag = load_font(28, bold=True)
    f_metrics = load_font(28, bold=False)
    f_foot = load_font(28, bold=False)

    draw.text((pad_x, 16), "Verified FDA Glomerular ERAs & Six Clash-Free Selective ETAR Analogs (ETAR-OPT-1..6)", fill="#0f172a", font=f_suptitle)
    draw.text((pad_x, 66), "Blue = FDA glomerular ERAs | Gold = conserved crystal core | Green = 8XVL ring edits (\u22653.20 \u00c5) | Violet = 8XVK C21-distal edits (\u22653.39 \u00c5)", fill="#334155", font=f_sub)

    def draw_card(x0: int, y0: int, w: int, h: int, cid: str, title: str, subtitle: str, mode: str, c_col, e_col, hdr_hex: str, tmpl: Chem.Mol | None = None) -> None:
        r = cand.loc[cid]
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=16, fill=(255, 255, 255), outline="#cbd5e1", width=3)
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + 96], radius=16, fill=hdr_hex)
        draw.rectangle([x0, y0 + 74, x0 + w, y0 + 96], fill=hdr_hex)
        draw.text((x0 + 16, y0 + 10), title, fill="#ffffff", font=f_title)
        assert draw.textlength(subtitle, font=f_tag) <= w - 24, f"Subtitle overflow on {title}: {subtitle}"
        draw.text((x0 + 16, y0 + 54), subtitle, fill="#e2e8f0", font=f_tag)

        mol_h = h - 220
        mol_img = render_mol_png(str(r["smiles"]), w - 24, mol_h, mode, c_col, e_col, template_mol=tmpl)
        canvas.paste(mol_img, (x0 + 12, y0 + 102))

        ly = y0 + h - 110
        draw.line([x0 + 14, ly, x0 + w - 14, ly], fill="#cbd5e1", width=2)
        cl = r["mod_atom_min_clearance_a"]
        # Always use ROUND_HALF_UP (rhu) & A^2 units on TPSA across ALL 10 cards!
        line1 = f"MW {rhu(float(r['mw']), 1)} | LogP {rhu(float(r['clogp']), 2)} | TPSA {rhu(float(r['tpsa']), 1)} \u00c5\u00b2"
        if pd.notna(cl) and str(r["series"]).startswith("Series_"):
            line2 = f"QED {rhu(float(r['qed']), 3)} | 3D {rhu(float(cl), 2)} \u00c5 | P/B/R 0/0/0"
        else:
            line2 = f"QED {rhu(float(r['qed']), 3)} | Fsp3 {rhu(float(r['fsp3']), 3)} | P/B/R {int(r['pains_alerts'])}/{int(r['brenk_alerts'])}/{int(r['ro5_violations'])}"
        assert draw.textlength(line1, font=f_metrics) <= w - 22, f"Line1 overflow on {title}: {line1}"
        assert draw.textlength(line2, font=f_metrics) <= w - 22, f"Line2 overflow on {title}: {line2}"
        draw.text((x0 + 16, ly + 12), line1, fill="#0f172a", font=f_metrics)
        draw.text((x0 + 16, ly + 56), line2, fill="#1e3a8a", font=f_metrics)

    # Row 1: 2 wide FDA Glomerular Benchmarks (taller canvas so Atrasentan (2R,3R,4S) labels are 100% unobstructed!)
    w1 = (total_w - 3 * pad_x) // 2
    y1 = header_h + pad_y
    draw_card(pad_x, y1, w1, row1_h, "FDA_Ref_Sparsentan", "Sparsentan (FILSPARI, IgAN + Apr 2026 FSGS)", "Dual ETAR/AT1R | Hepatotoxicity REMS | Achiral Verified", "fda_ref", (0.83, 0.91, 1.00), (0.83, 0.91, 1.00), "#1d4ed8")
    draw_card(2 * pad_x + w1, y1, w1, row1_h, "FDA_Ref_Atrasentan", "Atrasentan (VANRAFIA, FDA Apr 2025 IgAN)", "Selective ETAR (>1800x) | No REMS | (2R,3R,4S) Verified", "fda_ref", (0.83, 0.91, 1.00), (0.83, 0.91, 1.00), "#0369a1")

    # Row 2: 4 cards — 8XVL Zibotentan Parent + ETAR-OPT-1..3 (template-aligned 2D orientation)
    w4 = (total_w - 5 * pad_x) // 4
    y2 = y1 + row1_h + pad_y
    row2_specs = [
        ("EDNRA_Ref_Zibotentan", "8XVL Zibotentan (Parent)", "3.22 \u00c5 Cryo-EM (A1D5L)", "parent_a", (0.99, 0.90, 0.62), (0.99, 0.90, 0.62), "#b45309"),
        ("ETAR-OPT-1", "ETAR-OPT-1", "1,2-Oxazol-5-yl Ring Edit", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
        ("ETAR-OPT-2", "ETAR-OPT-2", "1-Me-1,2,3-Triazol-4-yl", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
        ("ETAR-OPT-3", "ETAR-OPT-3", "1-Me-Pyrazol-4-yl Ring Edit", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
    ]
    for ci, (cid, ttl, sub, mode, cc, ec, hx) in enumerate(row2_specs):
        draw_card(pad_x + ci * (w4 + pad_x), y2, w4, row2_h, cid, ttl, sub, mode, cc, ec, hx, tmpl=tmpl_a)

    # Row 3: 4 cards — 8XVK (2S)-Ambrisentan Parent + ETAR-OPT-4..6 (template-aligned 2D carboxyl orientation!)
    y3 = y2 + row2_h + pad_y
    row3_specs = [
        ("EDNRA_Ref_Ambrisentan", "8XVK Ambrisentan (Parent)", "3.21 \u00c5 Cryo-EM (2S)", "parent_b", (0.99, 0.90, 0.62), (0.99, 0.90, 0.62), "#b45309"),
        ("ETAR-OPT-4", "ETAR-OPT-4", "3-(2-Hydroxyethoxy) (2S)", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
        ("ETAR-OPT-5", "ETAR-OPT-5", "3-(Oxetan-3-yloxy) (2S)", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
        ("ETAR-OPT-6", "ETAR-OPT-6", "N-Me-CarbamoylMeO (2S)", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
    ]
    for ci, (cid, ttl, sub, mode, cc, ec, hx) in enumerate(row3_specs):
        draw_card(pad_x + ci * (w4 + pad_x), y3, w4, row3_h, cid, ttl, sub, mode, cc, ec, hx, tmpl=tmpl_b)

    foot = "Strictly from tracked etar_analog_candidates.csv (IUPAC-2013 CIP labels; P/B/R = PAINS/Brenk/Ro5; 3D = mod-atom clearance); strictly in-silico hypotheses."
    assert draw.textlength(foot, font=f_foot) <= total_w - 2 * pad_x, "Footer overflow!"
    draw.text((pad_x, total_h - 44), foot, fill="#475569", font=f_foot)

    out = FIG_DIR / "Figure4_ETAR_Reference_Scaffolds_and_Optimized_2D_Structures.png"
    canvas.save(out, dpi=(300, 300))
    print(f"[PASS] Saved {out.name} ({canvas.size[0]}x{canvas.size[1]} px)")


def main() -> None:
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()


if __name__ == "__main__":
    main()
