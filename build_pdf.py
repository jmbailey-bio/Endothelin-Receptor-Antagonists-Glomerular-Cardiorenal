"""Compile Endothelin_Receptor_Antagonists_Glomerular_Cardiorenal_Preprint.md into a
typeset 300-DPI preprint PDF via Chrome headless.

Includes programmatic PyMuPDF post-compilation assertions verifying:
- Exact printed width/scale and printed font sizes >= 4.70 pt across Figures 1-4 (including Figure 4 RDKit stereo labels).
- Zero hardcoded local home-directory paths in decoded PDF text.
- Interior-page whitespace balance <= 20.0%.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "Endothelin_Receptor_Antagonists_Glomerular_Cardiorenal_Preprint.md"
PDF_PATH = BASE_DIR / "Endothelin_Receptor_Antagonists_Glomerular_Cardiorenal_Preprint.pdf"
TMP_HTML = BASE_DIR / ".cache" / "manuscript_build.html"
TMP_HTML.parent.mkdir(parents=True, exist_ok=True)

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
]

FIGURE_CAPTIONS = {
    "figures/Figure1_ETAR_Genetics_and_Glomerular_Transcriptomics.png": (
        "Figure 1. Endothelin and Glomerular Target Genetics, Constraint, and Zero-Overlap Human IgAN/FSGS vs. PAH Lung Transcriptomics (N = 335 Unique GSMs, 0 Overlap). "
        "(A) Fully paginated Open Targets Platform v4 overall scores across IgA nephropathy (MONDO_0005342), FSGS (MONDO_0100313), CKD (MONDO_0005300), PAH (MONDO_0015924), "
        "hypertension (MONDO_0005044), and cholestasis (MONDO_0001751) paired with gnomAD LOEUF constraint (NR3C2 < 0.35 red; EDNRA 0.44 and ECE1 0.47 moderately constrained). "
        "(B) Seven-cohort zero-overlap log\u2082FC heatmap separating four primary IgAN/FSGS cohorts from two orthogonal tubulointerstitial compartment sensitivities (GSE104954, GSE175759; dashed line) "
        "and human PAH lung (GSE117261, n = 83; solid line), demonstrating polar-opposite EDN1/EDNRA surge vs. EDNRB/AGTR1 suppression in PAH lung compared with glomerular ECM fibrosis. "
        "(C) Scale-invariant 4-cohort IgAN/FSGS random-effects Hedges' g forest plot (DL thick / HKSJ thin 95% CIs; orange diamonds = 3-cohort strict microdissected glomeruli DL)."
    ),
    "figures/Figure2_FAERS_Sparsentan_vs_Atrasentan_and_PAH_ERAs.png": (
        "Figure 2. Official FDA FAERS (2025Q3\u20132026Q3, N = 1,899,130 Deduplicated Cases; 8,528 Single-Agent PS Reports): Glomerular & PAH Endothelin Antagonist Forensics. "
        "(A) Multi-stratum age-adjusted IRLS odds ratios (95% CI, log scale) comparing sparsentan (n = 4,622; median age 49 yr) against early-launch atrasentan (n = 68; 72.1% missing age; Global PS and Glomerular strata) "
        "and bosentan (n = 751), highlighting 70% lower fluid-retention reporting (adjOR 0.294\u20130.304) and FDR-non-significant hypotension (Global adjOR 5.74, q = 0.067; Glomerular adjOR 3.92, p = 0.061) with dual ETAR/AT1R blockade vs. atrasentan. "
        "(B) Direct indication-matched PAH_Restricted selectivity contrasts (adjusted for age <18 yr) confirming markedly lower hepatobiliary/DILI reporting for ambrisentan (adjOR 0.094) and macitentan (0.191) vs. bosentan, "
        "3.66-fold higher nasal congestion for selective ETAR ambrisentan vs. dual macitentan, and balanced PAH mortality (adjOR 1.002). "
        "(C) Within-arm sparsentan Glomerular co-medication calibration contrasting SGLT2i, diuretics, and corticosteroids against three negative controls (squares), showing the 2.02\u20132.98\u00d7 AKI polypharmacy ceiling alongside elevated SGLT2i DILI (adjOR 1.88, q = 0.0038 vs. null levothyroxine/pantoprazole)."
    ),
    "figures/Figure3_TriReceptor_SASA_Ablation_Variants_and_DesignSpace.png": (
        "Figure 3. Ten-Structure Tri-Receptor (EDNRA, EDNRB, AGTR1) 160-Point Shrake\u2013Rupley SASA Ablation, Variant Proximity, and Selective ETAR Design Space. "
        "(A) Unrescaled exact leave-one-out ligand burial (% unbound SASA) across four EDNRA cryo-EM structures (8XVL/K/J/I), four EDNRB structures (5XPR/5X93/6K1Q/8XVH), and two AGTR1 structures (4ZUD/4YAY), "
        "quantifying conserved R1 polar-anchor burial (12.6\u201318.4%) across all three receptors and selective R2 divergent-shell engagement (7.0\u20138.7% in EDNRA vs. 2.5% in 5XPR bosentan; 0.0% in AGTR1 by construction). "
        "(B) Static minimum 3D heavy-atom distances for curated Mendelian and ClinVar variants relative to the 4.5 \u00c5 direct-contact threshold across all same-receptor structures: EDNRA Y129F spans 3.74\u20135.25 \u00c5 all-structure (3.74\u20133.75 \u00c5 to zibotentan/macitentan), "
        "EDNRB H150P spans 3.14\u20135.11 \u00c5 all-structure (3.14\u20133.74 \u00c5 to antagonists), EDNRB K161M spans 3.40\u20134.61 \u00c5 all-structure (3.40\u20133.96 \u00c5 to ET-1/IRL2500/K-8794), and AGTR1 R167Q spans 2.85\u20132.88 \u00c5 (olmesartan/ZD7155). "
        "(C) RDKit Crippen cLogP vs. TPSA colored by QED showing lipophilic clinical REMS benchmarks (sparsentan cLogP 6.54, bosentan 4.20) vs. six clash-free ETAR-OPT-1..6 hypotheses (cLogP 2.45\u20133.31)."
    ),
    "figures/Figure4_ETAR_Reference_Scaffolds_and_Optimized_2D_Structures.png": (
        "Figure 4. Verified FDA Glomerular Reference ERAs and Six Clash-Free Selective ETAR Analogs (ETAR-OPT-1..6). "
        "2D structures rendered at 300 DPI via RDKit rdCoordGen/rdDepictor and IUPAC-2013 rdCIPLabeler strictly from tracked etar_analog_candidates.csv. "
        "Top row (blue): FDA-approved achiral sparsentan (FILSPARI, IgAN + Apr 2026 FSGS, Hepatotoxicity REMS) and chiral (2R,3R,4S)-atrasentan (VANRAFIA, Apr 2025 IgAN, No REMS). "
        "Middle row (gold/green): 3.22 \u00c5 cryo-EM 8XVL zibotentan parent A1D5L and Series A bioisosteric ring replacements of the partially buried (83.3%) 1,3,4-oxadiazole preserving buried Lys140/Lys166/Arg326 and Tyr129/Phe161/Thr359 contacts "
        "(only replaced 5-membered ring highlighted green; TPSA 111.9\u2013124.8 \u00c5\u00b2, core RMSD 0.063 \u00c5, mod-atom clearance 3.20\u20133.33 \u00c5). "
        "Bottom row (gold/violet): 3.21 \u00c5 cryo-EM 8XVK (2S)-ambrisentan parent A1D5J and Series B metabolically benign polar exit-vector analogs lowering cLogP strictly below 3.50 (2.63\u20133.29) while preserving the (2S) carboxylate anchor and Phe161/Thr359 clamp "
        "(only C21-distal exit atoms highlighted violet, preserving gold O4; core RMSD 0.080\u20130.088 \u00c5, mod-atom clearance 3.39\u20134.26 \u00c5). All six analogs carry PAINS/Brenk/Ro5 = 0 and are strictly in-silico hypotheses."
    ),
}


def img_to_data_uri(rel_path: str) -> str:
    b64 = base64.b64encode((BASE_DIR / rel_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_figure_html(rel_path: str, max_h_in: float) -> str:
    cap = FIGURE_CAPTIONS[rel_path]
    return (
        f'<figure class="pub-fig">\n'
        f'  <img src="{img_to_data_uri(rel_path)}" style="max-height:{max_h_in}in;" alt="{cap[:60]}" />\n'
        f'  <figcaption>{cap}</figcaption>\n'
        f'</figure>\n'
    )


def inject_figures(html: str) -> str:
    reps = [
        (
            r"<p><em>\(See <strong>Figure 1</strong>, <a[^>]*>Figure1_ETAR_Genetics_and_Glomerular_Transcriptomics\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure1_ETAR_Genetics_and_Glomerular_Transcriptomics.png", 4.05),
        ),
        (
            r"<p><em>\(See <strong>Figure 2</strong>, <a[^>]*>Figure2_FAERS_Sparsentan_vs_Atrasentan_and_PAH_ERAs\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure2_FAERS_Sparsentan_vs_Atrasentan_and_PAH_ERAs.png", 4.35),
        ),
        (
            r"<p><em>\(See <strong>Figure 3</strong>, <a[^>]*>Figure3_TriReceptor_SASA_Ablation_Variants_and_DesignSpace\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure3_TriReceptor_SASA_Ablation_Variants_and_DesignSpace.png", 4.05),
        ),
        (
            r"<p><em>\(See <strong>Figure 4</strong>, <a[^>]*>Figure4_ETAR_Reference_Scaffolds_and_Optimized_2D_Structures\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure4_ETAR_Reference_Scaffolds_and_Optimized_2D_Structures.png", 5.85),
        ),
    ]
    for pat, rep in reps:
        html, n = re.subn(pat, rep, html)
        assert n == 1, f"Expected 1 match for {pat}, got {n}"
    return html


def postprocess_html(html: str) -> str:
    html = re.sub(r"(</h1>\s*)<p>", r'\1<p class="meta-block">', html, count=1)
    html = re.sub(r"(5\. Data &amp; Code Availability</h2>\s*)<p>", r'\1<p class="avail-block">', html, count=1)
    # Rewrite relative Markdown links (e.g., scripts/CSVs) to public GitHub blob URLs so Chrome never emits local file-URI PDF annotations
    repo_blob_base = "https://github.com/jmbailey-bio/Endothelin-Receptor-Antagonists-Glomerular-Cardiorenal/blob/main/"
    html = re.sub(
        r'href="(?!https?://|mailto:|#|data:)([^"]+)"',
        lambda m: f'href="{repo_blob_base}{m.group(1).lstrip("./")}"',
        html,
    )
    html, n_refs = re.subn(r"(6\. References</h2>\s*)<ol>", r'\1<ol class="refs-list">', html, count=1)
    assert n_refs == 1, f"Expected 1 References <ol>, got {n_refs}"
    html = re.sub(r"<p>(<strong>Table \d+\.)", r'<p class="table-title">\1', html)
    html = re.sub(r"(</table>\s*)<p>(<em>)", r'\1<p class="table-footnote">\2', html)

    idx = [0]

    def repl_tbl(_: re.Match[str]) -> str:
        idx[0] += 1
        return f'<table class="tbl tbl-{idx[0]}">'

    html = re.sub(r"<table>", repl_tbl, html)

    for tnum in (1, 2, 3, 4):
        pat = rf'(<p class="table-title"><strong>Table {tnum}\..*?<table class="tbl tbl-{tnum}">.*?</table>\s*<p class="table-footnote">.*?</p>)'
        html, n_wrap = re.subn(pat, r'<div class="keep-table-block">\1</div>', html, flags=re.S)
        assert n_wrap == 1, f"Failed to wrap Table {tnum} block (matches={n_wrap})"

    parts = re.split(r"(<[^>]+>)", html)
    for i, tok in enumerate(parts):
        if tok.startswith("<"):
            continue
        tok = re.sub(
            r"\(([+\u2212\-]?\d+\.\d+(?:\s+to\s+|[\u2013\-])[+\u2212\-]?\d+\.\d+)\)",
            r'<span class="ci-nowrap">(\1)</span>',
            tok,
        )
        tok = re.sub(
            r"\b((?:adjOR|OR|HR)\s*=?\s*\d+\.\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"(\d+\.\d+e[\u2212\-]\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = tok.replace("(Pure PT)", '<span class="ci-nowrap">(Pure PT)</span>')
        tok = re.sub(
            r"(\b\d+(?:\.\d+)?[\u2013\-]\d+(?:\.\d+)?\s*(?:\u00c5\u00b2?|\u00c5|A2?|days?|d\b|mg|%|Da))",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"\b((?:MONDO|NCT|GSE|EDNRA|EDNRB|EDN1|ECE1|AGTR1|ACE2|NPHS1|NPHS2|SLC5A2|NR3C2|ABCB11|COL1A1|COL3A1|TIMP1|TGFB1|HAVCR1|FILSPARI|VANRAFIA|LETAIRIS|OPSUMIT|TRACLEER|OPSYNVI|A1D5L|A1D5J|A1D5I|ETAR-OPT|ETAR-REJ|NDA\d+)[A-Za-z0-9_\-]*)\b",
            r'<span class="id-nohyph">\1</span>',
            tok,
        )
        # Allow soft breaks after underscores in long technical filenames/tokens to prevent justified-text word-spacing rivers
        tok = re.sub(r"([A-Za-z0-9]{4,}_)(?=[A-Za-z0-9]{3,})", r"\1<wbr>", tok)
        parts[i] = tok
    return "".join(parts)


CSS = """
@page {
  size: letter;
  margin: 0.32in 0.43in 0.38in 0.43in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  font-size: 7.45pt;
  line-height: 1.21;
  color: #111827;
  margin: 0;
  padding: 0 2pt;
}
h1 {
  font-size: 11.6pt;
  line-height: 1.20;
  color: #0f172a;
  margin: 0 0 4.0pt 0;
  padding-bottom: 3.5pt;
  border-bottom: 1.5pt solid #1d4ed8;
}
h2 {
  font-size: 9.3pt;
  color: #0f172a;
  margin: 6.0pt 0 2.6pt 0;
  padding-bottom: 1.5pt;
  border-bottom: 0.75pt solid #cbd5e1;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 8.4pt;
  color: #1e3a8a;
  margin: 4.8pt 0 2.0pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
p { margin: 0 0 3.2pt 0; text-align: justify; hyphens: none; -webkit-hyphens: none; }
.id-nohyph { hyphens: none; -webkit-hyphens: none; white-space: nowrap; }
p.meta-block { text-align: left; hyphens: none; line-height: 1.28; font-size: 7.55pt; }
p.avail-block { text-align: left; hyphens: none; line-height: 1.28; }
p.table-title { margin: 3.6pt 0 1.6pt 0; break-after: avoid; page-break-after: avoid; text-align: left; hyphens: none; font-size: 7.35pt; }
p.table-footnote { font-size: 6.45pt; line-height: 1.18; color: #334155; text-align: left; hyphens: none; margin: -1.5pt 0 3.6pt 0; break-before: avoid; page-break-before: avoid; }
div.keep-table-block { break-inside: avoid; page-break-inside: avoid; margin: 1.2pt 0 3.0pt 0; }
hr { border: none; border-top: 0.75pt solid #e2e8f0; margin: 3.5pt 0; }
ul, ol { margin: 1.8pt 0 3.0pt 0; padding-left: 14pt; }
li { margin-bottom: 1.2pt; text-align: left; hyphens: none; font-size: 7.35pt; line-height: 1.19; overflow-wrap: break-word; }
ol.refs-list li { font-size: 6.20pt; line-height: 1.11; margin-bottom: 0.60pt; break-inside: avoid; page-break-inside: avoid; }
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 6.7pt;
  background: #f1f5f9;
  padding: 0.2pt 1.3pt;
  border-radius: 2pt;
  hyphens: none;
  -webkit-hyphens: none;
  overflow-wrap: break-word;
}
.ci-nowrap {
  white-space: nowrap;
  hyphens: none;
  -webkit-hyphens: none;
}
a { color: #1d4ed8; text-decoration: none; overflow-wrap: break-word; }
table.tbl {
  width: 100%;
  border-collapse: collapse;
  margin: 0 0 1.8pt 0;
  font-size: 5.95pt;
  line-height: 1.10;
  table-layout: auto;
}
table.tbl th, table.tbl td {
  border: 0.5pt solid #cbd5e1;
  padding: 0.95pt 1.8pt;
  vertical-align: middle;
  text-align: center;
  hyphens: none;
}
table.tbl th:first-child, table.tbl td:first-child { text-align: left; }
table.tbl-1 th:nth-child(2), table.tbl-1 td:nth-child(2),
table.tbl-2 th:nth-child(2), table.tbl-2 td:nth-child(2),
table.tbl-2 th:nth-child(3), table.tbl-2 td:nth-child(3),
table.tbl-3 th:nth-child(2), table.tbl-3 td:nth-child(2),
table.tbl-3 th:nth-child(11), table.tbl-3 td:nth-child(11),
table.tbl-4 th:nth-child(2), table.tbl-4 td:nth-child(2) { text-align: left; }
table.tbl th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  border-bottom: 1pt solid #94a3b8;
}
table.tbl tr:nth-child(even) td { background: #f8fafc; }
table.tbl-2 td:nth-child(4), table.tbl-2 td:nth-child(5), table.tbl-2 td:nth-child(6), table.tbl-2 td:nth-child(7), table.tbl-2 td:nth-child(8) { white-space: nowrap; }
table.tbl-3 td:nth-child(1), table.tbl-3 td:nth-child(3), table.tbl-3 td:nth-child(4), table.tbl-3 td:nth-child(5), table.tbl-3 td:nth-child(6), table.tbl-3 td:nth-child(7), table.tbl-3 td:nth-child(8), table.tbl-3 td:nth-child(9), table.tbl-3 td:nth-child(10) { white-space: nowrap; }
table.tbl-4 td:nth-child(1), table.tbl-4 td:nth-child(3), table.tbl-4 td:nth-child(4), table.tbl-4 td:nth-child(5), table.tbl-4 td:nth-child(6), table.tbl-4 td:nth-child(7), table.tbl-4 td:nth-child(8), table.tbl-4 td:nth-child(9), table.tbl-4 td:nth-child(10), table.tbl-4 td:nth-child(11) { white-space: nowrap; }
figure.pub-fig {
  margin: 3.5pt 0 3.5pt 0;
  padding: 2.0pt;
  border: 0.5pt solid #e2e8f0;
  border-radius: 3pt;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
  text-align: center;
}
figure.pub-fig img {
  width: 100%;
  max-width: 100%;
  height: auto;
  object-fit: contain;
  display: block;
  margin: 0 auto 3pt auto;
}
figure.pub-fig figcaption {
  font-size: 6.7pt;
  line-height: 1.22;
  color: #334155;
  text-align: left;
  hyphens: none;
}
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return c
    raise RuntimeError("No Chrome/Chromium binary found for headless PDF compilation")


def audit_compiled_pdf(pdf_path: Path) -> None:
    """Programmatically verify printed figure font sizes >= 4.70 pt, zero local-path leaks, and interior whitespace <= 20%."""
    doc = pymupdf.open(pdf_path)
    full_txt = ""
    fig_idx = 0
    mpl_min_pt = {1: 7.3, 2: 7.3, 3: 7.3}
    mpl_native_w_pt = 11.2 * 72.0  # 806.4 pt

    print(f"PDF audit: {len(doc)} pages")
    max_interior_blank = 0.0
    for pno, pg in enumerate(doc, start=1):
        txt = pg.get_text("text")
        full_txt += txt + "\n"
        page_h = pg.rect.height
        blocks = [b for b in pg.get_text("blocks") if b[1] < page_h - 24.0]
        imgs = pg.get_image_info(xrefs=True)
        max_y = 0.0
        for b in blocks:
            max_y = max(max_y, b[3])
        for im in imgs:
            max_y = max(max_y, im["bbox"][3])
        usable_bottom = page_h - 0.50 * 72.0
        trailing_pct = max(0.0, (usable_bottom - max_y) / usable_bottom * 100.0)
        print(f"  Page {pno:2d}: bottom_y={max_y:5.1f}/{usable_bottom:5.1f} pt (trailing_blank={trailing_pct:4.1f}%)")
        if pno < len(doc):
            max_interior_blank = max(max_interior_blank, trailing_pct)

        for im in imgs:
            fig_idx += 1
            bbox = im["bbox"]
            pw = bbox[2] - bbox[0]
            ph = bbox[3] - bbox[1]
            iw = im["width"]
            ih = im["height"]
            scale_pt_per_px = pw / float(iw)
            if fig_idx in mpl_min_pt:
                mpl_scale = pw / mpl_native_w_pt
                min_printed = mpl_min_pt[fig_idx] * mpl_scale
                print(f"    Figure {fig_idx}: {iw}x{ih} px -> {pw:.1f}x{ph:.1f} pt | mpl_scale={mpl_scale:.3f} -> min_printed_font={min_printed:.2f} pt")
                assert min_printed >= 4.70, f"Figure {fig_idx} min printed font {min_printed:.2f} pt < 4.70 pt!"
            elif fig_idx == 4:
                p_tag = 28.0 * scale_pt_per_px
                p_atom = 32.0 * scale_pt_per_px
                p_stereo = (32.0 * 0.90) * scale_pt_per_px
                print(
                    f"    Figure 4: {iw}x{ih} px -> {pw:.1f}x{ph:.1f} pt | scale={scale_pt_per_px:.4f} pt/px -> "
                    f"card_text={p_tag:.2f} pt, RDKit_atom={p_atom:.2f} pt, RDKit_stereo={p_stereo:.2f} pt"
                )
                for lbl, val in [("card_text", p_tag), ("atom", p_atom), ("stereo", p_stereo)]:
                    assert val >= 4.70, f"Figure 4 {lbl} printed size {val:.2f} pt < 4.70 pt!"

    assert fig_idx == 4, f"Expected 4 embedded figures in PDF, found {fig_idx}"
    forbidden_home = "/U" + "sers/"
    forbidden_file = "fi" + "le://"
    assert forbidden_home not in full_txt, "Detected hardcoded local home-directory leak in decoded PDF text!"
    assert forbidden_file not in full_txt, "Detected file:// leak in decoded PDF text!"

    bad_links = []
    total_links = 0
    for pno, pg in enumerate(doc, start=1):
        for lnk in pg.get_links():
            uri = str(lnk.get("uri") or "")
            if uri:
                total_links += 1
                if forbidden_home in uri or forbidden_file in uri:
                    bad_links.append((pno, uri))
    assert not bad_links, f"Detected local path / file:// PDF link annotations: {bad_links[:5]}"

    raw_bytes = pdf_path.read_bytes()
    assert forbidden_home.encode("ascii") not in raw_bytes, "Detected local home-directory leak in raw PDF bytes!"
    assert forbidden_file.encode("ascii") not in raw_bytes, "Detected file:// leak in raw PDF bytes!"

    assert max_interior_blank <= 20.0, f"Max interior trailing blank {max_interior_blank:.1f}% > 20.0%!"
    print(f"[PASS] PyMuPDF audit: all 4 figures >= 4.70 pt printed font, max interior trailing blank = {max_interior_blank:.1f}%, {total_links} external links verified, 0 local-path/file:// leaks in text, links, or raw bytes")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body_html = inject_figures(body_html)
    body_html = postprocess_html(body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Dual ETAR/AT1R Versus Selective Endothelin-A Antagonism in Glomerular Disease</title>
<style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    TMP_HTML.write_text(full_html, encoding="utf-8")
    chrome = find_chrome()
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        TMP_HTML.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.exists():
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Chrome PDF build failed (rc={res.returncode})")
    print(f"[PASS] Compiled {PDF_PATH.name} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")
    audit_compiled_pdf(PDF_PATH)


if __name__ == "__main__":
    main()
