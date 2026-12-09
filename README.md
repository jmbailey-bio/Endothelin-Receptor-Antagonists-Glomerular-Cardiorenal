# Dual ETAR/AT1R Versus Selective Endothelin-A Antagonism in Glomerular Disease: Transcriptomics, FAERS Safety, and Tri-Receptor Selectivity

Passed internal AI review (2026-12-07).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24943244.svg)](https://doi.org/10.5281/zenodo.24943244)
[![Source and artifact checks](https://github.com/jmbailey-bio/Endothelin-Receptor-Antagonists-Glomerular-Cardiorenal/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/Endothelin-Receptor-Antagonists-Glomerular-Cardiorenal/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Jacob M. Bailey (Independent Researcher, ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))
**Date:** December 7, 2026
**Preprint DOI:** [10.5281/zenodo.24943244](https://doi.org/10.5281/zenodo.24943244)
**License:** MIT

## Overview

This repository provides a four-pillar translational pharmacology analysis contrasting dual ETAR/AT1R antagonism (**sparsentan**, FILSPARI; full IgAN approval + April 2026 FSGS expansion) against selective ETAR antagonism (**atrasentan**, VANRAFIA, approved without REMS; **ambrisentan**, LETAIRIS; **zibotentan**) and dual ETAR/ETBR comparators (**macitentan**, OPSUMIT; **bosentan**, TRACLEER):

1. **Pillar 1 — Target Genetics, Clinical Trials, Mendelian Variants, and Zero-Overlap Human Transcriptomics** ([geo_etar_glomerular_atlas.py](geo_etar_glomerular_atlas.py)):
   - Fully paginated Open Targets Platform v4 queries across 12 targets (`EDNRA`, `EDNRB`, `EDN1`, `ECE1`, `AGTR1`, `ACE`, `ACE2`, `NPHS1`, `NPHS2`, `SLC5A2`, `NR3C2`, `ABCB11`; `23,101` target-disease pairs) and 7 MONDO disease ontologies.
   - Live ClinicalTrials.gov v2 audit of 20 pivotal glomerular, CKD, PAH, and hypertension trials (`13,111` enrolled or planned participants).
   - 20 UniProt + MyVariant.info `hg38` coding variants across `EDNRA`, `EDNRB`, and `AGTR1` with embedded multiallelic unit tests (`rs786205230` Y129F/Y129C; `rs397514687` R126*/R126G).
   - 7 strictly zero-overlap human transcriptomic cohorts (`335` unique GSMs, `0` overlap): 4 independent primary IgAN/FSGS cohorts (`GSE93798` Gothenburg/Univ. of Michigan, `GSE104948`, `GSE141295`, `GSE116626` row-centered log2) with both raw `log2FC` and scale-invariant `Hedges' g` DL/HKSJ random-effects meta-analyses, plus 2 tubulointerstitial compartment sensitivities (`GSE104954`, `GSE175759` `n = 68`) and human PAH lung comparator (`GSE117261`).
2. **Pillar 2 — 2026 DailyMed SPL Audits, Official Drugs@FDA Approvals, and 5-Quarter FAERS Forensics** ([faers_etar_cardiorenal_analysis.py](faers_etar_cardiorenal_analysis.py)):
   - Live DailyMed SPL XML and FDA Drugs@FDA audit capturing 2025 embryo-fetal REMS removals across the ERA class, quarterly FILSPARI vs. monthly Bosentan REMS LFT schedules, LETAIRIS Section 5.5 hematological flagging, and FILSPARI's April 13, 2026 FSGS expansion.
   - Official FDA FAERS ASCII forensics (`2025Q3–2026Q3`; `N = 1,899,130` unique surviving cases; `8,528` mutually exclusive single-agent PS cases; `0` dual-PS overlaps excluded; `507` OPSYNVI FDC cases isolated; `404` oral ERA rows rescued from `route = Topical` export miscoding).
   - Separation-pruned age-adjusted (`age_lt18`, `age_ge60`, `age_missing`) binomial IRLS GLMs across 7 contrasts, 16 endpoints, and 7 strata (`Glomerular_IgAN_FSGS_CKD`, `PAH_Restricted`, `PAH_Adult_Ge18`, etc.) with per contrast × stratum BH FDR, plus within-arm co-medication calibration against 3 negative controls (`levothyroxine`, `atorvastatin`, `pantoprazole`).
3. **Pillar 3 — Ten-Structure Tri-Receptor Shrake-Rupley SASA Ablation** ([pdb_etar_selectivity_sasa.py](pdb_etar_selectivity_sasa.py)):
   - Unified 160-point Fibonacci-sphere SASA leave-one-out ablation across `EDNRA` (`8XVL`, `8XVK`, `8XVJ`, `8XVI`), `EDNRB` (`5XPR`, `5X93`, `6K1Q`, `8XVH`), and `AGTR1` (`4ZUD`, `4YAY`), with live pairwise alignment (including gap-aligned `EDNRB` Pro87), Class-A Ballesteros-Weinstein anchors, coordinate-level mutation audits, asymmetric-unit partner/fusion plus X-ray crystallographic symmetry-mate burial audits (`0.000%`), and same-isoform variant 3D proximity.
4. **Pillar 4 — RCSB CCD 3D-Stereo Verification and Rigid-Crystal Analog Screening** ([validate_etar_analogs_rdkit.py](validate_etar_analogs_rdkit.py)):
   - 100% 3D stereo + chiral graph verification of all 8 crystal ligands from RCSB CCD CIFs, DailyMed Section 11 + PubChem verification of sparsentan and `(2R,3R,4S)`-atrasentan with enantiomer/diastereomer rejection tests, and 6 clash-free, UFF core-constrained, IUPAC-SMARTS-verified selective ETAR analogs (`ETAR-OPT-1..6`, including metabolically benign `3-(oxetan-3-yloxy)` `ETAR-OPT-5`) plus 5 rejected steric probes (`ETAR-REJ-1..5`) as strictly in-silico hypotheses.

## Reproducing End-to-End

```bash
python3.12 -m venv .cache/venv
.cache/venv/bin/pip install numpy pandas scipy statsmodels matplotlib biopython rdkit requests markdown pillow pymupdf

.cache/venv/bin/python -B geo_etar_glomerular_atlas.py
.cache/venv/bin/python -B faers_etar_cardiorenal_analysis.py
.cache/venv/bin/python -B pdb_etar_selectivity_sasa.py
.cache/venv/bin/python -B validate_etar_analogs_rdkit.py
.cache/venv/bin/python -B make_etar_figures.py
.cache/venv/bin/python -B build_pdf.py
```

Official FAERS quarterly ASCII ZIP files (`2025Q3–2026Q3`) automatically download from FDA when absent from `.cache/faers_ascii/`.

## Key Deliverables

- Manuscript Markdown & Typeset PDF: [Endothelin_Receptor_Antagonists_Glomerular_Cardiorenal_Preprint.md](Endothelin_Receptor_Antagonists_Glomerular_Cardiorenal_Preprint.md), [Endothelin_Receptor_Antagonists_Glomerular_Cardiorenal_Preprint.pdf](Endothelin_Receptor_Antagonists_Glomerular_Cardiorenal_Preprint.pdf)
- 300-DPI Figures: [figures/](figures/)
- Tracked CSV Tables: `etar_genetics_trials_summary.csv`, `etar_human_variants.csv`, `geo_etar_cohort_audit.csv`, `geo_etar_expression_results.csv`, `fda_etar_label_comparison.csv`, `faers_etar_cohort_audit.csv`, `faers_etar_results.csv`, `faers_etar_combo_benchmark.csv`, `faers_etar_multivariable_audit.csv`, `faers_etar_durations.csv`, `pdb_etar_sasa_summary.csv`, `pdb_etar_atom_sasa.csv`, `pdb_etar_pocket_contacts.csv`, `pdb_etar_variants_distance.csv`, `etar_analog_candidates.csv`
