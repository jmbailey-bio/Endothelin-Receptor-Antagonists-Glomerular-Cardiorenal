"""Pillar 1: Endothelin & Glomerular Target Genetics, 2026 Clinical Trials,
Allele-Specific Human Mendelian Variants, and Zero-Overlap Human IgAN/FSGS
Glomerular, Tubulointerstitial, and PAH Lung Transcriptomics Atlas.

Live-fetches and analyzes:
1. Fully paginated Open Targets Platform v4 GraphQL API (asserting fetched == total count
   for every target; absent associations strictly NaN) across 12 endothelin/glomerular/
   vasoactive/hepatotoxicity targets (EDNRA, EDNRB, EDN1, ECE1, AGTR1, ACE, ACE2, NPHS1,
   NPHS2, SLC5A2, NR3C2, ABCB11 [BSEP]) across seven verified MONDO disease IDs:
   IgA glomerulonephritis (MONDO_0005342), focal segmental glomerulosclerosis (MONDO_0100313),
   chronic kidney disease (MONDO_0005300), pulmonary arterial hypertension (MONDO_0015924),
   hypertensive disorder (MONDO_0005044), drug-induced liver injury (MONDO_0005359), and
   cholestasis (MONDO_0001751), plus gnomAD pLI/LOEUF and small-molecule tractability.
2. Live ClinicalTrials.gov API v2 synthesis of 20 pivotal glomerular, CKD, PAH, and
   hypertension trials across sparsentan, atrasentan, zibotentan/dapagliflozin, macitentan,
   ambrisentan, bosentan, and aprocitentan, strictly separating ACTUAL vs. ESTIMATED
   enrollment and distinguishing screened/enrichment vs. randomized counts (e.g., SONAR, PROTECT).
3. Allele-specific curation of 20 canonical human coding variants across EDNRA (P25101, 427 aa,
   MFDA Y129F/E303K + TM/ECL2 ClinVar missense), EDNRB (P24530, 442 aa, WS4A/HSCR2 including
   TM2 polar-anchor K161M, W276C, A183G, R319W, H150P, A144V), and AGTR1 (P30556, 359 aa,
   RTD/EHT including ECL2 polar-anchor R167Q, T282M, R140H, R126*, L195P, C289W), verified live
   against UniProt, MyVariant.info (hg38), ClinVar, REVEL, CADD, and gnomAD, with embedded
   multiallelic unit tests (EDNRA rs786205230 Y129F vs. Y129C; AGTR1 rs397514687 R126* vs. R126G).
4. Four strictly non-overlapping, multi-continental human IgAN & FSGS kidney cohorts
   (zero GSM overlap asserted across ALL 7 cohorts; zero shared ERCB donors in meta-analysis):
   - GSE93798 (Gothenburg, Sweden / Univ. of Michigan; PMID 28646076; Affymetrix GPL22945 Glomeruli;
     20 IgAN vs. 22 Controls in deposited GEO matrix; 19 vs. 22 in paper text)
   - GSE104948 (ERCB Europe; Affymetrix GPL22945 Glomeruli; 16 FSGS/FSGS-MCD vs. 18 Living Donors;
     + 10 pure FSGS sensitivity)
   - GSE141295 (Seoul National Univ., Korea; Bulk RNA-seq GRCh38.p13 Glomeruli; 14 IgAN vs. 10 Controls)
   - GSE116626 (Univ. of Bari, Italy; Illumina GPL14951 FFPE Biopsy; 52 IgAN vs. 7 Living Donors)
   Reporting BOTH raw log2FC (DL + HKSJ q* >= 1) AND scale-invariant Hedges' g (DL + HKSJ q* >= 1)
   for the 4-cohort primary IgAN/FSGS meta-analysis and 3-cohort strict microdissected glomeruli
   sensitivity, PLUS three orthogonal comparators NEVER pooled into the primary meta-analysis:
   - GSE104954 (ERCB Europe; GPL22945 Tubulointerstitium; paired-biobank compartment sensitivity)
   - GSE175759 (Seoul National Univ.; Bulk RNA-seq GRCh38.p13 Tubulointerstitium; 46 IgAN/FSGS
     [43 IgAN + 3 FSGS, down from 49 pre-exclusion] vs. 22 Controls = n = 68)
   - GSE117261 (PHBI USA; Affymetrix GPL6244 Human PAH Lung; 58 PAH vs. 25 Failed Donors).

Tracked CSV outputs:
- etar_genetics_trials_summary.csv
- etar_human_variants.csv
- geo_etar_cohort_audit.csv
- geo_etar_expression_results.csv
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
GEO_DIR = CACHE_DIR / "geo"
VAR_DIR = CACHE_DIR / "variants"
GEO_DIR.mkdir(parents=True, exist_ok=True)
VAR_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ETARGlomerularAtlas/1.0 (academic)"})

# 18-gene glomerular / endothelin / RAAS / podocyte / fibrosis / injury panel
GENE_PANEL: list[tuple[str, int, str]] = [
    ("EDNRA", 1909, "Endothelin_Axis"),
    ("EDNRB", 1910, "Endothelin_Axis"),
    ("EDN1", 1906, "Endothelin_Axis"),
    ("ECE1", 1889, "Endothelin_Axis"),
    ("AGTR1", 185, "RAAS_Vasoactive"),
    ("ACE", 1636, "RAAS_Vasoactive"),
    ("NPHS1", 4868, "Podocyte_Slit_Diaphragm"),
    ("NPHS2", 7827, "Podocyte_Slit_Diaphragm"),
    ("PODXL", 5420, "Podocyte_Slit_Diaphragm"),
    ("WT1", 7490, "Podocyte_Slit_Diaphragm"),
    ("SLC5A2", 6524, "SGLT2_Cotransporter"),
    ("COL1A1", 1277, "ECM_Fibrosis"),
    ("COL3A1", 1281, "ECM_Fibrosis"),
    ("FN1", 2335, "ECM_Fibrosis"),
    ("TIMP1", 7076, "ECM_Fibrosis"),
    ("TGFB1", 7040, "Profibrotic_Inflammation"),
    ("CCL2", 6347, "Profibrotic_Inflammation"),
    ("HAVCR1", 26762, "Tubular_Injury"),
]
PANEL_SYMBOLS = [g[0] for g in GENE_PANEL]
SYMBOL_TO_ENTREZ = {g[0]: g[1] for g in GENE_PANEL}
ENTREZ_TO_SYMBOL = {g[1]: g[0] for g in GENE_PANEL}
SYMBOL_TO_GROUP = {g[0]: g[2] for g in GENE_PANEL}

# 12 Open Targets endothelin / glomerular / vasoactive / BSEP hepatotoxicity targets
OT_TARGETS: list[tuple[str, str, str]] = [
    ("EDNRA", "ENSG00000151617", "Endothelin Receptor Type A (Primary Glomerular/PAH Target)"),
    ("EDNRB", "ENSG00000136160", "Endothelin Receptor Type B (Clearance/Vasodilatory Subtype)"),
    ("EDN1", "ENSG00000078401", "Endothelin-1 (Endogenous Vasoconstrictor Peptide)"),
    ("ECE1", "ENSG00000117298", "Endothelin Converting Enzyme 1"),
    ("AGTR1", "ENSG00000144891", "Angiotensin II Type 1 Receptor (Sparsentan Co-Target)"),
    ("ACE", "ENSG00000159640", "Angiotensin Converting Enzyme (Upstream RAAS)"),
    ("ACE2", "ENSG00000130234", "Angiotensin Converting Enzyme 2 (Counter-Regulatory RAAS)"),
    ("NPHS1", "ENSG00000161270", "Nephrin (Podocyte Slit-Diaphragm Integrity)"),
    ("NPHS2", "ENSG00000116218", "Podocin (Podocyte Slit-Diaphragm Integrity)"),
    ("SLC5A2", "ENSG00000140675", "SGLT2 (Cardiorenal Co-Therapy Target)"),
    ("NR3C2", "ENSG00000151623", "Mineralocorticoid Receptor (Cardiorenal Comparator)"),
    ("ABCB11", "ENSG00000073734", "Bile Salt Export Pump / BSEP (Bosentan Cholestatic DILI Off-Target)"),
]

OT_DISEASES: dict[str, tuple[str, str]] = {
    "IgAN": ("MONDO_0005342", "IgA glomerulonephritis"),
    "FSGS": ("MONDO_0100313", "focal segmental glomerulosclerosis"),
    "CKD": ("MONDO_0005300", "chronic kidney disease"),
    "PAH": ("MONDO_0015924", "pulmonary arterial hypertension"),
    "HTN": ("MONDO_0005044", "hypertensive disorder"),
    "DILI": ("MONDO_0005359", "drug-induced liver injury"),
    "CHOL": ("MONDO_0001751", "cholestasis"),
}

# 20 pivotal clinical trials across glomerular (IgAN/FSGS/CKD), PAH, and hypertension ERAs
TRIAL_SPEC: list[tuple[str, str, str, str, str]] = [
    ("NCT03762850", "PROTECT", "Sparsentan", "Dual ETAR/AT1R", "406 randomized; 404 treated (1:1 vs irbesartan) in primary IgAN"),
    ("NCT03493685", "DUPLEX", "Sparsentan", "Dual ETAR/AT1R", "371 randomized in FSGS (basis of Apr 2026 FDA FSGS approval)"),
    ("NCT01613118", "DUET", "Sparsentan", "Dual ETAR/AT1R", "109 randomized Phase 2 FSGS dose-finding study"),
    ("NCT04663204", "SPARTAN", "Sparsentan", "Dual ETAR/AT1R", "First-line IgAN single-arm study (PMID 42999669, Dec 2026)"),
    ("NCT05856760", "SPARTACUS", "Sparsentan + SGLT2i", "Dual ETAR/AT1R + SGLT2i", "48 actual enrolled assessing sparsentan + stable SGLT2i in IgAN"),
    ("NCT05003986", "EPPIK", "Sparsentan", "Dual ETAR/AT1R", "Pediatric proteinuric glomerular diseases (Alport, FSGS, IgAN, MCD)"),
    ("NCT04573478", "ALIGN", "Atrasentan", "Selective ETAR", "404 actual enrolled (340 main + 64 SGLT2i stratum; Lancet 2026 PMID 42242268; distinct from ASSIST NCT05834738 PMID 41904616)"),
    ("NCT04573920", "AFFINITY", "Atrasentan", "Selective ETAR", "103 actual enrolled across IgAN, FSGS, Alport, and DKD baskets"),
    ("NCT01858532", "SONAR", "Atrasentan", "Selective ETAR", "5,107 CT.gov actual (5,117 enrichment-enrolled in Lancet 2019; 2,648 responders randomized double-blind)"),
    ("NCT04724837", "ZENITH-CKD", "Zibotentan + Dapagliflozin", "Selective ETAR + SGLT2i", "542 CT.gov actual (Parts A+B; 449 randomized / 447 treated in Part B primary analysis)"),
    ("NCT06087835", "ZENITH-High-Proteinuria", "Zibotentan + Dapagliflozin", "Selective ETAR + SGLT2i", "1,835 CT.gov actual (1,833 randomized/treated in baseline report; PMID 42550497)"),
    ("NCT00660179", "SERAPHIN", "Macitentan", "Dual ETAR/ETBR", "742 randomized event-driven morbidity/mortality trial in PAH"),
    ("NCT04273945", "UNISUS", "Macitentan (75 mg vs 10 mg)", "Dual ETAR/ETBR", "935 actual enrolled high-dose macitentan outcomes trial in PAH"),
    ("NCT03904693", "A DUE", "Macitentan/Tadalafil FDC", "Dual ETAR/ETBR + PDE5i", "187 randomized pivotal trial of OPSYNVI FDC in PAH"),
    ("NCT00423748", "ARIES-1", "Ambrisentan", "Selective ETAR", "Pivotal Phase 3 PAH trial (5 mg / 10 mg vs placebo; CT.gov 186)"),
    ("NCT00423202", "ARIES-2", "Ambrisentan", "Selective ETAR", "Pivotal Phase 3 PAH trial (2.5 mg / 5 mg vs placebo; CT.gov 186)"),
    ("NCT01178073", "AMBITION", "Ambrisentan + Tadalafil", "Selective ETAR + PDE5i", "610 enrolled (500 primary analysis set) upfront combination in PAH"),
    ("NCT00091715", "EARLY", "Bosentan", "Dual ETAR/ETBR", "185 randomized WHO FC II PAH trial (BREATHE-1 pre-CT.gov PMID 11907289)"),
    ("NCT00303459", "COMPASS-2", "Bosentan + Sildenafil", "Dual ETAR/ETBR + PDE5i", "334 randomized event-driven bosentan add-on to sildenafil in PAH"),
    ("NCT03541174", "PRECISION", "Aprocitentan", "Dual ETAR/ETBR", "730 randomized resistant hypertension trial (active macitentan metabolite)"),
]


def download_cached(url: str, dest: Path, min_bytes: int = 200) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    for attempt in range(4):
        try:
            r = SESSION.get(url, timeout=180, allow_redirects=True)
            r.raise_for_status()
            if len(r.content) < min_bytes:
                raise RuntimeError(f"Small response ({len(r.content)} B) from {url}")
            dest.write_bytes(r.content)
            time.sleep(0.25)
            return dest
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return dest


# ---------------------------------------------------------------------------
# 1. Open Targets Platform v4 (Fully Paginated) + ClinicalTrials.gov API v2
# ---------------------------------------------------------------------------
def fetch_opentargets_and_trials() -> pd.DataFrame:
    ot_url = "https://api.platform.opentargets.org/api/v4/graphql"
    query_meta = """
    query TargetSummary($ensemblId: String!) {
      target(ensemblId: $ensemblId) {
        id
        approvedSymbol
        approvedName
        geneticConstraint {
          constraintType
          exp
          obs
          oe
          oeUpper
          score
        }
        tractability {
          label
          modality
          value
        }
        drugAndClinicalCandidates {
          count
        }
      }
    }
    """
    query_assoc_page = """
    query TargetAssocPage($ensemblId: String!, $idx: Int!, $sz: Int!) {
      target(ensemblId: $ensemblId) {
        associatedDiseases(page: {index: $idx, size: $sz}) {
          count
          rows {
            score
            disease { id name }
            datatypeScores { id score }
          }
        }
      }
    }
    """

    rows: list[dict[str, Any]] = []
    for sym, ens, role_lbl in OT_TARGETS:
        cache_f = CACHE_DIR / f"ot_{sym}_{ens}.json"
        if cache_f.exists():
            cached = json.loads(cache_f.read_text(encoding="utf-8"))
            t = cached["target"]
            assoc = cached["assoc"]
            total_assoc = cached["total_assoc"]
        else:
            r = SESSION.post(ot_url, json={"query": query_meta, "variables": {"ensemblId": ens}}, timeout=45)
            r.raise_for_status()
            payload = r.json()
            if "errors" in payload and not payload.get("data"):
                raise RuntimeError(f"Open Targets error for {sym}: {payload['errors']}")
            t = payload["data"]["target"]

            assoc = []
            idx = 0
            page_sz = 500
            total_assoc = None
            while True:
                rp = SESSION.post(
                    ot_url,
                    json={"query": query_assoc_page, "variables": {"ensemblId": ens, "idx": idx, "sz": page_sz}},
                    timeout=45,
                )
                rp.raise_for_status()
                pp = rp.json()
                ad = pp["data"]["target"]["associatedDiseases"]
                total_assoc = int(ad["count"])
                page_rows = ad["rows"]
                assoc.extend(page_rows)
                if len(page_rows) < page_sz or len(assoc) >= total_assoc:
                    break
                idx += 1
            assert len(assoc) == total_assoc, f"Pagination incomplete for {sym}: {len(assoc)} != {total_assoc}"
            cache_f.write_text(json.dumps({"target": t, "assoc": assoc, "total_assoc": total_assoc}), encoding="utf-8")
            time.sleep(0.15)

        assert len(assoc) == total_assoc, f"Cached pagination incomplete for {sym}: {len(assoc)} != {total_assoc}"
        # Cleanly deduplicate any Open Targets page-boundary duplicates by highest overall score while verifying 0 focal cells lost
        by_dis: dict[str, dict[str, Any]] = {}
        for row in assoc:
            did = row["disease"]["id"]
            if did not in by_dis or float(row["score"]) > float(by_dis[did]["score"]):
                by_dis[did] = row
        # Verify zero focal MONDO disease associations lost vs raw assoc list
        focal_ids = {did for did, _ in OT_DISEASES.values()}
        raw_focal_hit = {row["disease"]["id"] for row in assoc if row["disease"]["id"] in focal_ids}
        dedup_focal_hit = {did for did in by_dis if did in focal_ids}
        assert raw_focal_hit == dedup_focal_hit, f"Focal disease lost during deduplication for {sym}"

        # gnomAD constraint
        lof_c = next((c for c in (t.get("geneticConstraint") or []) if c.get("constraintType") == "lof"), {})
        pli = lof_c.get("score")
        loeuf = lof_c.get("oeUpper")

        # Small-molecule tractability flags
        sm_tract = [x["label"] for x in (t.get("tractability") or []) if x.get("modality") == "SM" and x.get("value")]
        n_drugs = (t.get("drugAndClinicalCandidates") or {}).get("count", 0)

        rec: dict[str, Any] = {
            "record_type": "OPENTARGETS_TARGET",
            "id": ens,
            "name_or_acronym": sym,
            "role_or_intervention": role_lbl,
            "drug_class_or_modality": "; ".join(sm_tract) if sm_tract else "None_SM_Flags",
            "total_associated_diseases": total_assoc,
            "gnomad_pLI": round(float(pli), 4) if pli is not None else np.nan,
            "gnomad_LOEUF": round(float(loeuf), 4) if loeuf is not None else np.nan,
            "clinical_drug_count": int(n_drugs) if n_drugs is not None else 0,
            "trial_phase": "",
            "trial_status": "",
            "enrollment_count": np.nan,
            "enrollment_type": "",
            "primary_completion_date": "",
            "enrollment_scope_note": "",
        }
        for tag, (did, _) in OT_DISEASES.items():
            row = by_dis.get(did)
            if row is not None:
                rec[f"ot_{tag}_overall"] = round(float(row["score"]), 4)
                dt_map = {d["id"]: float(d["score"]) for d in (row.get("datatypeScores") or [])}
                rec[f"ot_{tag}_genetic"] = round(dt_map["genetic_association"], 4) if "genetic_association" in dt_map else np.nan
            else:
                rec[f"ot_{tag}_overall"] = np.nan
                rec[f"ot_{tag}_genetic"] = np.nan
        rows.append(rec)

    # Fetch 20 pivotal trials from ClinicalTrials.gov API v2
    for nct, acr, interv, dcls, scope_note in TRIAL_SPEC:
        cf = CACHE_DIR / f"ct_{nct}.json"
        if cf.exists():
            st = json.loads(cf.read_text(encoding="utf-8"))
        else:
            r = SESSION.get(f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=30)
            r.raise_for_status()
            st = r.json()
            cf.write_text(json.dumps(st), encoding="utf-8")
            time.sleep(0.12)
        ps = st["protocolSection"]
        dm = ps.get("designModule", {})
        stm = ps.get("statusModule", {})
        enr = dm.get("enrollmentInfo", {}) or {}
        phases = "/".join(dm.get("phases") or ["NA"])
        pcd = (stm.get("primaryCompletionDateStruct") or {}).get("date", "")
        enr_type = enr.get("type", "UNSPECIFIED_LEGACY")
        rec = {
            "record_type": "CLINICAL_TRIAL",
            "id": nct,
            "name_or_acronym": acr,
            "role_or_intervention": interv,
            "drug_class_or_modality": dcls,
            "total_associated_diseases": np.nan,
            "gnomad_pLI": np.nan,
            "gnomad_LOEUF": np.nan,
            "clinical_drug_count": np.nan,
            "trial_phase": phases,
            "trial_status": stm.get("overallStatus", ""),
            "enrollment_count": int(enr["count"]) if enr.get("count") is not None else np.nan,
            "enrollment_type": enr_type,
            "primary_completion_date": pcd,
            "enrollment_scope_note": scope_note,
        }
        for tag in OT_DISEASES:
            rec[f"ot_{tag}_overall"] = np.nan
            rec[f"ot_{tag}_genetic"] = np.nan
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "etar_genetics_trials_summary.csv", index=False)
    ot_sum = int(df.loc[df["record_type"] == "OPENTARGETS_TARGET", "total_associated_diseases"].sum())
    ct_sum = int(df.loc[df["record_type"] == "CLINICAL_TRIAL", "enrollment_count"].sum())
    assert ot_sum == 23101, f"Unexpected Open Targets total pairs: {ot_sum}"
    assert ct_sum == 13111, f"Unexpected ClinicalTrials.gov total enrollment: {ct_sum}"
    print(f"[PASS] Saved etar_genetics_trials_summary.csv ({len(df)} rows: {len(OT_TARGETS)} OT targets [{ot_sum:,} pairs] + {len(TRIAL_SPEC)} CT.gov trials [{ct_sum:,} participants])")
    return df


# ---------------------------------------------------------------------------
# 2. Allele-Specific Human Mendelian Coding Variants (UniProt + MyVariant hg38)
# ---------------------------------------------------------------------------
# (gene, uniprot_acc, ref_aa, pos_canonical, alt_aa, hg38_id, rsid, domain_region, clinical_phenotype, curation_source)
CURATED_VARIANTS: list[tuple[str, str, str, int, str, str, str, str, str, str]] = [
    # EDNRA (P25101, 427 aa) — 7 variants (2 Pathogenic MFDA GOF + 5 ClinVar missense incl. Y129C multiallelic partner)
    ("EDNRA", "P25101", "Y", 129, "F", "chr4:g.147486067A>T", "rs786205230", "TM2_Orthosteric_Pocket", "Mandibulofacial dysostosis with alopecia (MFDA; gain-of-function)", "UniProt+ClinVar"),
    ("EDNRA", "P25101", "Y", 129, "C", "chr4:g.147486067A>G", "rs786205230", "TM2_Orthosteric_Pocket", "ClinVar VUS (multiallelic partner of Y129F at Tyr129)", "ClinVar"),
    ("EDNRA", "P25101", "E", 303, "K", "chr4:g.147539823G>A", "rs876657388", "TM6_Activation_Region", "Mandibulofacial dysostosis with alopecia (MFDA; gain-of-function)", "UniProt+ClinVar"),
    ("EDNRA", "P25101", "R", 301, "C", "chr4:g.147539817C>T", "", "TM6_Activation_Region", "Inborn genetic disease (ClinVar VUS; high REVEL)", "ClinVar"),
    ("EDNRA", "P25101", "S", 168, "L", "chr4:g.147519933C>T", "rs1224900173", "TM3_Pocket_Flank", "Inborn genetic disease (ClinVar VUS)", "ClinVar"),
    ("EDNRA", "P25101", "F", 247, "L", "chr4:g.147532696T>C", "", "ECL2_TM5_Boundary", "ClinVar VUS near ECL2/TM5", "ClinVar"),
    ("EDNRA", "P25101", "R", 103, "M", "chr4:g.147485989G>T", "rs367891598", "TM1_Helix", "ClinVar VUS (TM1)", "ClinVar"),
    # EDNRB (P24530, 442 aa canonical) — 7 variants (WS4A / HSCR2 including TM2 polar-anchor K161M!)
    ("EDNRB", "P24530", "K", 161, "M", "chr13:g.77918092T>A", "", "TM2_Polar_Anchor", "WS4A/HSCR spectrum (Likely pathogenic at conserved Lys161 anchor)", "ClinVar"),
    ("EDNRB", "P24530", "H", 150, "P", "chr13:g.77918125T>G", "", "TM2_Pocket_Wall", "WS4A/HSCR spectrum (Pathogenic TM2 proline breaker)", "ClinVar"),
    ("EDNRB", "P24530", "A", 144, "V", "chr13:g.77918143G>A", "rs1879905079", "TM2_Helix", "Waardenburg syndrome type 4A (WS4A; Likely pathogenic)", "ClinVar"),
    ("EDNRB", "P24530", "A", 144, "S", "chr13:g.77918144C>A", "", "TM2_Helix", "Waardenburg syndrome type 4A (WS4A; Likely pathogenic)", "ClinVar"),
    ("EDNRB", "P24530", "A", 183, "G", "chr13:g.77903543G>C", "rs104894388", "TM3_Core", "Waardenburg syndrome type 4A (WS4A; Pathogenic)", "UniProt+ClinVar"),
    ("EDNRB", "P24530", "W", 276, "C", "chr13:g.77901181C>A", "rs104894387", "TM5_Core", "Hirschsprung disease type 2 (HSCR2; Mennonite founder)", "UniProt+ClinVar"),
    ("EDNRB", "P24530", "R", 319, "W", "chr13:g.77900651G>A", "rs200363611", "ICL3_GProtein_Interface", "Hirschsprung disease type 2 (HSCR2; high REVEL)", "UniProt+ClinVar"),
    # AGTR1 (P30556, 359 aa) — 6 variants (RTD / EHT including ECL2 polar-anchor R167Q!)
    ("AGTR1", "P30556", "R", 167, "Q", "chr3:g.148741535G>A", "rs200184769", "ECL2_TM4_Polar_Anchor", "Renal tubular dysgenesis (ClinVar VUS at canonical Arg167 anchor)", "ClinVar"),
    ("AGTR1", "P30556", "T", 282, "M", "chr3:g.148741880C>T", "rs104893677", "TM7_Pocket_Wall", "Renal tubular dysgenesis (RTD; Pathogenic)", "UniProt+ClinVar"),
    ("AGTR1", "P30556", "R", 140, "H", "chr3:g.148741454G>A", "rs570056677", "ICL2_GProtein_Loop", "Essential hypertension, genetic (Pathogenic)", "ClinVar"),
    ("AGTR1", "P30556", "R", 126, "*", "chr3:g.148741411C>T", "rs397514687", "TM3_DRY_Motif", "Renal tubular dysgenesis (RTD; Pathogenic nonsense)", "ClinVar"),
    ("AGTR1", "P30556", "L", 195, "P", "chr3:g.148741619T>C", "", "TM5_Pocket_Wall", "ClinVar VUS in TM5 orthosteric wall", "ClinVar"),
    ("AGTR1", "P30556", "C", 289, "W", "chr3:g.148741902T>G", "rs1064533", "TM7_Helix", "dbSNP coding missense variant (TM7)", "UniProt+dbSNP"),
]


def _first_scalar(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, list):
        nums = [float(x) for x in val if x is not None]
        return float(np.nanmedian(nums)) if nums else None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def extract_allele_specific_myvariant(hits: list[dict[str, Any]], expected_hg38_id: str) -> dict[str, Any]:
    """Strictly select the exact allele matching expected_hg38_id from multiallelic MyVariant responses."""
    for h in hits:
        if str(h.get("_id", "")).strip() == expected_hg38_id:
            return h
    raise KeyError(f"Expected allele {expected_hg38_id} not found in MyVariant hits {[h.get('_id') for h in hits]}")


def run_multiallelic_unit_tests() -> None:
    """Embedded allele-specific unit tests on real multiallelic loci (EDNRA rs786205230 & AGTR1 rs397514687)."""
    synth_ednra = [
        {"_id": "chr4:g.147486067A>G", "clinvar": {"variant_id": 3337069}, "dbnsfp": {"revel": {"score": [0.604]}}},
        {"_id": "chr4:g.147486067A>T", "clinvar": {"variant_id": 190323}, "dbnsfp": {"revel": {"score": [0.744]}}},
    ]
    h_y129f = extract_allele_specific_myvariant(synth_ednra, "chr4:g.147486067A>T")
    h_y129c = extract_allele_specific_myvariant(synth_ednra, "chr4:g.147486067A>G")
    assert h_y129f["clinvar"]["variant_id"] == 190323 and _first_scalar(h_y129f["dbnsfp"]["revel"]["score"]) == 0.744
    assert h_y129c["clinvar"]["variant_id"] == 3337069 and _first_scalar(h_y129c["dbnsfp"]["revel"]["score"]) == 0.604

    synth_agtr1 = [
        {"_id": "chr3:g.148741411C>G", "dbnsfp": {"revel": {"score": [0.97]}}},
        {"_id": "chr3:g.148741411C>T", "clinvar": {"variant_id": 50207}},
    ]
    h_r126x = extract_allele_specific_myvariant(synth_agtr1, "chr3:g.148741411C>T")
    h_r126g = extract_allele_specific_myvariant(synth_agtr1, "chr3:g.148741411C>G")
    assert h_r126x["clinvar"]["variant_id"] == 50207
    assert _first_scalar(h_r126g["dbnsfp"]["revel"]["score"]) == 0.97
    print("[PASS] Multiallelic unit tests passed (EDNRA rs786205230 Y129F vs Y129C; AGTR1 rs397514687 R126* vs R126G)")


def fetch_and_verify_variants() -> pd.DataFrame:
    run_multiallelic_unit_tests()

    # Load canonical UniProt sequences and verify every curated reference residue
    uniprot_seqs: dict[str, str] = {}
    for acc in ("P25101", "P24530", "P30556"):
        cf = VAR_DIR / f"uniprot_{acc}.json"
        if cf.exists():
            u = json.loads(cf.read_text(encoding="utf-8"))
        else:
            r = SESSION.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=30)
            r.raise_for_status()
            u = r.json()
            cf.write_text(json.dumps(u), encoding="utf-8")
            time.sleep(0.15)
        uniprot_seqs[acc] = u["sequence"]["value"]

    assert len(uniprot_seqs["P25101"]) == 427
    assert len(uniprot_seqs["P24530"]) == 442
    assert len(uniprot_seqs["P30556"]) == 359

    # Batch-fetch exact hg38 alleles from MyVariant.info
    mv_cache = VAR_DIR / "myvariant_etar_hg38.json"
    hg38_ids = [v[5] for v in CURATED_VARIANTS]
    if mv_cache.exists():
        mv_map = json.loads(mv_cache.read_text(encoding="utf-8"))
    else:
        r = SESSION.post(
            "https://myvariant.info/v1/variant",
            params={
                "assembly": "hg38",
                "fields": "clinvar.variant_id,clinvar.rcv.clinical_significance,clinvar.rcv.conditions.name,dbsnp.rsid,dbnsfp.aa,dbnsfp.revel.score,cadd.phred,dbnsfp.cadd.phred,gnomad_exome.af.af,gnomad_genome.af.af",
            },
            json={"ids": hg38_ids},
            timeout=30,
        )
        r.raise_for_status()
        payload = r.json()
        mv_map = {}
        for rec in payload:
            if not rec.get("notfound") and rec.get("_id"):
                mv_map[rec["_id"]] = rec
        mv_cache.write_text(json.dumps(mv_map, indent=2), encoding="utf-8")

    out_rows: list[dict[str, Any]] = []
    for gene, acc, ref_aa, pos, alt_aa, hg38_id, rsid_cur, region, pheno, src in CURATED_VARIANTS:
        seq = uniprot_seqs[acc]
        actual_ref = seq[pos - 1]
        assert actual_ref == ref_aa, f"UniProt mismatch for {gene} {acc} pos {pos}: expected {ref_aa}, got {actual_ref}"

        rec = mv_map.get(hg38_id)
        assert rec is not None, f"MyVariant hg38 lookup failed for {gene} {ref_aa}{pos}{alt_aa} ({hg38_id})"
        hit = extract_allele_specific_myvariant([rec], hg38_id)

        cv = hit.get("clinvar") or {}
        cv_id = str(cv.get("variant_id", "")) if cv.get("variant_id") is not None else ""
        rcv = cv.get("rcv") or {}
        if isinstance(rcv, list):
            sigs = [str(x.get("clinical_significance", "")) for x in rcv if x.get("clinical_significance")]
            cv_sig = "; ".join(dict.fromkeys(sigs))
        else:
            cv_sig = str(rcv.get("clinical_significance", ""))

        rsid_mv = (hit.get("dbsnp") or {}).get("rsid", "") or rsid_cur
        revel = _first_scalar(((hit.get("dbnsfp") or {}).get("revel") or {}).get("score"))
        cadd = _first_scalar((hit.get("cadd") or {}).get("phred"))
        if cadd is None:
            cadd = _first_scalar(((hit.get("dbnsfp") or {}).get("cadd") or {}).get("phred"))
        g_ex = _first_scalar(((hit.get("gnomad_exome") or {}).get("af") or {}).get("af"))
        g_gn = _first_scalar(((hit.get("gnomad_genome") or {}).get("af") or {}).get("af"))
        gnomad_af = g_ex if g_ex is not None else g_gn

        out_rows.append({
            "gene": gene,
            "uniprot_acc": acc,
            "variant_label": f"{ref_aa}{pos}{alt_aa}",
            "ref_aa": ref_aa,
            "canonical_pos": pos,
            "alt_aa": alt_aa,
            "hg38_hgvs": hg38_id,
            "rsid": rsid_mv,
            "clinvar_id": cv_id,
            "clinvar_significance": cv_sig if cv_sig else "Not_in_ClinVar",
            "revel_score": round(revel, 4) if revel is not None else np.nan,
            "cadd_phred": round(cadd, 2) if cadd is not None else np.nan,
            "gnomad_af": gnomad_af if gnomad_af is not None else np.nan,
            "structural_region": region,
            "clinical_phenotype": pheno,
            "curation_source": src,
            "uniprot_ref_verified": True,
        })

    vdf = pd.DataFrame(out_rows)
    vdf.to_csv(BASE_DIR / "etar_human_variants.csv", index=False)
    print(f"[PASS] Saved etar_human_variants.csv ({len(vdf)} variants across EDNRA/EDNRB/AGTR1, 100% UniProt+MyVariant hg38 verified)")
    return vdf


# ---------------------------------------------------------------------------
# 3. Zero-Overlap Human IgAN/FSGS Glomerular, Tubulointerstitial & PAH Lung GEO
# ---------------------------------------------------------------------------
def parse_series_matrix(gz_path: Path) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Parse GEO series_matrix.txt.gz into sample metadata dictionary and numeric expression DataFrame."""
    meta: dict[str, list[str]] = {}
    char_rows: list[list[str]] = []
    table_lines: list[str] = []
    in_table = False

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                table_lines.append(line)
            elif line.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip('"') for x in line.split("\t")[1:]])
            elif line.startswith("!Sample_"):
                parts = line.split("\t")
                key = parts[0]
                meta[key] = [x.strip('"') for x in parts[1:]]

    meta["__chars__"] = char_rows  # type: ignore[assignment]
    if table_lines:
        df = pd.read_csv(io.StringIO("\n".join(table_lines)), sep="\t", index_col=0, low_memory=False)
        df.index = df.index.astype(str).str.strip('"')
        df.columns = [str(c).strip('"') for c in df.columns]
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    else:
        df = pd.DataFrame()
    return meta, df


def fetch_gpl_probe_map(gpl: str) -> dict[str, str]:
    """Fetch official NCBI GEO platform annotation table and map probe ID -> exact panel gene symbol."""
    panel_set = set(PANEL_SYMBOLS)
    cf = GEO_DIR / f"{gpl}_panel_map.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))

    # Download GEO GPL full table via GEO query ACC endpoint
    raw_p = GEO_DIR / f"{gpl}_annot.txt"
    if not raw_p.exists() or raw_p.stat().st_size < 10_000:
        url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=data"
        download_cached(url, raw_p, min_bytes=5000)

    lines = raw_p.read_text(encoding="utf-8", errors="replace").splitlines()
    start_idx = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
    end_idx = next(i for i in range(start_idx, len(lines)) if lines[i].startswith("!platform_table_end"))
    header = lines[start_idx].split("\t")
    h_low = [h.strip().lower() for h in header]

    probe_to_sym: dict[str, str] = {}
    if gpl == "GPL14951":
        sym_col = h_low.index("symbol") if "symbol" in h_low else h_low.index("ilmn_gene")
        for ln in lines[start_idx + 1 : end_idx]:
            parts = ln.split("\t")
            if len(parts) <= sym_col:
                continue
            pid = parts[0].strip()
            sym = parts[sym_col].strip().upper()
            if sym in panel_set:
                probe_to_sym[pid] = sym
    elif gpl == "GPL6244":
        ga_col = h_low.index("gene_assignment")
        for ln in lines[start_idx + 1 : end_idx]:
            parts = ln.split("\t")
            if len(parts) <= ga_col:
                continue
            pid = parts[0].strip()
            ga = parts[ga_col]
            if not ga or ga == "---":
                continue
            # Entries formatted as "NM_... // SYMBOL // desc // ... /// ..."
            found_syms = set()
            for entry in ga.split("///"):
                toks = [x.strip() for x in entry.split("//")]
                if len(toks) >= 2 and toks[1].upper() in panel_set:
                    found_syms.add(toks[1].upper())
            if len(found_syms) == 1:
                probe_to_sym[pid] = next(iter(found_syms))
    else:
        raise ValueError(f"Unsupported GPL: {gpl}")

    cf.write_text(json.dumps(probe_to_sym, indent=2), encoding="utf-8")
    return probe_to_sym


def collapse_probes_to_genes(expr_df: pd.DataFrame, probe_to_sym: dict[str, str], sample_cols: list[str]) -> pd.DataFrame:
    """Collapse multiple probes per gene by selecting the probe with highest mean expression across focal samples."""
    sub = expr_df.loc[expr_df.index.isin(probe_to_sym.keys()), sample_cols].copy()
    sub["__sym__"] = [probe_to_sym[idx] for idx in sub.index]
    sub["__mean__"] = sub[sample_cols].mean(axis=1, skipna=True)
    sub = sub.sort_values("__mean__", ascending=False).drop_duplicates(subset=["__sym__"], keep="first")
    sub = sub.set_index("__sym__")[sample_cols]
    return sub


def ensure_log2_scale(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Ensure microarray matrix is on log2 scale (log2-transforming only if unlogged linear intensities > 50)."""
    vals = df.to_numpy(dtype=float)
    q99 = float(np.nanpercentile(vals, 99))
    vmin = float(np.nanmin(vals))
    vmed = float(np.nanmedian(vals))
    if q99 > 50.0:
        shift = (1.0 - vmin) if vmin <= 0 else 0.0
        return np.log2(df + shift + 1.0), f"log2_transformed(q99_raw={q99:.1f})"
    if vmin < -0.5 and abs(vmed) < 0.25 and q99 < 10.0:
        return df, f"row_centered_log2(q99={q99:.2f})"
    return df, f"native_log2(q99={q99:.2f})"


def load_ncbi_rnaseq_log2cpm(gse: str, sample_cols: list[str]) -> pd.DataFrame:
    """Download official NCBI GEO GRCh38.p13 raw counts and normalize to log2(CPM + 1)."""
    url = f"https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc={gse}&format=file&file={gse}_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    dest = GEO_DIR / f"{gse}_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    download_cached(url, dest, min_bytes=50_000)
    raw = pd.read_csv(dest, sep="\t", index_col=0)
    raw.index = raw.index.astype(int)
    missing_cols = [c for c in sample_cols if c not in raw.columns]
    assert not missing_cols, f"{gse} missing GSM columns in NCBI RNA-seq counts: {missing_cols[:5]}"
    sub = raw[sample_cols].astype(float)
    lib_sizes = sub.sum(axis=0)
    assert (lib_sizes > 100_000).all(), f"Abnormally low library size in {gse}"
    cpm = sub.div(lib_sizes, axis=1) * 1e6
    log2cpm = np.log2(cpm + 1.0)
    keep_ids = [eid for eid in ENTREZ_TO_SYMBOL if eid in log2cpm.index]
    out = log2cpm.loc[keep_ids].copy()
    out.index = [ENTREZ_TO_SYMBOL[eid] for eid in out.index]
    return out


def compute_cohort_de(
    cohort_id: str,
    expr_mat: pd.DataFrame,
    case_gsms: list[str],
    ctrl_gsms: list[str],
    compartment: str,
    disease_scope: str,
) -> list[dict[str, Any]]:
    """Compute Welch two-sample t-test (log2FC, SE, t, p, BH q) and small-sample-corrected Hedges' g + SE."""
    rows: list[dict[str, Any]] = []
    for sym in PANEL_SYMBOLS:
        if sym not in expr_mat.index:
            continue
        x_case = expr_mat.loc[sym, case_gsms].dropna().to_numpy(dtype=float)
        x_ctrl = expr_mat.loc[sym, ctrl_gsms].dropna().to_numpy(dtype=float)
        n1, n0 = len(x_case), len(x_ctrl)
        if n1 < 3 or n0 < 3:
            continue
        m1, m0 = float(np.mean(x_case)), float(np.mean(x_ctrl))
        v1, v0 = float(np.var(x_case, ddof=1)), float(np.var(x_ctrl, ddof=1))
        log2fc = m1 - m0
        se_fc = math.sqrt(v1 / n1 + v0 / n0)
        t_stat, p_val = stats.ttest_ind(x_case, x_ctrl, equal_var=False)

        # Scale-invariant Hedges' g with exact small-sample bias correction J(df)
        df_pool = n1 + n0 - 2
        s_pool = math.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df_pool)
        if s_pool > 0:
            d_cohen = (m1 - m0) / s_pool
            j_corr = 1.0 - (3.0 / (4.0 * df_pool - 1.0))
            hedges_g = d_cohen * j_corr
            var_g = ((n1 + n0) / (n1 * n0) + (hedges_g ** 2) / (2.0 * (n1 + n0)))
            se_g = math.sqrt(var_g)
        else:
            hedges_g, se_g = 0.0, np.nan

        rows.append({
            "cohort_id": cohort_id,
            "compartment": compartment,
            "disease_scope": disease_scope,
            "gene": sym,
            "pathway_group": SYMBOL_TO_GROUP[sym],
            "n_case": n1,
            "n_ctrl": n0,
            "mean_case": round(m1, 4),
            "mean_ctrl": round(m0, 4),
            "log2fc": round(log2fc, 5),
            "se_log2fc": round(se_fc, 5),
            "hedges_g": round(hedges_g, 5),
            "se_hedges_g": round(se_g, 5) if np.isfinite(se_g) else np.nan,
            "t_stat": round(float(t_stat), 4),
            "p_val": float(p_val),
            "q_bh": np.nan,
            # Meta-analysis fields blank on single-cohort rows
            "k_cohorts": 1,
            "log2fc_dl": np.nan, "ci95_dl_lo": np.nan, "ci95_dl_hi": np.nan, "p_dl": np.nan, "q_bh_dl": np.nan,
            "ci95_hksj_lo": np.nan, "ci95_hksj_hi": np.nan, "p_hksj": np.nan, "q_bh_hksj": np.nan,
            "tau2_fc": np.nan, "i2_fc_pct": np.nan,
            "hedges_g_dl": np.nan, "g_ci95_dl_lo": np.nan, "g_ci95_dl_hi": np.nan, "p_g_dl": np.nan, "q_bh_g_dl": np.nan,
            "g_ci95_hksj_lo": np.nan, "g_ci95_hksj_hi": np.nan, "p_g_hksj": np.nan, "q_bh_g_hksj": np.nan,
            "i2_g_pct": np.nan,
        })
    if rows:
        pvals = [r["p_val"] for r in rows]
        qvals = multipletests(pvals, method="fdr_bh")[1]
        for r, q in zip(rows, qvals):
            r["q_bh"] = float(q)
    return rows


def run_dl_hksj(effects: np.ndarray, ses: np.ndarray) -> dict[str, float]:
    """DerSimonian-Laird (DL) + Hartung-Knapp-Sidik-Jonkman (HKSJ with q* >= 1 truncation floor)."""
    k = len(effects)
    assert k >= 2
    vi = ses ** 2
    wi_fe = 1.0 / vi
    mu_fe = float(np.sum(wi_fe * effects) / np.sum(wi_fe))
    Q = float(np.sum(wi_fe * (effects - mu_fe) ** 2))
    df = k - 1
    C = float(np.sum(wi_fe) - np.sum(wi_fe ** 2) / np.sum(wi_fe))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    i2 = max(0.0, (Q - df) / Q) * 100.0 if Q > 0 else 0.0

    wi = 1.0 / (vi + tau2)
    sum_w = float(np.sum(wi))
    mu_dl = float(np.sum(wi * effects) / sum_w)
    se_dl = math.sqrt(1.0 / sum_w)
    z_dl = mu_dl / se_dl if se_dl > 0 else 0.0
    p_dl = float(2.0 * stats.norm.sf(abs(z_dl)))
    ci_dl_lo = mu_dl - 1.95996398454 * se_dl
    ci_dl_hi = mu_dl + 1.95996398454 * se_dl

    # HKSJ with Knapp-Hartung q* >= 1.0 conservative floor
    q_star = float(np.sum(wi * (effects - mu_dl) ** 2) / df)
    q_star_floor = max(1.0, q_star)
    se_hksj = math.sqrt(q_star_floor / sum_w)
    t_crit = float(stats.t.ppf(0.975, df))
    t_hksj = mu_dl / se_hksj if se_hksj > 0 else 0.0
    p_hksj = float(2.0 * stats.t.sf(abs(t_hksj), df))
    ci_hksj_lo = mu_dl - t_crit * se_hksj
    ci_hksj_hi = mu_dl + t_crit * se_hksj

    return {
        "mu": mu_dl, "se_dl": se_dl, "ci_dl_lo": ci_dl_lo, "ci_dl_hi": ci_dl_hi, "p_dl": p_dl,
        "se_hksj": se_hksj, "ci_hksj_lo": ci_hksj_lo, "ci_hksj_hi": ci_hksj_hi, "p_hksj": p_hksj,
        "tau2": tau2, "i2": i2,
    }


def compute_meta_rows(
    meta_id: str,
    compartment: str,
    disease_scope: str,
    single_df: pd.DataFrame,
    cohort_ids: list[str],
) -> list[dict[str, Any]]:
    sub = single_df[single_df["cohort_id"].isin(cohort_ids)].copy()
    rows: list[dict[str, Any]] = []
    for sym in PANEL_SYMBOLS:
        g = sub[sub["gene"] == sym].dropna(subset=["log2fc", "se_log2fc", "hedges_g", "se_hedges_g"])
        if len(g) < 2:
            continue
        fc_res = run_dl_hksj(g["log2fc"].to_numpy(dtype=float), g["se_log2fc"].to_numpy(dtype=float))
        hg_res = run_dl_hksj(g["hedges_g"].to_numpy(dtype=float), g["se_hedges_g"].to_numpy(dtype=float))
        rows.append({
            "cohort_id": meta_id,
            "compartment": compartment,
            "disease_scope": disease_scope,
            "gene": sym,
            "pathway_group": SYMBOL_TO_GROUP[sym],
            "n_case": int(g["n_case"].sum()),
            "n_ctrl": int(g["n_ctrl"].sum()),
            "mean_case": np.nan,
            "mean_ctrl": np.nan,
            "log2fc": round(fc_res["mu"], 5),
            "se_log2fc": round(fc_res["se_dl"], 5),
            "hedges_g": round(hg_res["mu"], 5),
            "se_hedges_g": round(hg_res["se_dl"], 5),
            "t_stat": np.nan,
            "p_val": fc_res["p_dl"],
            "q_bh": np.nan,
            "k_cohorts": int(len(g)),
            "log2fc_dl": round(fc_res["mu"], 5),
            "ci95_dl_lo": round(fc_res["ci_dl_lo"], 5),
            "ci95_dl_hi": round(fc_res["ci_dl_hi"], 5),
            "p_dl": fc_res["p_dl"],
            "q_bh_dl": np.nan,
            "ci95_hksj_lo": round(fc_res["ci_hksj_lo"], 5),
            "ci95_hksj_hi": round(fc_res["ci_hksj_hi"], 5),
            "p_hksj": fc_res["p_hksj"],
            "q_bh_hksj": np.nan,
            "tau2_fc": round(fc_res["tau2"], 5),
            "i2_fc_pct": round(fc_res["i2"], 2),
            "hedges_g_dl": round(hg_res["mu"], 5),
            "g_ci95_dl_lo": round(hg_res["ci_dl_lo"], 5),
            "g_ci95_dl_hi": round(hg_res["ci_dl_hi"], 5),
            "p_g_dl": hg_res["p_dl"],
            "q_bh_g_dl": np.nan,
            "g_ci95_hksj_lo": round(hg_res["ci_hksj_lo"], 5),
            "g_ci95_hksj_hi": round(hg_res["ci_hksj_hi"], 5),
            "p_g_hksj": hg_res["p_hksj"],
            "q_bh_g_hksj": np.nan,
            "i2_g_pct": round(hg_res["i2"], 2),
        })
    if rows:
        for pcol, qcol in [("p_dl", "q_bh_dl"), ("p_hksj", "q_bh_hksj"), ("p_g_dl", "q_bh_g_dl"), ("p_g_hksj", "q_bh_g_hksj")]:
            qv = multipletests([r[pcol] for r in rows], method="fdr_bh")[1]
            for r, q in zip(rows, qv):
                r[qcol] = float(q)
        for r in rows:
            r["q_bh"] = r["q_bh_dl"]
    return rows


def run_geo_transcriptomics() -> tuple[pd.DataFrame, pd.DataFrame]:
    audit_rows: list[dict[str, Any]] = []
    de_rows: list[dict[str, Any]] = []
    used_gsms_by_cohort: dict[str, set[str]] = {}

    # Helper for Brainarray EntrezG GPL22945 probe mapping ("{entrez}_at")
    entrez_probe_map = {f"{eid}_at": sym for eid, sym in ENTREZ_TO_SYMBOL.items()}

    # --- Cohort 1: GSE93798 (Gothenburg, Sweden / Univ. of Michigan; PMID 28646076; Glomeruli; GPL22945; 20 IgAN vs 22 Living Donors in GEO matrix) ---
    p_93798 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93798/matrix/GSE93798_series_matrix.txt.gz",
        GEO_DIR / "GSE93798_series_matrix.txt.gz",
    )
    m1, df1 = parse_series_matrix(p_93798)
    gsms1 = m1["!Sample_geo_accession"]
    srcs1 = m1["!Sample_source_name_ch1"]
    case1 = [g for g, s in zip(gsms1, srcs1) if "IGAN" in s.upper()]
    ctrl1 = [g for g, s in zip(gsms1, srcs1) if "CONTROL" in s.upper()]
    assert len(case1) == 20 and len(ctrl1) == 22
    df1_log, sc1 = ensure_log2_scale(df1[case1 + ctrl1])
    mat1 = collapse_probes_to_genes(df1_log, entrez_probe_map, case1 + ctrl1)
    used_gsms_by_cohort["GSE93798_IgAN_Glom"] = set(case1 + ctrl1)
    de_rows.extend(compute_cohort_de("GSE93798_IgAN_Glom", mat1, case1, ctrl1, "Glomeruli", "IgAN_vs_Control"))
    audit_rows.append({
        "cohort_id": "GSE93798_IgAN_Glom", "gse": "GSE93798", "platform": "GPL22945 (Affymetrix EntrezG)",
        "country_biobank": "Sweden / USA (Gothenburg / Univ. of Michigan; PMID 28646076)", "compartment": "Microdissected Glomeruli",
        "disease_scope": "IgAN vs Living Donor (20 vs 22 in GEO matrix; 19 vs 22 in paper)", "role": "Primary_4Cohort_Meta",
        "n_case": len(case1), "n_ctrl": len(ctrl1), "n_total_used": len(case1) + len(ctrl1),
        "genes_mapped_of_18": len(mat1), "scale_audit": sc1,
    })

    # --- Cohort 2: GSE104948 (Europe ERCB; Glomeruli; GPL22945; 16 FSGS/FSGS-MCD vs 18 Living Donors + 10 Pure FSGS sens) ---
    p_104948 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE104nnn/GSE104948/matrix/GSE104948-GPL22945_series_matrix.txt.gz",
        GEO_DIR / "GSE104948-GPL22945_series_matrix.txt.gz",
    )
    m2, df2 = parse_series_matrix(p_104948)
    gsms2 = m2["!Sample_geo_accession"]
    titles2 = m2["!Sample_title"]
    diag2 = m2["__chars__"][1]
    case2_all = [g for g, d in zip(gsms2, diag2) if "FOCAL SEGMENTAL GLOMERULAR SCLEROSIS" in d.upper()]
    case2_pure = [g for g, d in zip(gsms2, diag2) if d.strip().upper() == "DIAGNOSIS: FOCAL SEGMENTAL GLOMERULAR SCLEROSIS"]
    ctrl2 = [g for g, t, d in zip(gsms2, titles2, diag2) if not d.strip() and "LD_" in t.upper()]
    assert len(case2_all) == 16 and len(case2_pure) == 10 and len(ctrl2) == 18
    df2_log, sc2 = ensure_log2_scale(df2[case2_all + ctrl2])
    mat2 = collapse_probes_to_genes(df2_log, entrez_probe_map, case2_all + ctrl2)
    used_gsms_by_cohort["GSE104948_ERCB_FSGS_Glom"] = set(case2_all + ctrl2)
    de_rows.extend(compute_cohort_de("GSE104948_ERCB_FSGS_Glom", mat2, case2_all, ctrl2, "Glomeruli", "FSGS_Spectrum_vs_LD"))
    de_rows.extend(compute_cohort_de("GSE104948_ERCB_PureFSGS_Sens", mat2, case2_pure, ctrl2, "Glomeruli", "Pure_FSGS_vs_LD"))
    audit_rows.append({
        "cohort_id": "GSE104948_ERCB_FSGS_Glom", "gse": "GSE104948 (GPL22945)", "platform": "GPL22945 (Affymetrix EntrezG)",
        "country_biobank": "Europe (ERCB; PMID 29724730)", "compartment": "Microdissected Glomeruli",
        "disease_scope": "FSGS/FSGS-MCD (10 pure + 6 FSGS/MCD) vs Living Donor", "role": "Primary_4Cohort_Meta",
        "n_case": len(case2_all), "n_ctrl": len(ctrl2), "n_total_used": len(case2_all) + len(ctrl2),
        "genes_mapped_of_18": len(mat2), "scale_audit": sc2,
    })

    # --- Cohort 3: GSE141295 (Korea SNU; Glomeruli Bulk RNA-seq GRCh38.p13; 14 IgAN vs 10 Normal Controls) ---
    p_141295 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141295/matrix/GSE141295_series_matrix.txt.gz",
        GEO_DIR / "GSE141295_series_matrix.txt.gz",
    )
    m3, _ = parse_series_matrix(p_141295)
    gsms3 = m3["!Sample_geo_accession"]
    c3_diag = m3["__chars__"][0]
    case3 = [g for g, d in zip(gsms3, c3_diag) if "IMMUNOGLOBULIN A NEPHROPATHY" in d.upper()]
    ctrl3 = [g for g, d in zip(gsms3, c3_diag) if "NORMAL CORTEX" in d.upper()]
    assert len(case3) == 14 and len(ctrl3) == 10
    mat3 = load_ncbi_rnaseq_log2cpm("GSE141295", case3 + ctrl3)
    used_gsms_by_cohort["GSE141295_IgAN_Glom_RNAseq"] = set(case3 + ctrl3)
    de_rows.extend(compute_cohort_de("GSE141295_IgAN_Glom_RNAseq", mat3, case3, ctrl3, "Glomeruli", "IgAN_vs_Control"))
    audit_rows.append({
        "cohort_id": "GSE141295_IgAN_Glom_RNAseq", "gse": "GSE141295", "platform": "Bulk RNA-seq (GRCh38.p13 log2-CPM)",
        "country_biobank": "South Korea (SNUH; PMID 32954852)", "compartment": "Microdissected Glomeruli",
        "disease_scope": "IgAN vs Normal Cortex Glomeruli", "role": "Primary_4Cohort_Meta",
        "n_case": len(case3), "n_ctrl": len(ctrl3), "n_total_used": len(case3) + len(ctrl3),
        "genes_mapped_of_18": len(mat3), "scale_audit": "log2(CPM+1)",
    })

    # --- Cohort 4: GSE116626 (Italy Univ. of Bari; FFPE Kidney Biopsy; GPL14951; 52 IgAN vs 7 Living Donors) ---
    p_116626 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116626/matrix/GSE116626_series_matrix.txt.gz",
        GEO_DIR / "GSE116626_series_matrix.txt.gz",
    )
    m4, df4 = parse_series_matrix(p_116626)
    gsms4 = m4["!Sample_geo_accession"]
    stat4 = m4["__chars__"][1]
    case4 = [g for g, d in zip(gsms4, stat4) if "IGAN PATIENT" in d.upper()]
    ctrl4 = [g for g, d in zip(gsms4, stat4) if "LIVING DONORS" in d.upper()]
    assert len(case4) == 52 and len(ctrl4) == 7
    map_14951 = fetch_gpl_probe_map("GPL14951")
    df4_log, sc4 = ensure_log2_scale(df4[case4 + ctrl4])
    mat4 = collapse_probes_to_genes(df4_log, map_14951, case4 + ctrl4)
    used_gsms_by_cohort["GSE116626_IgAN_FFPE_Biopsy"] = set(case4 + ctrl4)
    de_rows.extend(compute_cohort_de("GSE116626_IgAN_FFPE_Biopsy", mat4, case4, ctrl4, "Whole_Kidney_Biopsy", "IgAN_vs_LD"))
    audit_rows.append({
        "cohort_id": "GSE116626_IgAN_FFPE_Biopsy", "gse": "GSE116626", "platform": "GPL14951 (Illumina WG-DASL)",
        "country_biobank": "Italy (Univ. of Bari)", "compartment": "Whole FFPE Kidney Biopsy",
        "disease_scope": "IgAN vs Living Donor", "role": "Primary_4Cohort_Meta",
        "n_case": len(case4), "n_ctrl": len(ctrl4), "n_total_used": len(case4) + len(ctrl4),
        "genes_mapped_of_18": len(mat4), "scale_audit": sc4,
    })

    # --- Orthogonal Compartment Sensitivity 1: GSE104954 (ERCB Tubulointerstitium; SAME ERCB biobank -> NEVER pooled!) ---
    p_104954 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE104nnn/GSE104954/matrix/GSE104954-GPL22945_series_matrix.txt.gz",
        GEO_DIR / "GSE104954-GPL22945_series_matrix.txt.gz",
    )
    m5, df5 = parse_series_matrix(p_104954)
    gsms5 = m5["!Sample_geo_accession"]
    titles5 = m5["!Sample_title"]
    diag5 = m5["__chars__"][1]
    case5 = [g for g, d in zip(gsms5, diag5) if "FOCAL SEGMENTAL GLOMERULOSCLEROSIS" in d.upper()]
    ctrl5 = [g for g, t, d in zip(gsms5, titles5, diag5) if not d.strip() and "LD" in t.upper()]
    assert len(case5) == 7 and len(ctrl5) == 18
    df5_log, sc5 = ensure_log2_scale(df5[case5 + ctrl5])
    mat5 = collapse_probes_to_genes(df5_log, entrez_probe_map, case5 + ctrl5)
    used_gsms_by_cohort["GSE104954_ERCB_FSGS_Tub"] = set(case5 + ctrl5)
    de_rows.extend(compute_cohort_de("GSE104954_ERCB_FSGS_Tub", mat5, case5, ctrl5, "Tubulointerstitium", "FSGS_Spectrum_vs_LD_PairedBiobank"))
    audit_rows.append({
        "cohort_id": "GSE104954_ERCB_FSGS_Tub", "gse": "GSE104954 (GPL22945)", "platform": "GPL22945 (Affymetrix EntrezG)",
        "country_biobank": "Europe (ERCB; paired biobank — NOT pooled)", "compartment": "Tubulointerstitium",
        "disease_scope": "FSGS/FSGS-MCD vs Living Donor (Compartment Sens.)", "role": "Orthogonal_Compartment_Sens",
        "n_case": len(case5), "n_ctrl": len(ctrl5), "n_total_used": len(case5) + len(ctrl5),
        "genes_mapped_of_18": len(mat5), "scale_audit": sc5,
    })

    # --- Orthogonal Compartment Sensitivity 2: GSE175759 (Korea SNU Bulk RNA-seq Tubulointerstitium; IgAN+FSGS vs Control) ---
    p_175759 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE175nnn/GSE175759/matrix/GSE175759_series_matrix.txt.gz",
        GEO_DIR / "GSE175759_series_matrix.txt.gz",
    )
    m6, _ = parse_series_matrix(p_175759)
    gsms6 = m6["!Sample_geo_accession"]
    diag6 = next(c for c in m6["__chars__"] if any("diagnosis:" in x.lower() for x in c))
    out6 = next(c for c in m6["__chars__"] if any("outlier" in x.lower() for x in c))
    case6 = [g for g, d, o in zip(gsms6, diag6, out6) if ("IGAN" in d.upper() or "FSGS" in d.upper()) and "EXCLUDED" not in o.upper()]
    ctrl6 = [g for g, d, o in zip(gsms6, diag6, out6) if "CONTROL" in d.upper() and "EXCLUDED" not in o.upper()]
    assert len(case6) == 46 and len(ctrl6) == 22
    mat6 = load_ncbi_rnaseq_log2cpm("GSE175759", case6 + ctrl6)
    used_gsms_by_cohort["GSE175759_IgAN_FSGS_Tub_RNAseq"] = set(case6 + ctrl6)
    de_rows.extend(compute_cohort_de("GSE175759_IgAN_FSGS_Tub_RNAseq", mat6, case6, ctrl6, "Tubulointerstitium", "IgAN_FSGS_vs_Control"))
    audit_rows.append({
        "cohort_id": "GSE175759_IgAN_FSGS_Tub_RNAseq", "gse": "GSE175759", "platform": "Bulk RNA-seq (GRCh38.p13 log2-CPM)",
        "country_biobank": "South Korea (SNUH; PMID 35488446 — NOT pooled)", "compartment": "Tubulointerstitium",
        "disease_scope": "46 IgAN/FSGS (43 IgAN + 3 FSGS, down from 49 pre-exclusion) vs 22 Controls (n=68; Compartment Sens.)", "role": "Orthogonal_Compartment_Sens",
        "n_case": len(case6), "n_ctrl": len(ctrl6), "n_total_used": len(case6) + len(ctrl6),
        "genes_mapped_of_18": len(mat6), "scale_audit": "log2(CPM+1)",
    })

    # --- Orthogonal Cross-Organ Comparator: GSE117261 (USA PHBI Lung; GPL6244; 58 PAH vs 25 Failed Donors) ---
    p_117261 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117261/matrix/GSE117261_series_matrix.txt.gz",
        GEO_DIR / "GSE117261_series_matrix.txt.gz",
    )
    m7, df7 = parse_series_matrix(p_117261)
    gsms7 = m7["!Sample_geo_accession"]
    grp7 = next(c for c in m7["__chars__"] if any("clinical_group:" in x.lower() for x in c))
    case7 = [g for g, d in zip(gsms7, grp7) if "ALL PAH" in d.upper()]
    ctrl7 = [g for g, d in zip(gsms7, grp7) if d.strip().upper().endswith(": FD")]
    assert len(case7) == 58 and len(ctrl7) == 25
    map_6244 = fetch_gpl_probe_map("GPL6244")
    df7_log, sc7 = ensure_log2_scale(df7[case7 + ctrl7])
    mat7 = collapse_probes_to_genes(df7_log, map_6244, case7 + ctrl7)
    used_gsms_by_cohort["GSE117261_PAH_Lung"] = set(case7 + ctrl7)
    de_rows.extend(compute_cohort_de("GSE117261_PAH_Lung", mat7, case7, ctrl7, "Lung_Vascular", "PAH_vs_Failed_Donor"))
    audit_rows.append({
        "cohort_id": "GSE117261_PAH_Lung", "gse": "GSE117261", "platform": "GPL6244 (Affymetrix HuGene 1.0 ST)",
        "country_biobank": "USA (PHBI)", "compartment": "Human Lung Tissue",
        "disease_scope": "PAH vs Failed Donor (Cross-Organ Comparator)", "role": "Orthogonal_CrossOrgan_PAH",
        "n_case": len(case7), "n_ctrl": len(ctrl7), "n_total_used": len(case7) + len(ctrl7),
        "genes_mapped_of_18": len(mat7), "scale_audit": sc7,
    })

    # STRICT ALL-COHORT GSM ZERO-OVERLAP ASSERTION
    all_gsms: set[str] = set()
    total_count = 0
    for cid, gset in used_gsms_by_cohort.items():
        overlap = all_gsms & gset
        assert not overlap, f"GSM overlap detected in {cid}: {overlap}"
        all_gsms |= gset
        total_count += len(gset)
    assert len(all_gsms) == total_count
    print(f"[PASS] All-cohort GSM zero-overlap asserted across {len(used_gsms_by_cohort)} cohorts ({total_count} unique GSMs, 0 overlap)")

    single_df = pd.DataFrame(de_rows)
    primary_4 = [
        "GSE93798_IgAN_Glom",
        "GSE104948_ERCB_FSGS_Glom",
        "GSE141295_IgAN_Glom_RNAseq",
        "GSE116626_IgAN_FFPE_Biopsy",
    ]
    strict_3_glom = [
        "GSE93798_IgAN_Glom",
        "GSE104948_ERCB_FSGS_Glom",
        "GSE141295_IgAN_Glom_RNAseq",
    ]
    meta_4_rows = compute_meta_rows("META_4COHORT_IGAN_FSGS", "Kidney_Primary_4Cohort", "IgAN_and_FSGS", single_df, primary_4)
    meta_3_rows = compute_meta_rows("META_3COHORT_STRICT_GLOM", "Glomeruli_Strict_3Cohort", "IgAN_and_FSGS_Glom", single_df, strict_3_glom)

    full_expr_df = pd.concat([single_df, pd.DataFrame(meta_4_rows), pd.DataFrame(meta_3_rows)], ignore_index=True)
    audit_df = pd.DataFrame(audit_rows)

    audit_df.to_csv(BASE_DIR / "geo_etar_cohort_audit.csv", index=False)
    full_expr_df.to_csv(BASE_DIR / "geo_etar_expression_results.csv", index=False)
    print(f"[PASS] Saved geo_etar_cohort_audit.csv ({len(audit_df)} cohorts) & geo_etar_expression_results.csv ({len(full_expr_df)} rows)")
    return audit_df, full_expr_df


def main() -> None:
    fetch_opentargets_and_trials()
    fetch_and_verify_variants()
    audit_df, expr_df = run_geo_transcriptomics()

    print("\n=== Headline 4-Cohort IgAN/FSGS Meta-Analysis (Raw log2FC & Hedges' g) ===")
    m4 = expr_df[expr_df["cohort_id"] == "META_4COHORT_IGAN_FSGS"][
        ["gene", "k_cohorts", "log2fc_dl", "q_bh_dl", "q_bh_hksj", "hedges_g_dl", "q_bh_g_dl", "q_bh_g_hksj", "i2_g_pct"]
    ]
    print(m4.to_string(index=False))

    print("\n=== Headline PAH Lung Comparator (GSE117261) Endothelin/Vasoactive Genes ===")
    pah = expr_df[(expr_df["cohort_id"] == "GSE117261_PAH_Lung") & (expr_df["gene"].isin(["EDNRA", "EDNRB", "EDN1", "ECE1", "AGTR1", "ACE", "COL1A1", "COL3A1", "FN1", "TIMP1", "TGFB1", "CCL2"]))][
        ["gene", "log2fc", "hedges_g", "p_val", "q_bh"]
    ]
    print(pah.to_string(index=False))


if __name__ == "__main__":
    main()
