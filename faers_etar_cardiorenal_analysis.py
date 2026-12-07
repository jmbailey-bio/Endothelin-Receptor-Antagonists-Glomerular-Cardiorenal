"""Pillar 2: Official FDA FAERS Quarterly ASCII (2025Q3-2026Q3) Endothelin Receptor
Antagonist Forensics (Dual ETAR/AT1R vs. Selective ETAR vs. Dual ETAR/ETBR),
plus Section-Scoped 2026 DailyMed SPL XML & Official FDA Drugs@FDA Audit.

Executes:
1. Embedded production unit-test suite exercising the exact streaming ZIP reader on synthetic
   multi-quarter FAERS archives ($-delimited DEMO/DRUG/INDI/REAC/OUTC/THER/DELETE), verifying:
   - Official 3-tier DELETE case accounting (unique DELETE IDs, matched DEMO IDs, removed DEMO rows)
   - Latest-(CASEVERSION, PRIMARYID) deduplication per CASEID across quarters
   - Whole-token drug matching isolating single-agent oral agents from fixed-dose combinations
     (e.g., OPSYNVI macitentan/tadalafil FDC) and topical formulations (\bGEL\b/\bSOLUTION\b with
     "GELATIN CAPSULE" negative test), while preserving oral tablets even when FDA FAERS 2026
     ASCII exports miscode oral route as 'Topical'
   - 5-category ISO 3166-1 alpha-2 country classification preserving 'NA' (Namibia) as Known_NonUS,
     separating supranational 'EU', and flagging unassigned codes (ZZ/XK/XE/XG/XW)
   - Strict Primary-Suspect (ROLE_COD == 'PS') DRUG_SEQ linkage for BOTH INDI and THER (0 FDA_DT
     fallback; never labeling therapy duration as 'onset')
   - OpenFDA HTTP/JSON error handling (NOT_FOUND -> 0 vs RuntimeError on real API/schema errors)
2. Section-scoped 2026 DailyMed SPL XML & official FDA Drugs@FDA verification across five oral ERAs:
   - FILSPARI (sparsentan, dual ETAR/AT1R; NDA216403; ORIG-1 Feb 17, 2023; SUPPL-3 Sep 5, 2024
     [full IgAN]; SUPPL-5 Aug 27, 2025 [hepatotoxicity-only REMS]; SUPPL-6 Apr 13, 2026 [FSGS >=8 yr];
     SPL d7354af1-f304-f4d9-e053-2995a90ab219 Apr 17, 2026)
   - VANRAFIA (atrasentan, selective ETAR; NDA219208; ORIG-1 Apr 2, 2025 [IgAN, NO REMS];
     SPL 9a7e7f85-bfd0-44a0-beda-3bcfa8215c64 Jun 15, 2026)
   - LETAIRIS (ambrisentan, selective ETAR; NDA022081; ORIG-1 Jun 15, 2007; SUPPL-45 Apr 4, 2025
     [REMS removed]; SPL 725d4e73-6c83-477a-adc6-0ae4a133a844 Jun 29, 2026)
   - OPSUMIT (macitentan, dual ETAR/ETBR; NDA204410; ORIG-1 Oct 18, 2013; SUPPL-31 Apr 2, 2025
     [REMS removed]; SPL 1e484a50-55db-4b85-8c57-6cd1b0353abd Apr 14, 2025)
   - TRACLEER (bosentan, dual ETAR/ETBR BSEP/hepatotoxicity benchmark; NDA021290; ORIG-1 Nov 20, 2001;
     SUPPL-48 Nov 5, 2025 [hepatotoxicity-only REMS]; SPL 749e42fb-2fe0-45dd-9268-b43bb3f4081c Jan 23, 2026)
3. Official 5-quarter FDA FAERS Quarterly ASCII (2025Q3-2026Q3; auto-downloads from
   https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip whenever absent):
   - Seven active contrasts across five mutually exclusive single-agent Primary-Suspect arms,
     16 explicit (Pure PT) & [Composite] endpoints, and 7 strata (Global_PS, HCP_Only,
     Glomerular_IgAN_FSGS_CKD, PAH_Restricted, PAH_Adult_Ge18, US_REPORTER, Known_NonUS_REPORTER)
   - Tightly converged binomial IRLS GLM (statsmodels.GLM, tol=1e-10, adjusting for age_lt18,
     age_ge60, age_missing, sex, HCP reporter, US reporter, SGLT2i, diuretics; pre-fit 2x2
     zero-cell + multivariate nuisance-covariate separation pruning, never pruning primary
     exposure, max |grad| < 1e-6, max |beta| < 15.0, max SE < 10.0, post-outcome
     hospitalization excluded, per contrast x stratum BH FDR adj_q_bh)
   - Within-arm co-medication & negative-control calibration (Sparsentan + SGLT2i / Diuretics /
     Corticosteroids-Budesonide vs. 3 negative controls; Macitentan & Ambrisentan + PDE5i / Diuretics
     vs. 3 negative controls) in BOTH Global_PS and indication-restricted strata
   - Strictly PS DRUG_SEQ-linked THER duration forensics (start-to-stop and start-to-INIT_FDA_DT).

Tracked CSV outputs:
- fda_etar_label_comparison.csv
- faers_etar_cohort_audit.csv
- faers_etar_results.csv
- faers_etar_combo_benchmark.csv
- faers_etar_multivariable_audit.csv
- faers_etar_durations.csv
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
FAERS_DIR = CACHE_DIR / "faers_ascii"
DM_DIR = CACHE_DIR / "dailymed"
FAERS_DIR.mkdir(parents=True, exist_ok=True)
DM_DIR.mkdir(parents=True, exist_ok=True)

QUARTERS = ["2025q3", "2025q4", "2026q1", "2026q2", "2026q3"]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ETARCardiorenalFAERS/1.0 (academic)"})

DAILYMED_SPLS: list[dict[str, str]] = [
    {
        "brand": "FILSPARI", "generic": "Sparsentan", "nda": "NDA216403",
        "setid": "d7354af1-f304-f4d9-e053-2995a90ab219",
        "drug_class": "Dual ETAR/AT1R Antagonist (Glomerular: IgAN + FSGS)",
    },
    {
        "brand": "VANRAFIA", "generic": "Atrasentan", "nda": "NDA219208",
        "setid": "9a7e7f85-bfd0-44a0-beda-3bcfa8215c64",
        "drug_class": "Selective ETAR Antagonist (Glomerular: IgAN; No REMS)",
    },
    {
        "brand": "LETAIRIS", "generic": "Ambrisentan", "nda": "NDA022081",
        "setid": "725d4e73-6c83-477a-adc6-0ae4a133a844",
        "drug_class": "Selective ETAR Antagonist (PAH; REMS Removed Apr 2025)",
    },
    {
        "brand": "OPSUMIT", "generic": "Macitentan", "nda": "NDA204410",
        "setid": "1e484a50-55db-4b85-8c57-6cd1b0353abd",
        "drug_class": "Dual ETAR/ETBR Antagonist (PAH; REMS Removed Apr 2025)",
    },
    {
        "brand": "TRACLEER", "generic": "Bosentan", "nda": "NDA021290",
        "setid": "749e42fb-2fe0-45dd-9268-b43bb3f4081c",
        "drug_class": "Dual ETAR/ETBR Antagonist (PAH; BSEP Hepatotoxicity Positive Control)",
    },
]

# Whole-token ingredient/brand sets
DRUG_TOKENS: dict[str, frozenset[str]] = {
    "SPARSENTAN": frozenset({"SPARSENTAN", "FILSPARI", "RE021", "PS433540"}),
    "ATRASENTAN": frozenset({"ATRASENTAN", "VANRAFIA", "ABT627"}),
    "AMBRISENTAN": frozenset({"AMBRISENTAN", "LETAIRIS", "VOLIBRIS", "LU208075"}),
    "MACITENTAN": frozenset({"MACITENTAN", "OPSUMIT", "ACT064992"}),
    "MACITENTAN_FDC_BRAND": frozenset({"OPSYNVI", "YUVANCI"}),
    "BOSENTAN": frozenset({"BOSENTAN", "TRACLEER", "RO470203"}),
    "COMED_SGLT2I": frozenset({
        "EMPAGLIFLOZIN", "JARDIANCE", "DAPAGLIFLOZIN", "FARXIGA", "FORXIGA",
        "CANAGLIFLOZIN", "INVOKANA", "ERTUGLIFLOZIN", "STEGLATRO", "SOTAGLIFLOZIN", "INPEFA",
    }),
    "COMED_DIURETIC": frozenset({
        "FUROSEMIDE", "LASIX", "TORSEMIDE", "TORASEMIDE", "BUMETANIDE", "BUMEX",
        "HYDROCHLOROTHIAZIDE", "HCTZ", "CHLORTHALIDONE", "INDAPAMIDE", "METOLAZONE",
    }),
    "COMED_STEROID_BUD": frozenset({
        "PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "MEDROL",
        "BUDESONIDE", "TARPEYO", "KINPEYGO", "NEFECON", "DEXAMETHASONE", "DEFLAZACORT",
    }),
    "COMED_PDE5I": frozenset({
        "SILDENAFIL", "REVATIO", "VIAGRA", "TADALAFIL", "ADCIRCA", "ALYQ", "CIALIS",
    }),
    "NEGCTRL_LEVOTHYROXINE": frozenset({"LEVOTHYROXINE", "SYNTHROID", "EUTHYROX", "LEVOXYL"}),
    "NEGCTRL_ATORVASTATIN": frozenset({"ATORVASTATIN", "LIPITOR"}),
    "NEGCTRL_PANTOPRAZOLE": frozenset({"PANTOPRAZOLE", "PROTONIX"}),
}

RE021_RE = re.compile(r"\bRE[-\s]?021\b")
ABT627_RE = re.compile(r"\bABT[-\s]?627\b")
TOKEN_RE = re.compile(r"[A-Z0-9]+")
TOPICAL_FORM_RE = re.compile(r"\b(?:CREAM|FOAM|OINTMENT|LOTION|SHAMPOO|CUTANEOUS|GEL|SOLUTION)\b")

# Official 249 ISO 3166-1 alpha-2 codes (preserving 'NA' = Namibia; separating 'EU'; flagging ZZ/XK/XE/XG/XW)
ISO3166_ALPHA2: frozenset[str] = frozenset({
    "AD", "AE", "AF", "AG", "AI", "AL", "AM", "AO", "AQ", "AR", "AS", "AT", "AU", "AW", "AX", "AZ",
    "BA", "BB", "BD", "BE", "BF", "BG", "BH", "BI", "BJ", "BL", "BM", "BN", "BO", "BQ", "BR", "BS",
    "BT", "BV", "BW", "BY", "BZ", "CA", "CC", "CD", "CF", "CG", "CH", "CI", "CK", "CL", "CM", "CN",
    "CO", "CR", "CU", "CV", "CW", "CX", "CY", "CZ", "DE", "DJ", "DK", "DM", "DO", "DZ", "EC", "EE",
    "EG", "EH", "ER", "ES", "ET", "FI", "FJ", "FK", "FM", "FO", "FR", "GA", "GB", "GD", "GE", "GF",
    "GG", "GH", "GI", "GL", "GM", "GN", "GP", "GQ", "GR", "GS", "GT", "GU", "GW", "GY", "HK", "HM",
    "HN", "HR", "HT", "HU", "ID", "IE", "IL", "IM", "IN", "IO", "IQ", "IR", "IS", "IT", "JE", "JM",
    "JO", "JP", "KE", "KG", "KH", "KI", "KM", "KN", "KP", "KR", "KW", "KY", "KZ", "LA", "LB", "LC",
    "LI", "LK", "LR", "LS", "LT", "LU", "LV", "LY", "MA", "MC", "MD", "ME", "MF", "MG", "MH", "MK",
    "ML", "MM", "MN", "MO", "MP", "MQ", "MR", "MS", "MT", "MU", "MV", "MW", "MX", "MY", "MZ", "NA",
    "NC", "NE", "NF", "NG", "NI", "NL", "NO", "NP", "NR", "NU", "NZ", "OM", "PA", "PE", "PF", "PG",
    "PH", "PK", "PL", "PM", "PN", "PR", "PS", "PT", "PW", "PY", "QA", "RE", "RO", "RS", "RU", "RW",
    "SA", "SB", "SC", "SD", "SE", "SG", "SH", "SI", "SJ", "SK", "SL", "SM", "SN", "SO", "SR", "SS",
    "ST", "SV", "SX", "SY", "SZ", "TC", "TD", "TF", "TG", "TH", "TJ", "TK", "TL", "TM", "TN", "TO",
    "TR", "TT", "TV", "TW", "TZ", "UA", "UG", "UM", "US", "UY", "UZ", "VA", "VC", "VE", "VG", "VI",
    "VN", "VU", "WF", "WS", "YE", "YT", "ZA", "ZM", "ZW",
})
HCP_OCCP_CODES: frozenset[str] = frozenset({"MD", "PH", "HP"})

# Strict PS DRUG_SEQ-linked Indication Dictionaries (MedDRA Uppercase)
GLOMERULAR_INDI_PTS: frozenset[str] = frozenset({
    "IGA NEPHROPATHY", "IGA GLOMERULONEPHRITIS", "BERGER'S DISEASE",
    "FOCAL SEGMENTAL GLOMERULOSCLEROSIS", "GLOMERULOSCLEROSIS", "GLOMERULONEPHRITIS",
    "GLOMERULOPATHY", "GLOMERULAR DISEASE", "CHRONIC KIDNEY DISEASE", "NEPHROPATHY",
    "PROTEINURIA", "ALBUMINURIA", "MICROALBUMINURIA", "NEPHROTIC SYNDROME",
    "ALPORT'S SYNDROME", "DIABETIC NEPHROPATHY", "DIABETIC KIDNEY DISEASE",
    "MINIMAL CHANGE DISEASE", "MEMBRANOUS NEPHROPATHY", "RENAL IMPAIRMENT",
    "RENAL FAILURE", "GLOMERULONEPHRITIS CHRONIC", "GLOMERULONEPHRITIS MEMBRANOUS",
    "GLOMERULONEPHRITIS PROLIFERATIVE", "RENAL DISORDER",
})
PAH_INDI_PTS: frozenset[str] = frozenset({
    "PULMONARY ARTERIAL HYPERTENSION", "PULMONARY HYPERTENSION",
    "IDIOPATHIC PULMONARY ARTERIAL HYPERTENSION", "HERITABLE PULMONARY ARTERIAL HYPERTENSION",
    "PORTOPULMONARY HYPERTENSION", "EISENMENGER'S SYNDROME",
    "CHRONIC THROMBOEMBOLIC PULMONARY HYPERTENSION", "PULMONARY VASCULAR RESISTANCE INCREASED",
    "CONNECTIVE TISSUE DISORDER ASSOCIATED PULMONARY ARTERIAL HYPERTENSION",
    "PULMONARY HYPERTENSION SECONDARY",
})
SSC_DU_INDI_PTS: frozenset[str] = frozenset({
    "DIGITAL ULCER", "SYSTEMIC SCLEROSIS", "SCLERODERMA", "RAYNAUD'S PHENOMENON",
    "SCLERODERMA ASSOCIATED DIGITAL ULCER", "SKIN ULCER",
})

# 16 Explicit (Pure PT) & [Composite] Endothelin Receptor Antagonist Safety Endpoints
ENDPOINTS: list[tuple[str, str, frozenset[str]]] = [
    ("Hepatobiliary / DILI [Composite]", "Composite", frozenset({
        "DRUG-INDUCED LIVER INJURY", "HEPATOTOXICITY", "HEPATIC FUNCTION ABNORMAL",
        "LIVER FUNCTION TEST ABNORMAL", "LIVER FUNCTION TEST INCREASED", "HEPATIC ENZYME INCREASED",
        "HEPATIC FAILURE", "ACUTE HEPATIC FAILURE", "HEPATITIS", "HEPATITIS ACUTE",
        "CHOLESTATIC LIVER INJURY", "CHOLESTASIS", "JAUNDICE", "HYPERBILIRUBINAEMIA",
        "BLOOD BILIRUBIN INCREASED", "TRANSAMINASES INCREASED", "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED", "GAMMA-GLUTAMYLTRANSFERASE INCREASED",
        "BLOOD ALKALINE PHOSPHATASE INCREASED", "LIVER INJURY", "HEPATOCELLULAR INJURY",
    })),
    ("Transaminases / AST / ALT Increased [Composite]", "Composite", frozenset({
        "TRANSAMINASES INCREASED", "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED", "HEPATIC ENZYME INCREASED",
        "LIVER FUNCTION TEST INCREASED", "LIVER FUNCTION TEST ABNORMAL",
    })),
    ("Fluid Retention / Peripheral Oedema [Composite]", "Composite", frozenset({
        "FLUID RETENTION", "FLUID OVERLOAD", "HYPERVOLAEMIA", "OEDEMA", "OEDEMA PERIPHERAL",
        "PERIPHERAL SWELLING", "GENERALISED OEDEMA", "FACE OEDEMA", "PULMONARY OEDEMA",
        "WEIGHT INCREASED", "SWELLING", "LOCALISED OEDEMA", "ASCITES", "PLEURAL EFFUSION",
    })),
    ("Oedema Peripheral (Pure PT)", "Pure_PT", frozenset({"OEDEMA PERIPHERAL"})),
    ("Anaemia / Haemoglobin Decreased [Composite]", "Composite", frozenset({
        "ANAEMIA", "HAEMOGLOBIN DECREASED", "HAEMATOCRIT DECREASED",
        "RED BLOOD CELL COUNT DECREASED", "IRON DEFICIENCY ANAEMIA",
    })),
    ("Hypotension / Syncope [Composite]", "Composite", frozenset({
        "HYPOTENSION", "ORTHOSTATIC HYPOTENSION", "BLOOD PRESSURE DECREASED",
        "SYNCOPE", "PRESYNCOPE",
    })),
    ("Acute Kidney Injury / eGFR Decreased [Composite]", "Composite", frozenset({
        "ACUTE KIDNEY INJURY", "RENAL IMPAIRMENT", "RENAL FAILURE",
        "GLOMERULAR FILTRATION RATE DECREASED", "BLOOD CREATININE INCREASED",
        "CHRONIC KIDNEY DISEASE", "END STAGE RENAL DISEASE", "AZOTAEMIA", "OLIGURIA", "ANURIA",
    })),
    ("Hyperkalaemia (Pure PT)", "Pure_PT", frozenset({"HYPERKALAEMIA"})),
    ("Headache (Pure PT)", "Pure_PT", frozenset({"HEADACHE"})),
    ("Nasal Congestion / Sinusitis [Composite]", "Composite", frozenset({
        "NASAL CONGESTION", "SINUS CONGESTION", "SINUSITIS", "RHINITIS", "NASOPHARYNGITIS",
    })),
    ("Dyspnoea / Heart Failure Worsening [Composite]", "Composite", frozenset({
        "DYSPNOEA", "DYSPNOEA EXERTIONAL", "CARDIAC FAILURE", "CARDIAC FAILURE CONGESTIVE",
        "RIGHT VENTRICULAR FAILURE", "HEART FAILURE", "PULMONARY OEDEMA", "ORTHOPNOEA",
    })),
    ("Dizziness (Pure PT)", "Pure_PT", frozenset({"DIZZINESS"})),
    ("Fatigue / Asthenia [Composite]", "Composite", frozenset({
        "FATIGUE", "ASTHENIA", "MALAISE", "LETHARGY",
    })),
    ("Nausea (Pure PT)", "Pure_PT", frozenset({"NAUSEA"})),
    ("Rash / Hypersensitivity [Composite]", "Composite", frozenset({
        "RASH", "RASH MACULO-PAPULAR", "RASH PRURITIC", "PRURITUS", "URTICARIA",
        "HYPERSENSITIVITY", "DRUG HYPERSENSITIVITY", "ANGIOEDEMA",
    })),
    ("Fatal Outcome (OUTC=DE)", "Outcome_Flag", frozenset({"__OUTC_DE__"})),
]


# ---------------------------------------------------------------------------
# Strict OpenFDA JSON Error-Handling Helper
# ---------------------------------------------------------------------------
def parse_openfda_count_response(status_code: int, payload: dict[str, Any], url: str) -> int:
    """Distinguish true OpenFDA zero-match NOT_FOUND from real API/endpoint failures."""
    if status_code == 200:
        total = payload.get("meta", {}).get("results", {}).get("total")
        if total is None:
            raise RuntimeError(f"Malformed OpenFDA 200 payload missing meta.results.total for {url}")
        return int(total)
    err = payload.get("error") or {}
    code = str(err.get("code", "")).upper()
    msg = str(err.get("message", ""))
    if status_code == 404 and code == "NOT_FOUND" and "no matches found" in msg.lower():
        return 0
    raise RuntimeError(f"OpenFDA error HTTP {status_code} ({code}: {msg}) for {url}")


# ---------------------------------------------------------------------------
# Normalization & Classification Helpers
# ---------------------------------------------------------------------------
def classify_country(raw_val: str) -> str:
    """5-category ISO 3166-1 alpha-2 country classification preserving 'NA' (Namibia) as Known_NonUS."""
    val = (raw_val or "").strip().upper()
    if not val or val in {"COUNTRY NOT SPECIFIED", "UNK", "UNKNOWN", "NS", "NONE"}:
        return "Unknown_Missing"
    if val == "US":
        return "US"
    if val == "EU":
        return "Supranational_EU"
    if val in ISO3166_ALPHA2:
        return "Known_NonUS"
    return "Unassigned_or_Invalid"


def match_drug_class(drugname: str, prod_ai: str, route: str = "", dose_form: str = "") -> set[str]:
    """Whole-token matcher isolating single-agent systemic ERAs from OPSYNVI FDC & topical formulations.
    Explicitly ignores FDA FAERS 2026 'route == Topical' miscoding of oral tablets, checking formulation
    tokens (\bGEL\b/\bSOLUTION\b/etc.) while preserving 'GELATIN CAPSULE' via word boundaries.
    """
    dn_up = (drugname or "").upper()
    pa_up = (prod_ai or "").upper()
    df_up = (dose_form or "").upper()
    txt = f"{dn_up} {pa_up}"
    toks = set(TOKEN_RE.findall(txt))
    form_txt = f"{dn_up} {df_up}"
    is_topical_form = bool(TOPICAL_FORM_RE.search(form_txt))
    matched: set[str] = set()

    if (toks & DRUG_TOKENS["SPARSENTAN"]) or RE021_RE.search(txt):
        matched.add("ERA_TOPICAL_EXCL" if is_topical_form else "SPARSENTAN")
    if (toks & DRUG_TOKENS["ATRASENTAN"]) or ABT627_RE.search(txt):
        matched.add("ERA_TOPICAL_EXCL" if is_topical_form else "ATRASENTAN")
    if toks & DRUG_TOKENS["AMBRISENTAN"]:
        matched.add("ERA_TOPICAL_EXCL" if is_topical_form else "AMBRISENTAN")
    if toks & DRUG_TOKENS["BOSENTAN"]:
        matched.add("ERA_TOPICAL_EXCL" if is_topical_form else "BOSENTAN")

    if (toks & DRUG_TOKENS["MACITENTAN"]) or (toks & DRUG_TOKENS["MACITENTAN_FDC_BRAND"]):
        if (toks & DRUG_TOKENS["MACITENTAN_FDC_BRAND"]) or ("TADALAFIL" in toks) or ("\\" in pa_up and "MACITENTAN" in pa_up):
            matched.add("MACITENTAN_TADALAFIL_FDC")
        elif is_topical_form:
            matched.add("ERA_TOPICAL_EXCL")
        else:
            matched.add("MACITENTAN")

    for cm in (
        "COMED_SGLT2I", "COMED_DIURETIC", "COMED_STEROID_BUD", "COMED_PDE5I",
        "NEGCTRL_LEVOTHYROXINE", "NEGCTRL_ATORVASTATIN", "NEGCTRL_PANTOPRAZOLE",
    ):
        if toks & DRUG_TOKENS[cm]:
            matched.add(cm)
    return matched


def classify_indication(pt_raw: str) -> str | None:
    pt = (pt_raw or "").strip().upper()
    if pt in GLOMERULAR_INDI_PTS:
        return "GLOMERULAR"
    if pt in PAH_INDI_PTS:
        return "PAH"
    if pt in SSC_DU_INDI_PTS:
        return "SSC_DU"
    return None


def parse_age_years(val_str: str, cod_str: str) -> float | None:
    s = (val_str or "").strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v < 0:
        return None
    c = (cod_str or "").strip().upper()
    if c == "YR":
        yr = v
    elif c == "DEC":
        yr = v * 10.0
    elif c == "MON":
        yr = v / 12.0
    elif c == "WK":
        yr = v / 52.1775
    elif c == "DY":
        yr = v / 365.25
    elif c == "HR":
        yr = v / 8766.0
    else:
        return None
    return yr if 0.0 <= yr <= 115.0 else None


def parse_faers_date(raw: str) -> dt.date | None:
    s = (raw or "").strip()
    if len(s) == 8 and s.isdigit():
        try:
            d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
            if dt.date(1990, 1, 1) <= d <= dt.date(2027, 1, 1):
                return d
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# 1. Official FDA Drugs@FDA (OpenFDA API + Official FDA Bulk Flat-File Fallback)
#    & Section-Scoped 2026 DailyMed SPL XML Audit
# ---------------------------------------------------------------------------
def ensure_drugsatfda_bulk_zip() -> Path:
    dest = DM_DIR / "drugsatfda.zip"
    if not dest.exists() or dest.stat().st_size < 1_000_000:
        r = SESSION.get("https://www.fda.gov/media/89850/download", timeout=90, allow_redirects=True)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def fetch_drugsfda_approval_dates(brand: str, nda: str) -> tuple[str, str, str, str]:
    """Fetch official FDA ORIG-1 and key SUPPL approval dates via OpenFDA Drugs@FDA API with
    strict parse_openfda_count_response() error handling, falling back strictly on HTTP 429
    rate-limit to the official FDA Drugs@FDA flat-file ZIP (https://www.fda.gov/media/89850/download).
    """
    dfda_json = DM_DIR / f"{brand}_{nda}.drugsfda.json"
    if dfda_json.exists():
        res = json.loads(dfda_json.read_text(encoding="utf-8")).get("results", [{}])[0]
        subs = sorted(res.get("submissions", []), key=lambda x: x.get("submission_status_date", ""))
        orig_subs = [s for s in subs if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP"]
        suppls = [s for s in subs if s.get("submission_type") == "SUPPL" and s.get("submission_status") == "AP"]
        def _fmt(s_dt: str) -> str:
            return f"{s_dt[:4]}-{s_dt[4:6]}-{s_dt[6:8]}" if len(s_dt) == 8 else s_dt
        orig_dt = _fmt(orig_subs[0].get("submission_status_date", "")) if orig_subs else ""
        latest_suppl = _fmt(suppls[-1].get("submission_status_date", "")) if suppls else ""
        if orig_dt:
            key_suppls = "; ".join(
                f"SUPPL-{s.get('submission_number')}:{_fmt(s.get('submission_status_date', ''))}"
                for s in suppls if _fmt(s.get("submission_status_date", "")) >= "2024-01-01"
            )
            return orig_dt, latest_suppl, key_suppls, "OpenFDA_drugsfda_json"

    # Try live OpenFDA API (strict error handling; only fall back to FDA bulk ZIP on 429 rate-limit)
    url = "https://api.fda.gov/drug/drugsfda.json"
    r = SESSION.get(url, params={"search": f'application_number:"{nda}"', "limit": 1}, timeout=20)
    if r.status_code == 200:
        payload = r.json()
        n_hits = parse_openfda_count_response(r.status_code, payload, url)
        if n_hits > 0 and payload.get("results"):
            dfda_json.write_text(r.text, encoding="utf-8")
            res = payload.get("results", [{}])[0]
            subs = sorted(res.get("submissions", []), key=lambda x: x.get("submission_status_date", ""))
            orig_subs = [s for s in subs if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP"]
            suppls = [s for s in subs if s.get("submission_type") == "SUPPL" and s.get("submission_status") == "AP"]
            def _fmt2(s_dt: str) -> str:
                return f"{s_dt[:4]}-{s_dt[4:6]}-{s_dt[6:8]}" if len(s_dt) == 8 else s_dt
            orig_dt = _fmt2(orig_subs[0].get("submission_status_date", "")) if orig_subs else ""
            latest_suppl = _fmt2(suppls[-1].get("submission_status_date", "")) if suppls else ""
            key_suppls = "; ".join(
                f"SUPPL-{s.get('submission_number')}:{_fmt2(s.get('submission_status_date', ''))}"
                for s in suppls if _fmt2(s.get("submission_status_date", "")) >= "2024-01-01"
            )
            return orig_dt, latest_suppl, key_suppls, f"OpenFDA_drugsfda_json(n={n_hits})"
    elif r.status_code != 429:
        payload = r.json() if "json" in r.headers.get("content-type", "").lower() else {}
        n_hits = parse_openfda_count_response(r.status_code, payload, url)
        if n_hits != 0:
            raise RuntimeError(f"Unexpected non-zero count {n_hits} on HTTP {r.status_code} for {url}")

    # Official FDA Drugs@FDA bulk flat-file ZIP fallback on OpenFDA 429
    appl_no = re.sub(r"[^0-9]", "", nda).zfill(6)
    zpath = ensure_drugsatfda_bulk_zip()
    class_lookup: dict[str, str] = {}
    with zipfile.ZipFile(zpath) as zf:
        with zf.open("SubmissionClass_Lookup.txt") as fc:
            for row in csv.DictReader(io.TextIOWrapper(fc, encoding="latin-1"), delimiter="\t"):
                class_lookup[row.get("SubmissionClassCodeID", "")] = row.get("SubmissionClassCodeDescription", "")
        ap_subs: list[tuple[str, str, str, str]] = []
        with zf.open("Submissions.txt") as fs:
            for row in csv.DictReader(io.TextIOWrapper(fs, encoding="latin-1"), delimiter="\t"):
                if row.get("ApplNo", "").zfill(6) == appl_no and row.get("SubmissionStatus") == "AP":
                    dt_s = (row.get("SubmissionStatusDate") or "")[:10]
                    cid = row.get("SubmissionClassCodeID", "")
                    ap_subs.append((row.get("SubmissionType", ""), row.get("SubmissionNo", ""), dt_s, class_lookup.get(cid, "")))
    ap_subs.sort(key=lambda x: x[2])
    orig_s = [s for s in ap_subs if s[0] == "ORIG"]
    suppl_s = [s for s in ap_subs if s[0] == "SUPPL"]
    assert orig_s, f"Missing ORIG approval date in FDA Drugs@FDA bulk ZIP for {brand} ({nda})"
    orig_dt = orig_s[0][2]
    latest_suppl = suppl_s[-1][2] if suppl_s else ""
    recent_notes = "; ".join(f"SUPPL-{s[1]}:{s[2]} ({s[3]})" for s in suppl_s if s[2] >= "2024-09-01")
    return orig_dt, latest_suppl, recent_notes, "FDA_DrugsAtFDA_BulkZIP"


def audit_dailymed_and_drugsfda() -> pd.DataFrame:
    ns = {"hl7": "urn:hl7-org:v3"}
    rows: list[dict[str, Any]] = []

    for item in DAILYMED_SPLS:
        brand = item["brand"]
        setid = item["setid"]
        nda = item["nda"]

        xml_p = DM_DIR / f"{brand}_{setid}.xml"
        meta_p = DM_DIR / f"{brand}_{setid}.meta.json"
        if not xml_p.exists() or xml_p.stat().st_size < 5000:
            r = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml", timeout=60)
            r.raise_for_status()
            xml_p.write_bytes(r.content)
            time.sleep(0.25)
        if not meta_p.exists():
            r = SESSION.get("https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json", params={"setid": setid}, timeout=30)
            r.raise_for_status()
            meta_p.write_text(r.text, encoding="utf-8")
            time.sleep(0.2)

        orig_dt, latest_suppl_dt, recent_suppls, dfda_src = fetch_drugsfda_approval_dates(brand, nda)
        dm_meta_rows = json.loads(meta_p.read_text(encoding="utf-8")).get("data", [])
        dm_meta = dm_meta_rows[0] if dm_meta_rows else {}

        xml_bytes = xml_p.read_bytes()
        root = ET.fromstring(xml_bytes)
        eff_el = root.find("hl7:effectiveTime", ns)
        eff_time = eff_el.attrib.get("value", "") if eff_el is not None else ""

        sec_map: dict[str, str] = {}
        sec5_subtitles: list[str] = []
        for sec in root.findall(".//hl7:section", ns):
            cel = sec.find("hl7:code", ns)
            code = cel.attrib.get("code", "") if cel is not None else ""
            if code:
                txt = " ".join("".join(sec.itertext()).split())
                sec_map[code] = (sec_map.get(code, "") + " " + txt).strip()
            if code == "43685-7":
                for st in sec.findall("./hl7:component/hl7:section/hl7:title", ns):
                    t_str = " ".join("".join(st.itertext()).split())
                    if t_str:
                        sec5_subtitles.append(t_str)

        box = sec_map.get("34066-1", "")
        sec1 = sec_map.get("34067-9", "")
        sec2 = sec_map.get("34068-7", "")
        sec4 = sec_map.get("34070-3", "")
        sec5 = sec_map.get("43685-7", "")
        sec7 = sec_map.get("34073-7", "")
        sec11 = sec_map.get("34089-3", "")
        sec12_3 = sec_map.get("43682-4", "")

        box_low = box.lower()
        s5_sub_low = " | ".join(sec5_subtitles).lower()
        s7_low, s12_low = sec7.lower(), sec12_3.lower()

        rows.append({
            "brand": brand,
            "generic_name": item["generic"],
            "nda": nda,
            "drug_class": item["drug_class"],
            "drugsfda_orig_ap_date": orig_dt,
            "drugsfda_latest_suppl_date": latest_suppl_dt,
            "drugsfda_recent_suppls": recent_suppls,
            "drugsfda_source": dfda_src,
            "dailymed_setid": setid,
            "spl_version": dm_meta.get("spl_version", ""),
            "spl_effective_time": eff_time,
            "dailymed_published_date": dm_meta.get("published_date", ""),
            "full_xml_bytes": len(xml_bytes),
            "boxed_embryo_fetal": "embryo-fetal" in box_low,
            "boxed_hepatotoxicity": "hepatotoxicity" in box_low,
            "active_rems_required": "rems" in box_low,
            "sec5_subsection_titles": " | ".join(sec5_subtitles),
            "sec5_hepatotoxicity": "hepatotox" in s5_sub_low,
            "sec5_rems_subsection": "rems" in s5_sub_low,
            "sec5_embryo_fetal": "embryo-fetal" in s5_sub_low,
            "sec5_fluid_retention": "fluid retention" in s5_sub_low,
            "sec5_hypotension": "hypotension" in s5_sub_low,
            "sec5_aki": "acute kidney" in s5_sub_low,
            "sec5_hyperkalemia": "hyperkalemia" in s5_sub_low,
            "sec5_anemia_hb": ("hemoglobin" in s5_sub_low) or ("hematocrit" in s5_sub_low) or ("anemia" in s5_sub_low) or ("hematological" in s5_sub_low),
            "sec5_pvod": ("veno-occlusive" in s5_sub_low) or ("pvod" in s5_sub_low),
            "sec5_sperm_count": "sperm" in s5_sub_low,
            "sec12_3_cyp3a4": ("cyp3a" in s12_low) or ("cyp3a" in s7_low),
            "sec12_3_bsep_or_oatp": ("bsep" in s12_low) or ("oatp" in s12_low) or ("oatp" in s7_low),
            "sec11_formula_match": (re.search(r"C\s*\d+\s*H\s*\d+[A-Za-z0-9\s]*", sec11).group(0).replace(" ", "") if re.search(r"C\s*\d+\s*H\s*\d+", sec11) else ""),
            "sec2_dosage_excerpt": sec2[:280],
            "sec1_excerpt": sec1[:720],
            "sec5_excerpt": sec5[:360],
        })

    df = pd.DataFrame(rows)
    fil = df[df["brand"] == "FILSPARI"].iloc[0]
    van = df[df["brand"] == "VANRAFIA"].iloc[0]
    let = df[df["brand"] == "LETAIRIS"].iloc[0]
    ops = df[df["brand"] == "OPSUMIT"].iloc[0]
    tra = df[df["brand"] == "TRACLEER"].iloc[0]

    # Live regulatory verification assertions
    assert fil["drugsfda_orig_ap_date"] == "2023-02-17"
    assert "2026-04-13" in str(fil["drugsfda_recent_suppls"]) and "focal segmental glomerulosclerosis" in str(fil["sec1_excerpt"]).lower()
    assert bool(fil["boxed_hepatotoxicity"]) and bool(fil["active_rems_required"]) and bool(fil["sec5_hyperkalemia"]) and bool(fil["sec5_aki"])
    assert van["drugsfda_orig_ap_date"] == "2025-04-02"
    assert not bool(van["boxed_hepatotoxicity"]) and not bool(van["active_rems_required"]) and bool(van["sec5_hepatotoxicity"]) and bool(van["sec5_fluid_retention"])
    assert let["drugsfda_orig_ap_date"] == "2007-06-15" and not bool(let["active_rems_required"]) and bool(let["sec5_anemia_hb"])
    assert ops["drugsfda_orig_ap_date"] == "2013-10-18" and not bool(ops["active_rems_required"])
    assert tra["drugsfda_orig_ap_date"] == "2001-11-20" and bool(tra["boxed_hepatotoxicity"]) and bool(tra["active_rems_required"])

    out = BASE_DIR / "fda_etar_label_comparison.csv"
    df.to_csv(out, index=False)
    print(f"[PASS] Pillar 2A: wrote {out.name} (5 live DailyMed SPL XMLs + official FDA Drugs@FDA dates verified)")
    return df


# ---------------------------------------------------------------------------
# 2. Official FAERS Quarterly ASCII Streaming Parser
# ---------------------------------------------------------------------------
def ensure_faers_zips(faers_dir: Path, quarters: list[str]) -> list[Path]:
    paths: list[Path] = []
    for q in quarters:
        zp = faers_dir / f"faers_ascii_{q}.zip"
        if not zp.exists() or zp.stat().st_size < 1_000_000:
            url = f"https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"
            print(f"Downloading {url} ...")
            with SESSION.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(zp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            time.sleep(0.5)
        paths.append(zp)
    return paths


def _find_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    p_up = prefix.upper()
    for n in zf.namelist():
        base = Path(n).name.upper()
        if base.startswith(p_up) and base.endswith(".TXT"):
            return n
    return None


def stream_faers_archives(zip_paths: list[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    # Pass 1: DELETE files across all quarters
    deleted_caseids: set[str] = set()
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            del_m = _find_member(zf, "DELETE")
            if del_m:
                with zf.open(del_m) as f:
                    for line in f:
                        s = line.decode("latin-1", errors="replace").strip()
                        if s and s[0].isdigit():
                            deleted_caseids.add(s)

    # Pass 2: DEMO files — 3-tier DELETE + latest-(CASEVERSION, PRIMARYID) dedup
    total_demo_rows = 0
    matched_deleted_caseids: set[str] = set()
    removed_demo_rows = 0
    best_by_caseid: dict[str, tuple[int, int, dict[str, Any]]] = {}

    for zp in zip_paths:
        q_lbl = zp.stem.replace("faers_ascii_", "").upper()
        with zipfile.ZipFile(zp) as zf:
            demo_m = _find_member(zf, "DEMO")
            assert demo_m is not None, f"Missing DEMO in {zp.name}"
            with zf.open(demo_m) as f:
                hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                col = {n: i for i, n in enumerate(hdr)}
                i_pid, i_cid, i_ver = col["primaryid"], col["caseid"], col["caseversion"]
                i_ev = col.get("event_dt", -1)
                i_init = col.get("init_fda_dt", -1)
                i_age, i_ac = col.get("age", -1), col.get("age_cod", -1)
                i_sex, i_occp = col.get("sex", -1), col.get("occp_cod", -1)
                i_occr, i_rep = col.get("occr_country", -1), col.get("reporter_country", -1)
                for line in f:
                    parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= max(i_pid, i_cid, i_ver):
                        continue
                    total_demo_rows += 1
                    cid = parts[i_cid].strip()
                    if cid in deleted_caseids:
                        matched_deleted_caseids.add(cid)
                        removed_demo_rows += 1
                        continue
                    pid_str = parts[i_pid].strip()
                    try:
                        pid_int = int(pid_str)
                        ver_int = int(parts[i_ver].strip())
                    except ValueError:
                        continue
                    prev = best_by_caseid.get(cid)
                    if prev is None or (ver_int, pid_int) > (prev[0], prev[1]):
                        occr_raw = parts[i_occr] if 0 <= i_occr < len(parts) else ""
                        rep_raw = parts[i_rep] if 0 <= i_rep < len(parts) else ""
                        rec = {
                            "primaryid": pid_str,
                            "caseid": cid,
                            "quarter": q_lbl,
                            "event_dt_raw": parts[i_ev].strip() if 0 <= i_ev < len(parts) else "",
                            "init_fda_dt_raw": parts[i_init].strip() if 0 <= i_init < len(parts) else "",
                            "init_fda_dt": parse_faers_date(parts[i_init] if 0 <= i_init < len(parts) else ""),
                            "age_yr": parse_age_years(
                                parts[i_age] if 0 <= i_age < len(parts) else "",
                                parts[i_ac] if 0 <= i_ac < len(parts) else "",
                            ),
                            "sex": (parts[i_sex].strip().upper() if 0 <= i_sex < len(parts) else ""),
                            "occp_cod": (parts[i_occp].strip().upper() if 0 <= i_occp < len(parts) else ""),
                            "occr_country_cat": classify_country(occr_raw),
                            "reporter_country_cat": classify_country(rep_raw),
                        }
                        best_by_caseid[cid] = (ver_int, pid_int, rec)

    kept_cases: dict[str, dict[str, Any]] = {v[2]["primaryid"]: v[2] for v in best_by_caseid.values()}
    unique_surviving_cases = len(kept_cases)

    # Pass 3: DRUG files — focal 5 single-agent ERA arms + excluded OPSYNVI FDC / topical audit + co-meds
    target_set = {
        "SPARSENTAN", "ATRASENTAN", "AMBRISENTAN", "MACITENTAN", "BOSENTAN",
        "MACITENTAN_TADALAFIL_FDC", "ERA_TOPICAL_EXCL",
    }
    pid_ps_targets: dict[str, set[str]] = defaultdict(set)
    pid_any_targets: dict[str, set[str]] = defaultdict(set)
    pid_ps_target_seqs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_comed_tags: dict[str, set[str]] = defaultdict(set)
    route_topical_miscoded_ps: dict[str, int] = defaultdict(int)
    raw_ps_drug_rows: dict[str, int] = defaultdict(int)
    nonoral_route_ps: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            drug_m = _find_member(zf, "DRUG")
            assert drug_m is not None
            with zf.open(drug_m) as f:
                hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                col = {n: i for i, n in enumerate(hdr)}
                i_pid, i_seq, i_role, i_dn = col["primaryid"], col["drug_seq"], col["role_cod"], col["drugname"]
                i_pai = col.get("prod_ai", -1)
                i_rt = col.get("route", -1)
                i_df = col.get("dose_form", -1)
                for line in f:
                    parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= i_dn:
                        continue
                    pid = parts[i_pid].strip()
                    if pid not in kept_cases:
                        continue
                    dn = parts[i_dn]
                    pai = parts[i_pai] if 0 <= i_pai < len(parts) else ""
                    rt = parts[i_rt] if 0 <= i_rt < len(parts) else ""
                    dfm = parts[i_df] if 0 <= i_df < len(parts) else ""
                    tags = match_drug_class(dn, pai, rt, dfm)
                    if not tags:
                        continue
                    role = parts[i_role].strip().upper()
                    dseq = parts[i_seq].strip()
                    for tg in tags:
                        if tg in target_set:
                            pid_any_targets[pid].add(tg)
                            if role == "PS":
                                pid_ps_targets[pid].add(tg)
                                pid_ps_target_seqs[pid][tg].add(dseq)
                                raw_ps_drug_rows[tg] += 1
                                rt_clean = rt.strip()
                                rt_up = rt_clean.upper()
                                if rt_up == "TOPICAL":
                                    route_topical_miscoded_ps[tg] += 1
                                elif rt_up and rt_up not in ("ORAL", "ORAL USE", "UNKNOWN"):
                                    nonoral_route_ps[tg][rt_clean] += 1
                        else:
                            pid_comed_tags[pid].add(tg)

    focal_pids = set(pid_any_targets.keys())

    # Pass 4: REAC, INDI, OUTC, THER strictly for focal_pids
    pid_reacs: dict[str, set[str]] = defaultdict(set)
    pid_outc: dict[str, set[str]] = defaultdict(set)
    pid_indi_by_seq: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_indi_all: dict[str, set[str]] = defaultdict(set)
    pid_ther: dict[str, list[tuple[str, dt.date | None, dt.date | None]]] = defaultdict(list)

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            reac_m = _find_member(zf, "REAC")
            if reac_m:
                with zf.open(reac_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_pt = col["primaryid"], col["pt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_pt:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_reacs[pid].add(parts[i_pt].strip().upper())

            indi_m = _find_member(zf, "INDI")
            if indi_m:
                with zf.open(indi_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_seq, i_pt = col["primaryid"], col["indi_drug_seq"], col["indi_pt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_pt:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                cls = classify_indication(parts[i_pt])
                                if cls:
                                    pid_indi_by_seq[pid][parts[i_seq].strip()].add(cls)
                                    pid_indi_all[pid].add(cls)

            outc_m = _find_member(zf, "OUTC")
            if outc_m:
                with zf.open(outc_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_oc = col["primaryid"], col["outc_cod"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_oc:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_outc[pid].add(parts[i_oc].strip().upper())

            ther_m = _find_member(zf, "THER")
            if ther_m:
                with zf.open(ther_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_seq = col["primaryid"], col["dsg_drug_seq"]
                    i_st, i_en = col["start_dt"], col["end_dt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > max(i_st, i_en):
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_ther[pid].append(
                                    (
                                        parts[i_seq].strip(),
                                        parse_faers_date(parts[i_st]),
                                        parse_faers_date(parts[i_en]),
                                    )
                                )

    cases: dict[str, dict[str, Any]] = {}
    for pid in focal_pids:
        rec = dict(kept_cases[pid])
        rec["ps_targets"] = pid_ps_targets.get(pid, set())
        rec["any_targets"] = pid_any_targets.get(pid, set())
        rec["ps_target_seqs"] = pid_ps_target_seqs.get(pid, {})
        rec["comeds"] = pid_comed_tags.get(pid, set())
        rec["reacs"] = pid_reacs.get(pid, set())
        rec["outc"] = pid_outc.get(pid, set())
        rec["indi_by_seq"] = pid_indi_by_seq.get(pid, {})
        rec["indi_all"] = pid_indi_all.get(pid, set())
        rec["ther"] = pid_ther.get(pid, [])
        cases[pid] = rec

    audit = {
        "quarters": ",".join(q.upper() for q in QUARTERS),
        "raw_demo_rows": total_demo_rows,
        "delete_file_unique_caseids": len(deleted_caseids),
        "deleted_caseids_matched_in_demo": len(matched_deleted_caseids),
        "deleted_demo_rows_removed": removed_demo_rows,
        "unique_surviving_cases": unique_surviving_cases,
        "focal_any_role_cases": len(cases),
        "raw_ps_drug_rows": dict(raw_ps_drug_rows),
        "route_topical_miscoded_ps": dict(route_topical_miscoded_ps),
        "nonoral_route_ps": {k: dict(v) for k, v in nonoral_route_ps.items()},
    }
    return cases, audit


PRIMARY_ARMS = ("SPARSENTAN", "ATRASENTAN", "AMBRISENTAN", "MACITENTAN", "BOSENTAN")


def build_ps_cohort_frame(cases: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, int]]:
    rows: list[dict[str, Any]] = []
    overlap_excluded = 0
    dual_era_nonps_coreported_retained = 0
    fdc_excluded = 0
    topical_excluded = 0
    for pid, rec in cases.items():
        ps_t = rec["ps_targets"]
        if not (ps_t & set(PRIMARY_ARMS)):
            if "MACITENTAN_TADALAFIL_FDC" in ps_t:
                fdc_excluded += 1
            if "ERA_TOPICAL_EXCL" in ps_t:
                topical_excluded += 1
            continue
        arms_hit = sorted(ps_t & set(PRIMARY_ARMS))
        if len(arms_hit) > 1:
            overlap_excluded += 1
            continue
        arm = arms_hit[0]
        if len(rec["any_targets"] & set(PRIMARY_ARMS)) > 1:
            dual_era_nonps_coreported_retained += 1
        ps_seqs = rec["ps_target_seqs"].get(arm, set())

        # Strict PS DRUG_SEQ-linked indication classes
        seq_indis: set[str] = set()
        for sq in ps_seqs:
            seq_indis |= rec["indi_by_seq"].get(sq, set())

        row: dict[str, Any] = {
            "primaryid": pid,
            "caseid": rec["caseid"],
            "quarter": rec["quarter"],
            "drug_arm": arm,
            "age_yr": rec["age_yr"] if rec["age_yr"] is not None else np.nan,
            "age_lt18": int(rec["age_yr"] is not None and rec["age_yr"] < 18.0),
            "age_ge18": int(rec["age_yr"] is not None and rec["age_yr"] >= 18.0),
            "age_ge60": int(rec["age_yr"] is not None and rec["age_yr"] >= 60.0),
            "age_missing": int(rec["age_yr"] is None),
            "sex_male": int(rec["sex"] == "M"),
            "sex_female": int(rec["sex"] == "F"),
            "hcp_reporter": int(rec["occp_cod"] in HCP_OCCP_CODES),
            "us_reporter": int(rec["reporter_country_cat"] == "US"),
            "known_nonus_reporter": int(rec["reporter_country_cat"] in {"Known_NonUS", "Supranational_EU"}),
            "occr_country_cat": rec["occr_country_cat"],
            "reporter_country_cat": rec["reporter_country_cat"],
            "indi_seq_glomerular": int("GLOMERULAR" in seq_indis),
            "indi_seq_pah": int("PAH" in seq_indis),
            "indi_seq_ssc_du": int("SSC_DU" in seq_indis),
            "has_sglt2i": int("COMED_SGLT2I" in rec["comeds"]),
            "has_diuretic": int("COMED_DIURETIC" in rec["comeds"]),
            "has_steroid_bud": int("COMED_STEROID_BUD" in rec["comeds"]),
            "has_pde5i": int("COMED_PDE5I" in rec["comeds"]),
            "has_neg_levo": int("NEGCTRL_LEVOTHYROXINE" in rec["comeds"]),
            "has_neg_atorva": int("NEGCTRL_ATORVASTATIN" in rec["comeds"]),
            "has_neg_panto": int("NEGCTRL_PANTOPRAZOLE" in rec["comeds"]),
            "outc_ho": int("HO" in rec["outc"]),
            "outc_de": int("DE" in rec["outc"]),
        }
        reacs = rec["reacs"]
        for ep_name, ep_kind, pts in ENDPOINTS:
            col_key = f"ep__{ep_name}"
            if ep_kind == "Outcome_Flag":
                row[col_key] = int("DE" in rec["outc"])
            else:
                row[col_key] = int(bool(reacs & pts))
        rows.append(row)

    return pd.DataFrame(rows), {
        "dual_ps_overlap_excluded": overlap_excluded,
        "dual_era_nonps_coreported_retained": dual_era_nonps_coreported_retained,
        "opsynvi_fdc_excluded": fdc_excluded,
        "topical_form_excluded": topical_excluded,
    }


def compute_ther_durations(cases: dict[str, dict[str, Any]], ps_df: pd.DataFrame, save_csv: bool = True) -> pd.DataFrame:
    """Strictly PS DRUG_SEQ-linked THER duration forensics (0 FDA_DT fallback; never labeled 'onset')."""
    rows = []
    for arm in PRIMARY_ARMS:
        sub_all = ps_df[ps_df["drug_arm"] == arm]
        sub_gl = sub_all[sub_all["indi_seq_glomerular"] == 1]
        sub_pah = sub_all[sub_all["indi_seq_pah"] == 1]
        for strat_lbl, sdf in [("All_PS_Pooled", sub_all), ("Glomerular_PS_SeqLinked", sub_gl), ("PAH_PS_SeqLinked", sub_pah)]:
            if strat_lbl != "All_PS_Pooled" and len(sdf) < 5:
                continue
            stop_days: list[int] = []
            init_days: list[int] = []
            fda_dt_fallback_count = 0
            n_missing_init_dt_not_backfilled = 0
            for pid in sdf["primaryid"].tolist():
                rec = cases[pid]
                ps_seqs = rec["ps_target_seqs"].get(arm, set())
                init_dt = rec["init_fda_dt"]
                c_stop: list[int] = []
                c_init: list[int] = []
                has_ps_start = False
                for dseq, st_dt, en_dt in rec["ther"]:
                    if dseq not in ps_seqs or st_dt is None:
                        continue
                    has_ps_start = True
                    if en_dt is not None and 0 <= (en_dt - st_dt).days <= 3650:
                        c_stop.append((en_dt - st_dt).days)
                    if init_dt is not None and 0 <= (init_dt - st_dt).days <= 3650:
                        c_init.append((init_dt - st_dt).days)
                if has_ps_start and init_dt is None:
                    n_missing_init_dt_not_backfilled += 1
                if c_stop:
                    stop_days.append(max(c_stop))
                if c_init:
                    init_days.append(max(c_init))

            def _summ(arr: list[int]) -> tuple[int, float, float, float]:
                if not arr:
                    return 0, np.nan, np.nan, np.nan
                a = np.array(arr, dtype=float)
                return len(arr), round(float(np.median(a)), 1), round(float(np.quantile(a, 0.25)), 1), round(float(np.quantile(a, 0.75)), 1)

            ns, ms, q25s, q75s = _summ(stop_days)
            ni, mi, q25i, q75i = _summ(init_days)
            rows.append({
                "drug_arm": arm,
                "stratum": strat_lbl,
                "n_cases_in_stratum": len(sdf),
                "n_with_ps_start_to_stop": ns,
                "start_to_stop_median_days": ms,
                "start_to_stop_iqr_lo": q25s,
                "start_to_stop_iqr_hi": q75s,
                "n_with_ps_start_to_init_fda_dt": ni,
                "start_to_init_fda_dt_median_days": mi,
                "start_to_init_fda_dt_iqr_lo": q25i,
                "start_to_init_fda_dt_iqr_hi": q75i,
                "n_missing_init_fda_dt_not_backfilled": n_missing_init_dt_not_backfilled,
                "fda_dt_fallback_count": fda_dt_fallback_count,
                "fda_dt_fallback_used": bool(fda_dt_fallback_count > 0),
                "duration_epistemology_note": "Strictly PS DRUG_SEQ-linked therapy duration (start-to-stop or start-to-INIT_FDA_DT); NOT adverse-event onset latency",
            })
    df = pd.DataFrame(rows)
    if save_csv:
        df.to_csv(BASE_DIR / "faers_etar_durations.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Embedded Production Unit Tests
# ---------------------------------------------------------------------------
def run_unit_tests() -> None:
    # A. OpenFDA HTTP/JSON error handling
    assert parse_openfda_count_response(200, {"meta": {"results": {"total": 6128}}}, "u") == 6128
    assert parse_openfda_count_response(404, {"error": {"code": "NOT_FOUND", "message": "No matches found!"}}, "u") == 0
    for sc, pl in [
        (404, {"error": {"code": "ENDPOINT_NOT_FOUND", "message": "Invalid endpoint"}}),
        (200, {"meta": {}}),
        (500, {"error": {"code": "SERVER_ERROR", "message": "Boom"}}),
        (429, {"error": {"code": "OVER_RATE_LIMIT", "message": "Rate limit"}}),
    ]:
        try:
            parse_openfda_count_response(sc, pl, "u")
            raise AssertionError("Expected RuntimeError on invalid OpenFDA response")
        except RuntimeError:
            pass

    # B. Whole-token matching + OPSYNVI FDC exclusion + GEL/SOLUTION vs GELATIN CAPSULE + oral-Topical preservation
    assert "SPARSENTAN" in match_drug_class("FILSPARI", "SPARSENTAN", "Topical", "TABLET")
    assert "ATRASENTAN" in match_drug_class("VANRAFIA", "ATRASENTAN HYDROCHLORIDE", "Topical", "TABLET")
    assert "AMBRISENTAN" in match_drug_class("LETAIRIS", "AMBRISENTAN", "ORAL", "GELATIN CAPSULE")
    assert "ERA_TOPICAL_EXCL" not in match_drug_class("LETAIRIS", "AMBRISENTAN", "ORAL", "GELATIN CAPSULE")
    assert "ERA_TOPICAL_EXCL" in match_drug_class("BOSENTAN 1% GEL", "BOSENTAN", "TOPICAL", "GEL")
    assert "ERA_TOPICAL_EXCL" in match_drug_class("BOSENTAN TOPICAL SOLUTION", "BOSENTAN", "TOPICAL", "SOLUTION")
    assert "MACITENTAN" in match_drug_class("OPSUMIT", "MACITENTAN", "ORAL", "TABLET")
    assert "MACITENTAN_TADALAFIL_FDC" in match_drug_class("OPSYNVI", "MACITENTAN\\TADALAFIL", "ORAL", "TABLET")
    assert "MACITENTAN" not in match_drug_class("MACITENTAN\\TADALAFIL", "MACITENTAN\\TADALAFIL", "ORAL", "TABLET")
    assert "BOSENTAN" in match_drug_class("TRACLEER", "BOSENTAN", "ORAL", "TABLET")

    # C. 5-category ISO country classification preserving 'NA' (Namibia)
    assert classify_country("US") == "US"
    assert classify_country("NA") == "Known_NonUS"
    assert classify_country("EU") == "Supranational_EU"
    assert classify_country("COUNTRY NOT SPECIFIED") == "Unknown_Missing"
    for bad in ("ZZ", "XK", "XE", "XG", "XW"):
        assert classify_country(bad) == "Unassigned_or_Invalid"

    # D. End-to-end synthetic 2-quarter FAERS ZIP test
    with tempfile.TemporaryDirectory() as td:
        z1 = Path(td) / "faers_ascii_2025q3.zip"
        z2 = Path(td) / "faers_ascii_2025q4.zip"
        with zipfile.ZipFile(z1, "w") as zf:
            zf.writestr(
                "ASCII/DEMO25Q3.txt",
                "primaryid$caseid$caseversion$event_dt$init_fda_dt$fda_dt$age$age_cod$sex$occp_cod$occr_country$reporter_country\n"
                "1001$100$1$20251015$20251020$20251022$52$YR$M$MD$US$US\n"
                "2001$200$1$20251016$20251025$20251026$44$YR$F$PH$NA$NA\n"
                "3001$300$1$20251017$20251028$20251029$62$YR$F$CN$US$US\n"
                "4001$400$1$20251018$20251030$20251031$49$YR$M$MD$EU$EU\n"
                "5001$500$1$20251019$20251101$20251102$58$YR$F$MD$US$US\n",
            )
            zf.writestr(
                "ASCII/DRUG25Q3.txt",
                "primaryid$caseid$drug_seq$role_cod$drugname$prod_ai$route$dose_form\n"
                "1001$100$1$PS$FILSPARI$SPARSENTAN$Topical$TABLET\n"
                "2001$200$1$PS$VANRAFIA$ATRASENTAN HYDROCHLORIDE$Topical$TABLET\n"
                "3001$300$1$PS$TRACLEER$BOSENTAN$ORAL$TABLET\n"
                "4001$400$1$PS$FILSPARI$SPARSENTAN$ORAL$TABLET\n"
                "4001$400$2$SS$FILSPARI$SPARSENTAN$ORAL$TABLET\n"
                "5001$500$1$PS$OPSYNVI$MACITENTAN\\TADALAFIL$ORAL$TABLET\n",
            )
            zf.writestr("ASCII/REAC25Q3.txt", "primaryid$caseid$pt\n1001$100$HYPOTENSION\n2001$200$OEDEMA PERIPHERAL\n3001$300$DRUG-INDUCED LIVER INJURY\n4001$400$HEADACHE\n5001$500$ANAEMIA\n")
            zf.writestr(
                "ASCII/INDI25Q3.txt",
                "primaryid$caseid$indi_drug_seq$indi_pt\n"
                "1001$100$1$IGA NEPHROPATHY\n"
                "2001$200$1$IGA NEPHROPATHY\n"
                "4001$400$1$IGA NEPHROPATHY\n"
                "4001$400$2$PULMONARY ARTERIAL HYPERTENSION\n"
                "5001$500$1$PULMONARY ARTERIAL HYPERTENSION\n",
            )
            zf.writestr("ASCII/OUTC25Q3.txt", "primaryid$caseid$outc_cod\n1001$100$OT\n")
            zf.writestr(
                "ASCII/THER25Q3.txt",
                "primaryid$caseid$dsg_drug_seq$start_dt$end_dt\n"
                "1001$100$1$20250901$20251001\n"
                "4001$400$1$20250901$20251011\n"
                "4001$400$2$20251005$20251011\n",
            )
        with zipfile.ZipFile(z2, "w") as zf:
            zf.writestr(
                "ASCII/DEMO25Q4.txt",
                "primaryid$caseid$caseversion$event_dt$init_fda_dt$fda_dt$age$age_cod$sex$occp_cod$occr_country$reporter_country\n"
                "1002$100$2$20251015$20251020$20251115$52$YR$M$MD$US$US\n",
            )
            zf.writestr("ASCII/DRUG25Q4.txt", "primaryid$caseid$drug_seq$role_cod$drugname$prod_ai$route$dose_form\n1002$100$1$PS$FILSPARI$SPARSENTAN$Topical$TABLET\n")
            zf.writestr("ASCII/REAC25Q4.txt", "primaryid$caseid$pt\n1002$100$HYPERKALAEMIA\n")
            zf.writestr("ASCII/INDI25Q4.txt", "primaryid$caseid$indi_drug_seq$indi_pt\n1002$100$1$FOCAL SEGMENTAL GLOMERULOSCLEROSIS\n")
            zf.writestr("ASCII/OUTC25Q4.txt", "primaryid$caseid$outc_cod\n1002$100$HO\n")
            zf.writestr("ASCII/THER25Q4.txt", "primaryid$caseid$dsg_drug_seq$start_dt$end_dt\n1002$100$1$20250901$20251001\n")
            zf.writestr("DELETED/DELETE25Q4.txt", "300\n999999\n")

        syn_cases, syn_audit = stream_faers_archives([z1, z2])
        assert syn_audit["delete_file_unique_caseids"] == 2
        assert syn_audit["deleted_caseids_matched_in_demo"] == 1
        assert syn_audit["deleted_demo_rows_removed"] == 1
        assert syn_audit["unique_surviving_cases"] == 4
        assert "1002" in syn_cases and "1001" not in syn_cases and "3001" not in syn_cases
        assert syn_cases["2001"]["occr_country_cat"] == "Known_NonUS"
        assert syn_cases["4001"]["occr_country_cat"] == "Supranational_EU"
        syn_ps, excl = build_ps_cohort_frame(syn_cases)
        assert "5001" not in set(syn_ps["primaryid"]) and excl["opsynvi_fdc_excluded"] == 1
        r4001 = syn_ps[syn_ps["primaryid"] == "4001"].iloc[0]
        assert int(r4001["indi_seq_glomerular"]) == 1 and int(r4001["indi_seq_pah"]) == 0
        syn_dur = compute_ther_durations(syn_cases, syn_ps[syn_ps["primaryid"] == "4001"], save_csv=False)
        s_dur = syn_dur[(syn_dur["drug_arm"] == "SPARSENTAN") & (syn_dur["stratum"] == "All_PS_Pooled")].iloc[0]
        assert float(s_dur["start_to_stop_median_days"]) == 40.0

    print("[PASS] Embedded FAERS production unit tests (3-tier DELETE, dedup, OPSYNVI FDC & GEL/SOLUTION isolation, GELATIN CAPSULE preserved, ISO-2/NA/EU/ZZ, PS DRUG_SEQ INDI+THER, OpenFDA error handling)")


# ---------------------------------------------------------------------------
# 4. Statistics: Exact Fisher + Separation-Pruned Binomial IRLS GLM
# ---------------------------------------------------------------------------
def fisher_or_ci(a: int, b: int, c: int, d: int) -> dict[str, float]:
    _, p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    if a == 0 or b == 0 or c == 0 or d == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_val = (aa * dd) / (bb * cc)
        se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    else:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    ci_lo = math.exp(math.log(or_val) - 1.95996398454 * se)
    ci_hi = math.exp(math.log(or_val) + 1.95996398454 * se)
    prop_exp = a / (a + b) if (a + b) > 0 else np.nan
    prop_ref = c / (c + d) if (c + d) > 0 else np.nan
    return {
        "or": or_val, "ci_lo": ci_lo, "ci_hi": ci_hi, "p": float(p),
        "pct_exp": prop_exp * 100.0, "pct_ref": prop_ref * 100.0,
        "prop_ratio": (prop_exp / prop_ref) if (prop_ref and prop_ref > 0) else np.nan,
    }


def fit_binomial_irls(df: pd.DataFrame, y_col: str, exposure_col: str, covariates: list[str]) -> dict[str, Any]:
    """Tightly converged binomial IRLS GLM (tol=1e-10, pre-fit 2x2 zero-cell & multivariate
    nuisance-covariate separation pruning, NEVER pruning exposure, max |grad| < 1e-6,
    max |beta| < 15.0, max SE < 10.0, post-outcome hospitalization excluded).
    """
    y = df[y_col].to_numpy(dtype=float)
    exp = df[exposure_col].to_numpy(dtype=float)
    if int(y.sum()) < 10 or int(exp.sum()) < 10 or int((1.0 - exp).sum()) < 10:
        return {
            "converged": False, "status": "insufficient_events", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
            "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
            "retained_covariates": "", "pruned_separating_covariates": "", "note": "Insufficient events (<10)",
        }

    e11 = int(((y == 1.0) & (exp == 1.0)).sum())
    e01 = int(((y == 0.0) & (exp == 1.0)).sum())
    e10 = int(((y == 1.0) & (exp == 0.0)).sum())
    e00 = int(((y == 0.0) & (exp == 0.0)).sum())
    if min(e11, e01, e10, e00) == 0:
        return {
            "converged": False, "status": "separated_exposure", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
            "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
            "retained_covariates": "", "pruned_separating_covariates": "", "note": "Primary exposure 2x2 zero cell",
        }

    kept_covs: list[str] = []
    pruned_sep: list[str] = []
    X_cur = np.column_stack([np.ones(len(df), dtype=float), exp])
    cur_rank = int(np.linalg.matrix_rank(X_cur))

    for cov in covariates:
        vals = df[cov].to_numpy(dtype=float)
        if np.std(vals) <= 1e-6:
            continue
        if set(np.unique(vals)).issubset({0.0, 1.0}):
            c11 = int(((y == 1.0) & (vals == 1.0)).sum())
            c01 = int(((y == 0.0) & (vals == 1.0)).sum())
            c10 = int(((y == 1.0) & (vals == 0.0)).sum())
            c00 = int(((y == 0.0) & (vals == 0.0)).sum())
            if min(c11, c01, c10, c00) == 0:
                pruned_sep.append(cov)
                continue
            if vals.sum() < 10 or (len(vals) - vals.sum()) < 10:
                continue
        cand = np.column_stack([X_cur, vals])
        if int(np.linalg.matrix_rank(cand)) <= cur_rank:
            continue
        X_cur = cand
        cur_rank += 1
        kept_covs.append(cov)

    for _ in range(len(kept_covs) + 1):
        X_cols = [exposure_col] + kept_covs
        X = sm.add_constant(df[X_cols].astype(float), has_constant="add")
        try:
            model = sm.GLM(y, X, family=sm.families.Binomial())
            res = model.fit(method="IRLS", maxiter=100, tol=1e-10)
            mu = res.mu
            grad = X.to_numpy(dtype=float).T @ (y - mu)
            max_grad = float(np.max(np.abs(grad)))
            params = res.params
            bse = res.bse
            max_beta = float(np.max(np.abs(params.values)))
            max_se = float(np.max(bse.values))
            nuisance_bad = [
                c for c in kept_covs
                if (not np.isfinite(params[c])) or (not np.isfinite(bse[c])) or abs(float(params[c])) >= 15.0 or float(bse[c]) >= 10.0
            ]
            if nuisance_bad:
                for nb in nuisance_bad:
                    kept_covs.remove(nb)
                    pruned_sep.append(f"{nb}(mv_sep)")
                continue
            exp_beta = float(params[exposure_col])
            exp_se = float(bse[exposure_col])
            exp_p = float(res.pvalues[exposure_col])
            ok = (
                bool(res.converged)
                and np.isfinite(exp_beta)
                and np.isfinite(exp_se)
                and max_grad < 1e-6
                and max_beta < 15.0
                and max_se < 10.0
            )
            if not ok:
                return {
                    "converged": False, "status": "failed_convergence", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
                    "adj_p": np.nan, "max_abs_grad": max_grad, "max_abs_beta": max_beta, "max_se": max_se,
                    "retained_covariates": ";".join(kept_covs), "pruned_separating_covariates": ";".join(pruned_sep),
                    "note": "Failed strict IRLS convergence/separation criteria",
                }
            return {
                "converged": True,
                "status": "converged",
                "adj_or": math.exp(exp_beta),
                "adj_ci_lo": math.exp(exp_beta - 1.95996398454 * exp_se),
                "adj_ci_hi": math.exp(exp_beta + 1.95996398454 * exp_se),
                "adj_p": exp_p,
                "max_abs_grad": max_grad,
                "max_abs_beta": max_beta,
                "max_se": max_se,
                "retained_covariates": ";".join(kept_covs),
                "pruned_separating_covariates": ";".join(pruned_sep),
                "note": "Converged binomial IRLS (post-outcome hospitalization excluded)",
            }
        except Exception as exc:
            if kept_covs:
                pruned_sep.append(f"{kept_covs.pop()}(fit_err)")
                continue
            return {
                "converged": False, "status": "fit_error", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
                "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
                "retained_covariates": "", "pruned_separating_covariates": ";".join(pruned_sep),
                "note": f"Fit error: {exc}",
            }
    return {
        "converged": False, "status": "pruned_out", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
        "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
        "retained_covariates": "", "pruned_separating_covariates": ";".join(pruned_sep),
        "note": "Exhausted covariate pruning",
    }


def run_contrasts_and_combos(ps_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    contrasts = [
        ("Sparsentan_vs_Atrasentan", "SPARSENTAN", "ATRASENTAN"),
        ("Sparsentan_vs_Bosentan", "SPARSENTAN", "BOSENTAN"),
        ("Sparsentan_vs_Macitentan", "SPARSENTAN", "MACITENTAN"),
        ("Sparsentan_vs_Ambrisentan", "SPARSENTAN", "AMBRISENTAN"),
        ("Ambrisentan_vs_Bosentan", "AMBRISENTAN", "BOSENTAN"),
        ("Macitentan_vs_Bosentan", "MACITENTAN", "BOSENTAN"),
        ("Ambrisentan_vs_Macitentan", "AMBRISENTAN", "MACITENTAN"),
    ]
    strata_defs = [
        ("Global_PS", lambda d: d),
        ("HCP_Only", lambda d: d[d["hcp_reporter"] == 1]),
        ("Glomerular_IgAN_FSGS_CKD", lambda d: d[d["indi_seq_glomerular"] == 1]),
        ("PAH_Restricted", lambda d: d[d["indi_seq_pah"] == 1]),
        ("PAH_Adult_Ge18", lambda d: d[(d["indi_seq_pah"] == 1) & (d["age_ge18"] == 1)]),
        ("US_REPORTER", lambda d: d[d["us_reporter"] == 1]),
        ("Known_NonUS_REPORTER", lambda d: d[d["known_nonus_reporter"] == 1]),
    ]

    res_rows: list[dict[str, Any]] = []
    mv_rows: list[dict[str, Any]] = []

    for c_name, exp_arm, ref_arm in contrasts:
        pair_df = ps_df[ps_df["drug_arm"].isin([exp_arm, ref_arm])].copy()
        pair_df["is_exp"] = (pair_df["drug_arm"] == exp_arm).astype(int)

        for s_name, s_fn in strata_defs:
            sub = s_fn(pair_df).copy()
            n_exp = int((sub["is_exp"] == 1).sum())
            n_ref = int((sub["is_exp"] == 0).sum())
            if n_exp < 5 or n_ref < 5:
                continue

            covs = ["age_lt18", "age_ge60", "age_missing", "sex_male", "sex_female", "hcp_reporter", "us_reporter", "has_sglt2i", "has_diuretic"]
            if s_name == "HCP_Only":
                covs = [c for c in covs if c != "hcp_reporter"]
            elif s_name == "PAH_Adult_Ge18":
                covs = [c for c in covs if c not in ("age_lt18", "age_missing")]
            elif s_name in ("US_REPORTER", "Known_NonUS_REPORTER"):
                covs = [c for c in covs if c != "us_reporter"]

            stratum_records = []
            for ep_name, ep_kind, _ in ENDPOINTS:
                ycol = f"ep__{ep_name}"
                a = int(((sub["is_exp"] == 1) & (sub[ycol] == 1)).sum())
                b = n_exp - a
                c = int(((sub["is_exp"] == 0) & (sub[ycol] == 1)).sum())
                d = n_ref - c
                fres = fisher_or_ci(a, b, c, d)
                glm = fit_binomial_irls(sub, ycol, "is_exp", covs)

                stratum_records.append({
                    "contrast": c_name,
                    "exp_arm": exp_arm,
                    "ref_arm": ref_arm,
                    "stratum": s_name,
                    "endpoint": ep_name,
                    "endpoint_kind": ep_kind,
                    "n_exp": n_exp,
                    "events_exp": a,
                    "pct_exp": round(fres["pct_exp"], 2),
                    "n_ref": n_ref,
                    "events_ref": c,
                    "pct_ref": round(fres["pct_ref"], 2),
                    "crude_or": round(fres["or"], 4),
                    "crude_ci_lo": round(fres["ci_lo"], 4),
                    "crude_ci_hi": round(fres["ci_hi"], 4),
                    "fisher_p": fres["p"],
                    "irls_status": glm["status"],
                    "adj_or": round(glm["adj_or"], 4) if np.isfinite(glm["adj_or"]) else np.nan,
                    "adj_ci_lo": round(glm["adj_ci_lo"], 4) if np.isfinite(glm["adj_ci_lo"]) else np.nan,
                    "adj_ci_hi": round(glm["adj_ci_hi"], 4) if np.isfinite(glm["adj_ci_hi"]) else np.nan,
                    "adj_p": glm["adj_p"],
                })
                mv_rows.append({
                    "contrast": c_name,
                    "stratum": s_name,
                    "endpoint": ep_name,
                    "n_total": len(sub),
                    "events_total": a + c,
                    "converged": glm["converged"],
                    "status": glm["status"],
                    "max_abs_grad": glm["max_abs_grad"],
                    "max_abs_beta": glm["max_abs_beta"],
                    "max_se": glm["max_se"],
                    "retained_covariates": glm["retained_covariates"],
                    "pruned_separating_covariates": glm["pruned_separating_covariates"],
                    "note": glm["note"],
                })

            sdf_tmp = pd.DataFrame(stratum_records)
            _, q_crude, _, _ = multipletests(sdf_tmp["fisher_p"].values, method="fdr_bh")
            sdf_tmp["crude_q_bh"] = q_crude
            sdf_tmp["adj_q_bh"] = np.nan
            v_adj = sdf_tmp["adj_p"].notna()
            if v_adj.sum() > 0:
                _, q_adj, _, _ = multipletests(sdf_tmp.loc[v_adj, "adj_p"].values, method="fdr_bh")
                sdf_tmp.loc[v_adj, "adj_q_bh"] = q_adj
            res_rows.extend(sdf_tmp.to_dict(orient="records"))

    # Within-arm co-medication & negative-control calibration (BOTH Global_PS AND indication-restricted!)
    combo_rows: list[dict[str, Any]] = []
    arm_configs = [
        (
            "SPARSENTAN",
            [("Global_PS", lambda d: d), ("Glomerular_IgAN_FSGS_CKD", lambda d: d[d["indi_seq_glomerular"] == 1])],
            [
                ("SGLT2i_Concomitant", "has_sglt2i", "Glomerular_Active_CoMed"),
                ("Loop_Thiazide_Diuretic", "has_diuretic", "Glomerular_Active_CoMed"),
                ("Corticosteroid_Budesonide", "has_steroid_bud", "Glomerular_Active_CoMed"),
                ("NegCtrl_Levothyroxine", "has_neg_levo", "Negative_Control_CoMed"),
                ("NegCtrl_Atorvastatin", "has_neg_atorva", "Negative_Control_CoMed"),
                ("NegCtrl_Pantoprazole", "has_neg_panto", "Negative_Control_CoMed"),
            ],
            [
                "Fluid Retention / Peripheral Oedema [Composite]",
                "Hepatobiliary / DILI [Composite]",
                "Acute Kidney Injury / eGFR Decreased [Composite]",
                "Hypotension / Syncope [Composite]",
                "Hyperkalaemia (Pure PT)",
            ],
        ),
        (
            "MACITENTAN",
            [("Global_PS", lambda d: d), ("PAH_Restricted", lambda d: d[d["indi_seq_pah"] == 1])],
            [
                ("PDE5i_Concomitant", "has_pde5i", "PAH_Active_CoMed"),
                ("Loop_Thiazide_Diuretic", "has_diuretic", "PAH_Active_CoMed"),
                ("NegCtrl_Levothyroxine", "has_neg_levo", "Negative_Control_CoMed"),
                ("NegCtrl_Atorvastatin", "has_neg_atorva", "Negative_Control_CoMed"),
                ("NegCtrl_Pantoprazole", "has_neg_panto", "Negative_Control_CoMed"),
            ],
            [
                "Fluid Retention / Peripheral Oedema [Composite]",
                "Hepatobiliary / DILI [Composite]",
                "Anaemia / Haemoglobin Decreased [Composite]",
                "Hypotension / Syncope [Composite]",
                "Dyspnoea / Heart Failure Worsening [Composite]",
            ],
        ),
        (
            "AMBRISENTAN",
            [("Global_PS", lambda d: d), ("PAH_Restricted", lambda d: d[d["indi_seq_pah"] == 1])],
            [
                ("PDE5i_Concomitant", "has_pde5i", "PAH_Active_CoMed"),
                ("Loop_Thiazide_Diuretic", "has_diuretic", "PAH_Active_CoMed"),
                ("NegCtrl_Levothyroxine", "has_neg_levo", "Negative_Control_CoMed"),
                ("NegCtrl_Atorvastatin", "has_neg_atorva", "Negative_Control_CoMed"),
                ("NegCtrl_Pantoprazole", "has_neg_panto", "Negative_Control_CoMed"),
            ],
            [
                "Fluid Retention / Peripheral Oedema [Composite]",
                "Hepatobiliary / DILI [Composite]",
                "Anaemia / Haemoglobin Decreased [Composite]",
                "Hypotension / Syncope [Composite]",
                "Dyspnoea / Heart Failure Worsening [Composite]",
            ],
        ),
    ]

    for arm, c_strata, c_exposures, c_eps in arm_configs:
        arm_all = ps_df[ps_df["drug_arm"] == arm].copy()
        for c_strat, cs_fn in c_strata:
            adf = cs_fn(arm_all).copy()
            if len(adf) < 15:
                continue
            for exp_lbl, exp_col, role in c_exposures:
                n1 = int((adf[exp_col] == 1).sum())
                n0 = int((adf[exp_col] == 0).sum())
                if n1 < 5 or n0 < 5:
                    continue
                covs = ["age_lt18", "age_ge60", "age_missing", "sex_male", "sex_female", "hcp_reporter", "us_reporter"]
                for ep in c_eps:
                    ycol = f"ep__{ep}"
                    a = int(((adf[exp_col] == 1) & (adf[ycol] == 1)).sum())
                    b = n1 - a
                    c = int(((adf[exp_col] == 0) & (adf[ycol] == 1)).sum())
                    d = n0 - c
                    fres = fisher_or_ci(a, b, c, d)
                    glm = fit_binomial_irls(adf, ycol, exp_col, covs)
                    combo_rows.append({
                        "drug_arm": arm,
                        "stratum": c_strat,
                        "comed_exposure": exp_lbl,
                        "comed_role": role,
                        "endpoint": ep,
                        "n_with_comed": n1,
                        "events_with_comed": a,
                        "pct_with_comed": round(fres["pct_exp"], 2),
                        "n_without_comed": n0,
                        "events_without_comed": c,
                        "pct_without_comed": round(fres["pct_ref"], 2),
                        "crude_or": round(fres["or"], 4),
                        "crude_ci_lo": round(fres["ci_lo"], 4),
                        "crude_ci_hi": round(fres["ci_hi"], 4),
                        "fisher_p": fres["p"],
                        "irls_status": glm["status"],
                        "adj_or": round(glm["adj_or"], 4) if np.isfinite(glm["adj_or"]) else np.nan,
                        "adj_ci_lo": round(glm["adj_ci_lo"], 4) if np.isfinite(glm["adj_ci_lo"]) else np.nan,
                        "adj_ci_hi": round(glm["adj_ci_hi"], 4) if np.isfinite(glm["adj_ci_hi"]) else np.nan,
                        "adj_p": glm["adj_p"],
                    })

    res_df = pd.DataFrame(res_rows)
    mv_df = pd.DataFrame(mv_rows)
    combo_df = pd.DataFrame(combo_rows)
    if len(combo_df) > 0:
        combo_df["crude_q_bh"] = np.nan
        combo_df["adj_q_bh"] = np.nan
        for (_, _), grp_idx in combo_df.groupby(["drug_arm", "stratum"]).groups.items():
            m = combo_df.index.isin(grp_idx)
            _, qc, _, _ = multipletests(combo_df.loc[m, "fisher_p"].values, method="fdr_bh")
            combo_df.loc[m, "crude_q_bh"] = qc
            va = m & combo_df["adj_p"].notna()
            if va.sum() > 0:
                _, qa, _, _ = multipletests(combo_df.loc[va, "adj_p"].values, method="fdr_bh")
                combo_df.loc[va, "adj_q_bh"] = qa

    res_df.to_csv(BASE_DIR / "faers_etar_results.csv", index=False)
    mv_df.to_csv(BASE_DIR / "faers_etar_multivariable_audit.csv", index=False)
    combo_df.to_csv(BASE_DIR / "faers_etar_combo_benchmark.csv", index=False)
    return res_df, mv_df, combo_df


def write_cohort_audit(audit: dict[str, Any], ps_df: pd.DataFrame, excl: dict[str, int]) -> pd.DataFrame:
    rows = []
    for arm in PRIMARY_ARMS:
        sub = ps_df[ps_df["drug_arm"] == arm]
        ages = sub["age_yr"].dropna()
        q_counts = sub["quarter"].value_counts().to_dict()
        q_str = "; ".join(f"{k}:{v}" for k, v in sorted(q_counts.items()))
        rows.append({
            "drug_arm": arm,
            "quarters": audit["quarters"],
            "faers_unique_surviving_cases": audit["unique_surviving_cases"],
            "raw_demo_rows": audit["raw_demo_rows"],
            "delete_unique_caseids": audit["delete_file_unique_caseids"],
            "deleted_caseids_matched_demo": audit["deleted_caseids_matched_in_demo"],
            "deleted_demo_rows_removed": audit["deleted_demo_rows_removed"],
            "dual_ps_overlap_excluded": excl["dual_ps_overlap_excluded"],
            "dual_era_nonps_coreported_retained": excl["dual_era_nonps_coreported_retained"],
            "opsynvi_fdc_excluded": excl["opsynvi_fdc_excluded"],
            "topical_form_excluded": excl["topical_form_excluded"],
            "n_ps_exclusive": len(sub),
            "n_hcp": int(sub["hcp_reporter"].sum()),
            "pct_hcp": round(sub["hcp_reporter"].mean() * 100.0, 1) if len(sub) else np.nan,
            "n_us_reporter": int(sub["us_reporter"].sum()),
            "pct_us_reporter": round(sub["us_reporter"].mean() * 100.0, 1) if len(sub) else np.nan,
            "n_known_nonus_reporter": int(sub["known_nonus_reporter"].sum()),
            "n_glomerular_ps_seq": int(sub["indi_seq_glomerular"].sum()),
            "pct_glomerular_ps_seq": round(sub["indi_seq_glomerular"].mean() * 100.0, 1) if len(sub) else np.nan,
            "n_pah_ps_seq": int(sub["indi_seq_pah"].sum()),
            "pct_pah_ps_seq": round(sub["indi_seq_pah"].mean() * 100.0, 1) if len(sub) else np.nan,
            "n_ssc_du_ps_seq": int(sub["indi_seq_ssc_du"].sum()),
            "n_with_sglt2i": int(sub["has_sglt2i"].sum()),
            "n_with_diuretic": int(sub["has_diuretic"].sum()),
            "n_with_steroid_bud": int(sub["has_steroid_bud"].sum()),
            "n_with_pde5i": int(sub["has_pde5i"].sum()),
            "n_age_known": int(len(ages)),
            "pct_age_missing": round(sub["age_missing"].mean() * 100.0, 1) if len(sub) else np.nan,
            "n_age_lt18": int(sub["age_lt18"].sum()),
            "pct_age_lt18_of_known": round((sub["age_lt18"].sum() / max(1, len(ages))) * 100.0, 1) if len(ages) else np.nan,
            "median_age_yr": round(float(ages.median()), 1) if len(ages) else np.nan,
            "pct_female_known": round((sub["sex_female"].sum() / max(1, sub["sex_female"].sum() + sub["sex_male"].sum())) * 100.0, 1),
            "raw_ps_drug_rows": audit["raw_ps_drug_rows"].get(arm, 0),
            "route_topical_miscoded_rows": audit["route_topical_miscoded_ps"].get(arm, 0),
            "nonoral_other_route_rows": "; ".join(f"{k}:{v}" for k, v in sorted(audit["nonoral_route_ps"].get(arm, {}).items())),
            "quarter_distribution": q_str,
        })
    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "faers_etar_cohort_audit.csv", index=False)
    return df


def main() -> None:
    run_unit_tests()
    audit_dailymed_and_drugsfda()
    zips = ensure_faers_zips(FAERS_DIR, QUARTERS)
    cases, audit = stream_faers_archives(zips)
    ps_df, excl = build_ps_cohort_frame(cases)
    cohort_df = write_cohort_audit(audit, ps_df, excl)
    compute_ther_durations(cases, ps_df, save_csv=True)
    res_df, _, combo_df = run_contrasts_and_combos(ps_df)

    print(f"\n[PASS] Pillar 2B: FAERS N={audit['unique_surviving_cases']:,} surviving unique cases | PS exclusive arms={len(ps_df):,} | OPSYNVI FDC excluded={excl['opsynvi_fdc_excluded']}")
    print("\n=== Cohort Audit ===")
    print(cohort_df[["drug_arm", "n_ps_exclusive", "pct_hcp", "pct_us_reporter", "pct_glomerular_ps_seq", "pct_pah_ps_seq", "n_with_sglt2i", "n_with_pde5i", "median_age_yr", "quarter_distribution"]].to_string(index=False))

    print("\n=== Key Contrasts (Global_PS, Glomerular_IgAN_FSGS_CKD, PAH_Restricted, PAH_Adult_Ge18) ===")
    for cname in ["Sparsentan_vs_Atrasentan", "Sparsentan_vs_Bosentan", "Sparsentan_vs_Ambrisentan", "Sparsentan_vs_Macitentan", "Ambrisentan_vs_Bosentan", "Macitentan_vs_Bosentan", "Ambrisentan_vs_Macitentan"]:
        sub = res_df[(res_df["contrast"] == cname) & (res_df["stratum"].isin(["Global_PS", "Glomerular_IgAN_FSGS_CKD", "PAH_Restricted", "PAH_Adult_Ge18"]))]
        sig = sub[sub["endpoint"].str.contains("Hepatobiliary|Transaminases|Fluid Retention|Oedema Peripheral|Anaemia|Hypotension|Kidney|Hyperkalaemia|Nasal|Headache|Fatal")]
        print(f"\n--- {cname} ---")
        print(sig[["stratum", "endpoint", "n_exp", "events_exp", "pct_exp", "n_ref", "events_ref", "pct_ref", "crude_or", "adj_or", "adj_ci_lo", "adj_ci_hi", "adj_p", "adj_q_bh", "irls_status"]].to_string(index=False))

    print("\n=== Within-Arm Sparsentan Co-Medication & Negative-Control Calibration ===")
    sp_c = combo_df[combo_df["drug_arm"] == "SPARSENTAN"]
    print(sp_c[["stratum", "comed_exposure", "endpoint", "n_with_comed", "events_with_comed", "pct_with_comed", "pct_without_comed", "crude_or", "adj_or", "adj_ci_lo", "adj_ci_hi", "adj_q_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
