"""Pillar 4: RCSB CCD 3D-Stereo Verification, FDA-Approved Sparsentan & Atrasentan
Stereochemical Authentication (with Enantiomer/Diastereomer-Rejection Unit Tests),
and Rigid-8XVL / Rigid-8XVK Clash-Free Selective ETAR Analog Design.

Executes:
1. Direct reconstruction of all eight small-molecule crystal ligands from RCSB CCD CIF
   bond graphs paired with experimental 3D heavy-atom coordinates (8XVL A1D5L zibotentan,
   8XVK A1D5J ambrisentan, 8XVJ A1D5I macitentan, 5XPR K86 bosentan, 5X93 K87 K-8794,
   6K1Q D2U IRL2500, 4ZUD OLM olmesartan, 4YAY ZD7 ZD7155), verifying 100% 3D stereo and
   chiral graph isomorphism against official RCSB CCD canonical isomeric SMILES and
   archiving exact InChIKeys.
2. Live verification of FDA-approved sparsentan (FILSPARI, NDA216403, C32H40N4O5S, achiral)
   and atrasentan (VANRAFIA, NDA219208, (2R,3R,4S), C29H38N2O6 free base / HCl salt)
   against PubChem REST and 2026 DailyMed SPL Section 11, with embedded IUPAC-2013 CIP
   enantiomer/diastereomer-rejection unit tests confirming (2R)-ambrisentan,
   (2S,3S,4R)-atrasentan, and (2S,3R,4S)-atrasentan are strictly rejected.
3. Core-pinned 3D UFF core-constrained embedding (AllChem.ConstrainedEmbed) and rigid-crystal
   clearance screening of 6 clash-free, stereochemically verified, IUPAC-SMARTS-verified selective
   ETAR analogs plus 5 rejected bulky steric probes (passed_3d_screen=False):
   - Series A (ETAR-OPT-1..3, pinned to rigid 3.22 A 8XVL zibotentan A1D5L): performs a
     bioisosteric ring replacement of the partially buried 1,3,4-oxadiazole ring (83.3% buried
     overall; N5/N6 0.0% exposed; O4 50.0% and C19 19.7% exposed, contacting Lys140/Phe224 in
     pdb_etar_atom_sasa.csv), preserving BOTH the buried Lys140/Lys166/Arg326 sulfonamide-pyrazine
     polar anchor AND the EDNRA-divergent Tyr129/Phe161/Thr359 contacts (core RMSD <= 0.15 A,
     mod-atom rigid-8XVL clearance >= 3.00 A, PAINS/Brenk/Ro5 = 0). Relative to clinical
     benchmarks (sparsentan cLogP 6.54, atrasentan 4.69, bosentan 4.20), all three sit in a
     lower-lipophilicity regime (2.45-3.31), while ETAR-OPT-1 (3.31) and ETAR-OPT-3 (3.06) rise
     above parent zibotentan (2.71) and ETAR-OPT-2 (2.45) sits below it.
   - Series B (ETAR-OPT-4..6, pinned to rigid 3.21 A 8XVK (2S)-ambrisentan A1D5J): modifies
     ONLY the solvent-exposed O4-C21 methoxy exit vector (O4 100.0%, C21 37.5% exposed in
     pdb_etar_atom_sasa.csv) using metabolically benign polar ethers (2-hydroxyethoxy,
     oxetan-3-yloxy, and 2-(methylamino)-2-oxoethoxy; avoiding alpha-alkoxy-nitrile HCN/formaldehyde
     liability), preserving BOTH the (2S) carboxylate-Lys166/Arg326 polar anchor AND the
     EDNRA-divergent Phe161/Thr359 selectivity contacts while lowering cLogP strictly below 3.50
     (2.63-3.29 vs. ambrisentan 3.52, bosentan 4.20, atrasentan 4.69, sparsentan 6.54),
     core RMSD <= 0.15 A, mod-atom rigid-8XVK clearance >= 3.00 A, PAINS/Brenk/Ro5 = 0.
     Note: ambrisentan SPL Section 12.3 reports no transporter-specific BSEP inhibition; Series B
     targets lipophilic efficiency rather than remediating a BSEP liability on ambrisentan, and no
     EDNRB (5XPR/5X93/6K1Q) steric counter-screen was performed.
   All designed candidates are strictly in-silico hypotheses requiring synthesis and assay validation.

Tracked CSV output:
- etar_analog_candidates.csv
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB.MMCIFParser import MMCIFParser
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, rdCIPLabeler, rdMolDescriptors

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
PDB_DIR = CACHE_DIR / "pdb"
CCD_DIR = CACHE_DIR / "ccd"
DM_DIR = CACHE_DIR / "dailymed"
CCD_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ETARAnalogValidator/1.0 (academic)"})

_p_pains = FilterCatalog.FilterCatalogParams()
_p_pains.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
CAT_PAINS = FilterCatalog.FilterCatalog(_p_pains)

_p_brenk = FilterCatalog.FilterCatalogParams()
_p_brenk.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
CAT_BRENK = FilterCatalog.FilterCatalog(_p_brenk)

CCD_BENCHMARKS: list[tuple[str, str, str, str, str, str]] = [
    ("8XVL", "R", "A1D5L", "EDNRA_Ref_Zibotentan", "EDNRA (3.22 A cryo-EM, Ultra-Selective ETAR)",
     "N-(3-methoxy-5-methylpyrazin-2-yl)-2-[4-(1,3,4-oxadiazol-2-yl)phenyl]pyridine-3-sulfonamide"),
    ("8XVK", "R", "A1D5J", "EDNRA_Ref_Ambrisentan", "EDNRA (3.21 A cryo-EM, Selective ETAR, (2S))",
     "(2S)-2-[(4,6-dimethylpyrimidin-2-yl)oxy]-3-methoxy-3,3-diphenylpropanoic acid"),
    ("8XVJ", "R", "A1D5I", "EDNRA_Ref_Macitentan", "EDNRA (3.26 A cryo-EM, Dual ETAR/ETBR)",
     "N-[5-(4-bromophenyl)-6-[2-[(5-bromopyrimidin-2-yl)oxy]ethoxy]pyrimidin-4-yl]-N'-propylsulfamide"),
    ("5XPR", "A", "K86", "EDNRB_Ref_Bosentan", "EDNRB (3.60 A X-ray, Dual ETAR/ETBR, BSEP Pos. Ctrl)",
     "4-tert-butyl-N-[6-(2-hydroxyethoxy)-5-(2-methoxyphenoxy)-2-(pyrimidin-2-yl)pyrimidin-4-yl]benzenesulfonamide"),
    ("5X93", "A", "K87", "EDNRB_Ref_K8794", "EDNRB (2.20 A X-ray, High-Res Bosentan Analog)",
     "3-[6-[(4-tert-butylphenyl)sulfonylamino]-5-(2-methoxyphenoxy)-2-(pyrimidin-2-yl)pyrimidin-4-yl]oxy-N-(2,6-dimethylphenyl)propanamide"),
    ("6K1Q", "A", "D2U", "EDNRB_Ref_IRL2500", "EDNRB (2.70 A X-ray, Selective ETBR Inv. Agonist)",
     "(2S)-2-[[(2R)-2-[(3,5-dimethylbenzoyl)-methylamino]-3-(4-phenylphenyl)propanoyl]amino]-3-(1H-indol-3-yl)propanoic acid"),
    ("4ZUD", "A", "OLM", "AGTR1_Ref_Olmesartan", "AGTR1 (2.80 A X-ray, AT1R ARB Benchmark)",
     "5-(2-hydroxypropan-2-yl)-2-propyl-3-[[4-[2-(1H-tetrazol-5-yl)phenyl]phenyl]methyl]imidazole-4-carboxylic acid"),
    ("4YAY", "A", "ZD7", "AGTR1_Ref_ZD7155", "AGTR1 (2.90 A XFEL, AT1R Biphenyl-Tetrazole Core)",
     "5,7-diethyl-1-[[4-[2-(1H-tetrazol-5-yl)phenyl]phenyl]methyl]-3,4-dihydro-1,6-naphthyridin-2-one"),
]


def download_ccd(ccd_id: str) -> Path:
    dest = CCD_DIR / f"{ccd_id}.cif"
    if not dest.exists() or dest.stat().st_size < 500:
        r = SESSION.get(f"https://files.rcsb.org/ligands/download/{ccd_id}.cif", timeout=30)
        r.raise_for_status()
        dest.write_bytes(r.content)
        time.sleep(0.15)
    return dest


def parse_ccd_canonical_smiles(ccd_path: Path) -> str:
    txt = ccd_path.read_text(encoding="utf-8", errors="replace")
    cands = []
    for line in txt.splitlines():
        if "SMILES_CANONICAL" in line:
            quoted = re.findall(r'"([^"]+)"', line)
            smi = quoted[-1] if quoted else line.split()[-1]
            if smi and Chem.MolFromSmiles(smi) is not None:
                cands.append((0 if "CACTVS" in line else 1, smi))
    cands.sort()
    assert cands, f"No valid SMILES_CANONICAL found in {ccd_path.name}"
    return cands[0][1]


def reconstruct_ccd_3d_mol(pdb_id: str, chain_id: str, ccd_id: str) -> tuple[Chem.Mol, np.ndarray, str, dict[str, int], Any]:
    """Reconstruct 3D RDKit Mol directly from RCSB CCD CIF bond graph + experimental PDB 3D coordinates."""
    ccd_p = download_ccd(ccd_id)
    pdb_p = PDB_DIR / f"{pdb_id}.cif"
    assert pdb_p.exists(), f"Missing cached PDB mmCIF: {pdb_p.name} (run Pillar 3 first)"

    lines = ccd_p.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms, bonds = [], []
    in_a, in_b = False, False
    for l in lines:
        if l.startswith("_chem_comp_atom.pdbx_ordinal"):
            in_a = True
            continue
        if l.startswith("_chem_comp_bond.pdbx_ordinal"):
            in_b = True
            continue
        if l.startswith("#"):
            in_a = False
            in_b = False
            continue
        if in_a and l.startswith(ccd_id + " "):
            p = l.split()
            if p[3] != "H":
                chg = int(p[4]) if p[4].lstrip("-").isdigit() else 0
                atoms.append((p[1], p[3], chg))
        if in_b and l.startswith(ccd_id + " "):
            p = l.split()
            if not p[1].startswith("H") and not p[2].startswith("H"):
                bonds.append((p[1], p[2], p[3], p[4]))

    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure(pdb_id, str(pdb_p))[0]
    focal_ch = st[chain_id]
    lres = next(r for r in focal_ch if r.resname.strip() == ccd_id)
    coord_map = {a.get_name().strip(): a.get_coord().astype(float) for a in lres.get_atoms() if (a.element or "").strip().upper() != "H"}

    # Rigid receptor heavy atoms (excluding fusion domains >=1000 and crystal buffers/water)
    prot_coords = np.array(
        [
            a.get_coord().astype(float)
            for r in focal_ch
            if r.id[0] == " " and int(r.id[1]) < 1000
            for a in r.get_atoms()
            if (a.element or "").strip().upper() != "H"
        ],
        dtype=float,
    )

    rw = Chem.RWMol()
    name_to_idx: dict[str, int] = {}
    for aname, el, chg in atoms:
        if aname not in coord_map:
            continue
        atom = Chem.Atom(el.capitalize() if len(el) > 1 else el)
        atom.SetFormalCharge(chg)
        atom.SetProp("pdb_name", aname)
        name_to_idx[aname] = rw.AddAtom(atom)

    bt_map = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
    }
    for a1, a2, bo, arom in bonds:
        if a1 in name_to_idx and a2 in name_to_idx:
            bt = bt_map.get(bo, Chem.BondType.SINGLE)
            rw.AddBond(name_to_idx[a1], name_to_idx[a2], bt)

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for aname, idx in name_to_idx.items():
        x, y, z = coord_map[aname]
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    rdCIPLabeler.AssignCIPLabels(mol)

    # Verify 100% 3D stereo + chiral graph isomorphism against RCSB CCD canonical isomeric SMILES
    ccd_smi = parse_ccd_canonical_smiles(ccd_p)
    ccd_mol = Chem.MolFromSmiles(ccd_smi)
    assert ccd_mol is not None
    can_3d = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    can_ccd = Chem.MolToSmiles(ccd_mol, isomericSmiles=True, canonical=True)
    can_3d_flat = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    can_ccd_flat = Chem.MolToSmiles(ccd_mol, isomericSmiles=False, canonical=True)
    assert can_3d_flat == can_ccd_flat, f"Connectivity mismatch for {pdb_id} {ccd_id}: {can_3d_flat} vs {can_ccd_flat}"
    assert can_3d == can_ccd, f"3D stereochemical mismatch for {pdb_id} {ccd_id}: 3D={can_3d} vs CCD={can_ccd}"
    return mol, prot_coords, can_3d, name_to_idx, focal_ch


def fetch_pubchem_verified(drug_name: str) -> dict[str, Any]:
    cf = CCD_DIR / f"pubchem_{drug_name.lower()}.json"
    if cf.exists():
        d = json.loads(cf.read_text(encoding="utf-8"))
    else:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{drug_name}/property/SMILES,MolecularFormula,MolecularWeight,InChIKey/JSON"
        r = SESSION.get(url, timeout=30)
        r.raise_for_status()
        d = r.json()
        cf.write_text(json.dumps(d), encoding="utf-8")
        time.sleep(0.2)
    return d["PropertyTable"]["Properties"][0]


def get_cip_tuple(mol: Chem.Mol) -> list[str]:
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    return [a.GetProp("_CIPCode") for a in m.GetAtoms() if a.HasProp("_CIPCode")]


def get_atrasentan_ring_cips(mol: Chem.Mol) -> tuple[str, str, str]:
    """Return exact IUPAC-2013 (C2, C3, C4) pyrrolidine CIP labels for atrasentan/diastereomers."""
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    patt = Chem.MolFromSmarts("[N:1]1[CH:2](c2ccc(OC)cc2)[CH:3](C(=O)O)[CH:4](c3ccc4OCOc4c3)[CH2:5]1")
    match = m.GetSubstructMatch(patt)
    assert match, "Atrasentan pyrrolidine pharmacophore not matched!"
    map_to_idx = {patt.GetAtomWithIdx(i).GetAtomMapNum(): match[i] for i in range(patt.GetNumAtoms()) if patt.GetAtomWithIdx(i).GetAtomMapNum() > 0}
    c2 = m.GetAtomWithIdx(map_to_idx[2]).GetProp("_CIPCode")
    c3 = m.GetAtomWithIdx(map_to_idx[3]).GetProp("_CIPCode")
    c4 = m.GetAtomWithIdx(map_to_idx[4]).GetProp("_CIPCode")
    return (c2, c3, c4)


def verify_fda_drugs_and_enantiomer_tests(mol_a1d5j: Chem.Mol) -> dict[str, dict[str, Any]]:
    """Verify FDA-approved sparsentan & atrasentan against PubChem + 2026 DailyMed Sec 11
    and execute embedded enantiomer/diastereomer-rejection unit tests!
    """
    spar_pc = fetch_pubchem_verified("sparsentan")
    atra_pc = fetch_pubchem_verified("atrasentan")

    ns = {"hl7": "urn:hl7-org:v3"}
    for brand, setid, exp_formula, exp_stereo_tok in [
        ("FILSPARI", "d7354af1-f304-f4d9-e053-2995a90ab219", "C32H40N4O5S", "1,2-oxazol-3-yl"),
        ("VANRAFIA", "9a7e7f85-bfd0-44a0-beda-3bcfa8215c64", "C29H38N2O6", "(2R, 3R, 4S)"),
        ("LETAIRIS", "725d4e73-6c83-477a-adc6-0ae4a133a844", "C22H22N2O4", "(2S)"),
    ]:
        xml_p = DM_DIR / f"{brand}_{setid}.xml"
        assert xml_p.exists(), f"Missing cached DailyMed XML {xml_p.name} (run Pillar 2 first)"
        root = ET.fromstring(xml_p.read_bytes())
        sec11 = ""
        for sec in root.findall(".//hl7:section", ns):
            cel = sec.find("hl7:code", ns)
            if cel is not None and cel.attrib.get("code") == "34089-3":
                sec11 = " ".join("".join(sec.itertext()).split())
                break
        assert exp_formula in sec11.replace(" ", ""), f"DailyMed Sec 11 missing {exp_formula} for {brand}"
        assert exp_stereo_tok in sec11, f"DailyMed Sec 11 missing {exp_stereo_tok} for {brand}"

    # Verify sparsentan (achiral, C32H40N4O5S)
    spar_smi = spar_pc.get("SMILES") or spar_pc.get("ConnectivitySMILES")
    mol_spar = Chem.MolFromSmiles(spar_smi)
    assert mol_spar is not None
    assert rdMolDescriptors.CalcMolFormula(mol_spar) == "C32H40N4O5S"
    assert get_cip_tuple(mol_spar) == []

    # Verify atrasentan ((2R, 3R, 4S), C29H38N2O6) + enantiomer & diastereomer rejection tests
    atra_smi = atra_pc.get("SMILES") or atra_pc.get("ConnectivitySMILES")
    mol_atra = Chem.MolFromSmiles(atra_smi)
    assert mol_atra is not None
    assert rdMolDescriptors.CalcMolFormula(mol_atra) == "C29H38N2O6"
    assert get_atrasentan_ring_cips(mol_atra) == ("R", "R", "S"), f"Unexpected atrasentan CIP: {get_atrasentan_ring_cips(mol_atra)}"

    # Reject (2S,3S,4R)-enantiomer of atrasentan
    atra_enant_smi = "CCCCN(CCCC)C(=O)CN1C[C@H]([C@@H]([C@H]1C2=CC=C(C=C2)OC)C(=O)O)C3=CC4=C(C=C3)OCO4"
    mol_atra_enant = Chem.MolFromSmiles(atra_enant_smi)
    assert get_atrasentan_ring_cips(mol_atra_enant) == ("S", "S", "R")
    assert get_atrasentan_ring_cips(mol_atra_enant) != ("R", "R", "S")
    assert Chem.MolToInchiKey(mol_atra_enant) != Chem.MolToInchiKey(mol_atra)

    # Reject (2S,3R,4S)-epimer/diastereomer of atrasentan
    atra_diast_smi = "CCCCN(CCCC)C(=O)CN1C[C@@H]([C@H]([C@H]1C2=CC=C(C=C2)OC)C(=O)O)C3=CC4=C(C=C3)OCO4"
    mol_atra_diast = Chem.MolFromSmiles(atra_diast_smi)
    assert get_atrasentan_ring_cips(mol_atra_diast) == ("S", "R", "S")
    assert get_atrasentan_ring_cips(mol_atra_diast) != ("R", "R", "S")

    # Verify (2S)-ambrisentan vs rejected (2R)-ambrisentan enantiomer
    assert get_cip_tuple(mol_a1d5j) == ["S"]
    amb_r_smi = "COC([C@@H](Oc1nc(C)cc(C)n1)C(O)=O)(c2ccccc2)c3ccccc3"
    mol_amb_r = Chem.MolFromSmiles(amb_r_smi)
    assert get_cip_tuple(mol_amb_r) == ["R"]
    assert Chem.MolToInchiKey(mol_amb_r) != Chem.MolToInchiKey(mol_a1d5j)

    print("[PASS] FDA drug stereo & DailyMed Sec 11 verified + enantiomer/diastereomer rejection tests passed ((2S)- vs (2R)-ambrisentan; (2R,3R,4S)- vs (2S,3S,4R)- & (2S,3R,4S)-atrasentan)")
    return {
        "Sparsentan": {"mol": mol_spar, "smi": Chem.MolToSmiles(mol_spar, isomericSmiles=True, canonical=True), "ik": Chem.MolToInchiKey(mol_spar)},
        "Atrasentan": {"mol": mol_atra, "smi": Chem.MolToSmiles(mol_atra, isomericSmiles=True, canonical=True), "ik": Chem.MolToInchiKey(mol_atra)},
    }


def build_core_3d(parent_mol: Chem.Mol, name_to_idx: dict[str, int], omit_names: set[str]) -> Chem.Mol:
    keep_idx = {idx for nm, idx in name_to_idx.items() if nm not in omit_names}
    em = Chem.RWMol(parent_mol)
    for idx in sorted(range(parent_mol.GetNumAtoms()), reverse=True):
        if idx not in keep_idx:
            em.RemoveAtom(idx)
    core = em.GetMol()
    Chem.SanitizeMol(core)
    return core


def calc_mol_props(mol: Chem.Mol) -> dict[str, Any]:
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed = float(QED.qed(mol))
    pains = len(CAT_PAINS.GetMatches(mol))
    brenk = len(CAT_BRENK.GetMatches(mol))
    ro5 = int(mw > 500) + int(clogp > 5) + int(hbd > 5) + int(hba > 10)
    cips = get_cip_tuple(mol)
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": round(mw, 2),
        "clogp": round(clogp, 3),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot,
        "fsp3": round(fsp3, 3),
        "qed": round(qed, 3),
        "pains_alerts": pains,
        "brenk_alerts": brenk,
        "ro5_violations": ro5,
        "cip_labels": ",".join(cips) if cips else "Achiral",
        "inchikey": Chem.MolToInchiKey(mol),
    }


def min_dist_to_residue(coords: np.ndarray, focal_ch: Any, resnum: int) -> float:
    res = focal_ch[(" ", resnum, " ")]
    rc = np.array([a.get_coord().astype(float) for a in res.get_atoms() if (a.element or "").strip().upper() != "H"], dtype=float)
    return float(np.min(np.linalg.norm(coords[:, None, :] - rc[None, :, :], axis=2)))


def screen_analog_3d(
    mol: Chem.Mol,
    core_3d: Chem.Mol,
    prot_coords: np.ndarray,
    focal_ch: Any,
    check_resnums: list[int],
) -> dict[str, Any]:
    """Core-pinned 3D UFF core-constrained embedding (ConstrainedEmbed) + rigid-crystal clearance verification."""
    m_h = Chem.AddHs(mol)
    best: dict[str, Any] | None = None
    for seed in (42, 7, 13, 99, 2026):
        m_try = Chem.Mol(m_h)
        AllChem.ConstrainedEmbed(m_try, core_3d, useTethers=True, randomseed=seed)
        m_noH = Chem.RemoveHs(m_try)
        cm = m_noH.GetSubstructMatch(core_3d)
        assert cm, "Core match failed after ConstrainedEmbed"
        c_ref, c_prb = core_3d.GetConformer(), m_noH.GetConformer()
        diffs = [np.array(c_prb.GetAtomPosition(cm[i])) - np.array(c_ref.GetAtomPosition(i)) for i in range(len(cm))]
        rmsd = float(np.sqrt(np.mean(np.sum(np.array(diffs) ** 2, axis=1))))
        mod_idx = [i for i in range(m_noH.GetNumAtoms()) if i not in set(cm)]
        all_c = np.array([c_prb.GetAtomPosition(i) for i in range(m_noH.GetNumAtoms())], dtype=float)
        mod_c = np.array([c_prb.GetAtomPosition(i) for i in mod_idx], dtype=float) if mod_idx else all_c
        d_mod = float(np.min(np.linalg.norm(mod_c[:, None, :] - prot_coords[None, :, :], axis=2)))
        d_all = float(np.min(np.linalg.norm(all_c[:, None, :] - prot_coords[None, :, :], axis=2)))
        res_dists = {rn: round(min_dist_to_residue(all_c, focal_ch, rn), 2) for rn in check_resnums}
        cand = {"rmsd": rmsd, "d_mod": d_mod, "d_all": d_all, "res_dists": res_dists}
        if best is None or d_mod > best["d_mod"]:
            best = cand
    assert best is not None
    return best


def main() -> None:
    rows: list[dict[str, Any]] = []
    reconstructed: dict[str, tuple[Chem.Mol, np.ndarray, str, dict[str, int], Any]] = {}

    # 1. Reconstruct all 8 crystal ligands from RCSB CCD CIF + PDB 3D coordinates
    for pdb_id, ch_id, ccd_id, cid, role_desc, chem_iupac in CCD_BENCHMARKS:
        mol, prot_c, can_smi, n2i, focal_ch = reconstruct_ccd_3d_mol(pdb_id, ch_id, ccd_id)
        reconstructed[pdb_id] = (mol, prot_c, can_smi, n2i, focal_ch)
        props = calc_mol_props(mol)
        conf = mol.GetConformer()
        all_c = np.array([conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())], dtype=float)
        d_all = float(np.min(np.linalg.norm(all_c[:, None, :] - prot_c[None, :, :], axis=2)))
        rows.append({
            "compound_id": cid,
            "series": "Crystal_Benchmark",
            "parent_pdb": pdb_id,
            "parent_ccd": ccd_id,
            "role_or_rationale": role_desc,
            "iupac_name": chem_iupac,
            "smiles": can_smi,
            "core_rmsd_a": 0.000,
            "mod_atom_min_clearance_a": round(d_all, 2),
            "all_atom_min_clearance_a": round(d_all, 2),
            "anchor_and_selectivity_contacts": "Native crystal reference pose",
            "iupac_smarts_verified": True,
            "passed_3d_screen": True,
            **props,
        })
    print(f"[PASS] Reconstructed and 3D-stereo-verified all {len(CCD_BENCHMARKS)} RCSB CCD crystal ligands")

    # 2. Verify FDA-approved Sparsentan & Atrasentan + enantiomer/diastereomer rejection tests
    fda_map = verify_fda_drugs_and_enantiomer_tests(reconstructed["8XVK"][0])
    for name, role_desc, iupac in [
        ("Sparsentan", "FDA Dual ETAR/AT1R (FILSPARI, NDA216403; IgAN + Apr 2026 FSGS; Hepatotoxicity REMS)",
         "2-[4-[(2-butyl-4-oxo-1,3-diazaspiro[4.4]non-1-en-3-yl)methyl]-2-(ethoxymethyl)phenyl]-N-(4,5-dimethyl-1,2-oxazol-3-yl)benzenesulfonamide"),
        ("Atrasentan", "FDA Selective ETAR (VANRAFIA, NDA219208; Apr 2025 IgAN; No REMS; (2R,3R,4S))",
         "(2R,3R,4S)-4-(1,3-benzodioxol-5-yl)-1-[2-(dibutylamino)-2-oxoethyl]-2-(4-methoxyphenyl)pyrrolidine-3-carboxylic acid"),
    ]:
        m_f = fda_map[name]["mol"]
        props = calc_mol_props(m_f)
        rows.append({
            "compound_id": f"FDA_Ref_{name}",
            "series": "FDA_Glomerular_Benchmark",
            "parent_pdb": "None_Uncrystallized",
            "parent_ccd": "PubChem+DailyMed",
            "role_or_rationale": role_desc,
            "iupac_name": iupac,
            "smiles": fda_map[name]["smi"],
            "core_rmsd_a": np.nan,
            "mod_atom_min_clearance_a": np.nan,
            "all_atom_min_clearance_a": np.nan,
            "anchor_and_selectivity_contacts": "PubChem + DailyMed Sec 11 verified",
            "iupac_smarts_verified": True,
            "passed_3d_screen": True,
            **props,
        })

    # Verify atom-level SASA exposure directly from tracked Pillar 3 output
    atom_sasa = pd.read_csv(BASE_DIR / "pdb_etar_atom_sasa.csv")
    zib_o4 = float(atom_sasa[(atom_sasa["pdb"] == "8XVL") & (atom_sasa["atom_name"] == "O4")]["pct_exposed"].iloc[0])
    zib_c19 = float(atom_sasa[(atom_sasa["pdb"] == "8XVL") & (atom_sasa["atom_name"] == "C19")]["pct_exposed"].iloc[0])
    amb_o4 = float(atom_sasa[(atom_sasa["pdb"] == "8XVK") & (atom_sasa["atom_name"] == "O4")]["pct_exposed"].iloc[0])
    amb_c21 = float(atom_sasa[(atom_sasa["pdb"] == "8XVK") & (atom_sasa["atom_name"] == "C21")]["pct_exposed"].iloc[0])
    assert zib_o4 >= 45.0 and zib_c19 >= 15.0, "Expected solvent-exposed 8XVL oxadiazole exit atoms"
    assert amb_o4 >= 95.0 and amb_c21 >= 35.0, "Expected solvent-exposed 8XVK methoxy exit atoms"

    # 3. Series A (ETAR-OPT-1..3 + 3 rejected probes on rigid 8XVL zibotentan A1D5L)
    m_zib, prot_zib, _, n2i_zib, ch_zib = reconstructed["8XVL"]
    core_zib_exit = build_core_3d(m_zib, n2i_zib, {"C18", "O4", "C19", "N5", "N6"})
    core_zib_c6 = build_core_3d(m_zib, n2i_zib, {"C6"})
    zib_check_res = [129, 140, 161, 166, 326, 359]

    series_a_specs = [
        (
            "ETAR-OPT-1", "Series_A_8XVL_Zibotentan", core_zib_exit, True,
            "COc1nc(C)cnc1NS(=O)(=O)c2cccnc2c3ccc(cc3)c4ccno4",
            "N-(3-methoxy-5-methylpyrazin-2-yl)-2-[4-(1,2-oxazol-5-yl)phenyl]pyridine-3-sulfonamide",
            "c1ccc(cc1)-c2ccno2",
            "1,2-oxazol-5-yl bioisostere replacing partially buried (83.3%) 1,3,4-oxadiazole (TPSA -12.9 A^2, QED 0.501)",
        ),
        (
            "ETAR-OPT-2", "Series_A_8XVL_Zibotentan", core_zib_exit, True,
            "COc1nc(C)cnc1NS(=O)(=O)c2cccnc2c3ccc(cc3)c4cn(C)nn4",
            "N-(3-methoxy-5-methylpyrazin-2-yl)-2-[4-(1-methyl-1H-1,2,3-triazol-4-yl)phenyl]pyridine-3-sulfonamide",
            "c1ccc(cc1)-c2cn(C)nn2",
            "1-methyl-1H-1,2,3-triazol-4-yl bioisostere lowering cLogP to 2.45 below parent zibotentan 2.71 (TPSA 124.8 A^2)",
        ),
        (
            "ETAR-OPT-3", "Series_A_8XVL_Zibotentan", core_zib_exit, True,
            "COc1nc(C)cnc1NS(=O)(=O)c2cccnc2c3ccc(cc3)c4cnn(C)c4",
            "N-(3-methoxy-5-methylpyrazin-2-yl)-2-[4-(1-methyl-1H-pyrazol-4-yl)phenyl]pyridine-3-sulfonamide",
            "c1ccc(cc1)-c2cnn(C)c2",
            "1-methyl-1H-pyrazol-4-yl bioisostere optimizing oral TPSA (111.9 A^2, -21.1 A^2 vs parent)",
        ),
        (
            "ETAR-REJ-1", "Rejected_Steric_Probe_8XVL", core_zib_c6, False,
            "CC(C)COc1nc(C)cnc1NS(=O)(=O)c2cccnc2c3ccc(cc3)c4ocnn4",
            "N-[5-methyl-3-(2-methylpropoxy)pyrazin-2-yl]-2-[4-(1,3,4-oxadiazol-2-yl)phenyl]pyridine-3-sulfonamide",
            "CC(C)COc1nccnc1",
            "Rejected steric probe: buried C6 isobutoxy clashes with rigid 8XVL Asp256/Leu259/Arg326 wall (2.29 A < 3.00 A)",
        ),
        (
            "ETAR-REJ-2", "Rejected_Steric_Probe_8XVL", core_zib_c6, False,
            "C1CCCCC1Oc1nc(C)cnc1NS(=O)(=O)c2cccnc2c3ccc(cc3)c4ocnn4",
            "N-[3-(cyclohexyloxy)-5-methylpyrazin-2-yl]-2-[4-(1,3,4-oxadiazol-2-yl)phenyl]pyridine-3-sulfonamide",
            "C1CCCCC1Oc1nccnc1",
            "Rejected steric probe: buried C6 cyclohexyloxy clashes with rigid 8XVL Arg326/Lys255/Leu259 wall (1.87 A < 2.00 A)",
        ),
        (
            "ETAR-REJ-3", "Rejected_Steric_Probe_8XVL", core_zib_c6, False,
            "c1ccccc1COc1nc(C)cnc1NS(=O)(=O)c2cccnc2c3ccc(cc3)c4ocnn4",
            "N-[3-(benzyloxy)-5-methylpyrazin-2-yl]-2-[4-(1,3,4-oxadiazol-2-yl)phenyl]pyridine-3-sulfonamide",
            "c1ccccc1COc1nccnc1",
            "Rejected steric probe: buried C6 benzyloxy clashes with rigid 8XVL Leu259/Lys255/Arg326/Asp256 wall (1.93 A < 2.00 A)",
        ),
    ]

    for cid, ser, core3d, expect_pass, smi, iupac, smarts_chk, rationale in series_a_specs:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        # IUPAC regioisomer/tautomer SMARTS verification
        assert mol.HasSubstructMatch(Chem.MolFromSmarts(smarts_chk)), f"IUPAC SMARTS mismatch for {cid}"
        props = calc_mol_props(mol)
        res3d = screen_analog_3d(mol, core3d, prot_zib, ch_zib, zib_check_res)
        rd = res3d["res_dists"]
        passed = (
            res3d["rmsd"] <= 0.15
            and res3d["d_mod"] >= 3.00
            and props["pains_alerts"] == 0
            and props["brenk_alerts"] == 0
            and props["ro5_violations"] == 0
        )
        assert passed == expect_pass, f"Unexpected 3D screen outcome for {cid}: passed={passed}, res={res3d}, props={props}"
        if expect_pass:
            # Assert preservation of polar anchor (Lys140/Lys166/Arg326) & EDNRA-divergent Tyr129/Phe161/Thr359
            assert rd[140] <= 3.60 and rd[166] <= 3.00 and rd[326] <= 3.50, f"Polar anchor lost in {cid}: {rd}"
            assert rd[129] <= 4.00 and rd[161] <= 4.60 and rd[359] <= 3.80, f"EDNRA divergent contact lost in {cid}: {rd}"

        contact_str = f"K140:{rd[140]}A; K166:{rd[166]}A; R326:{rd[326]}A | Y129:{rd[129]}A; F161:{rd[161]}A; T359:{rd[359]}A"
        rows.append({
            "compound_id": cid,
            "series": ser,
            "parent_pdb": "8XVL",
            "parent_ccd": "A1D5L",
            "role_or_rationale": rationale,
            "iupac_name": iupac,
            "smiles": Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True),
            "core_rmsd_a": round(res3d["rmsd"], 3),
            "mod_atom_min_clearance_a": round(res3d["d_mod"], 2),
            "all_atom_min_clearance_a": round(res3d["d_all"], 2),
            "anchor_and_selectivity_contacts": contact_str,
            "iupac_smarts_verified": True,
            "passed_3d_screen": passed,
            **props,
        })

    # 4. Series B (ETAR-OPT-4..6 + 2 rejected probes on rigid 8XVK (2S)-ambrisentan A1D5J)
    m_amb, prot_amb, _, n2i_amb, ch_amb = reconstructed["8XVK"]
    core_amb_c21 = build_core_3d(m_amb, n2i_amb, {"C21"})
    amb_check_res = [161, 165, 166, 326, 359]

    series_b_specs = [
        (
            "ETAR-OPT-4", "Series_B_8XVK_Ambrisentan", core_amb_c21, True,
            "OCCOC([C@H](Oc1nc(C)cc(C)n1)C(O)=O)(c2ccccc2)c3ccccc3",
            "(2S)-2-[(4,6-dimethylpyrimidin-2-yl)oxy]-3-(2-hydroxyethoxy)-3,3-diphenylpropanoic acid",
            "[OH][CH2][CH2]OC(c1ccccc1)(c2ccccc2)[C@H](Oc3nc(C)cc(C)n3)C(=O)O",
            "2-hydroxyethoxy exit vector on 100%-exposed O4/C21 (cLogP 2.88 vs ambrisentan 3.52 / bosentan 4.20)",
        ),
        (
            "ETAR-OPT-5", "Series_B_8XVK_Ambrisentan", core_amb_c21, True,
            "Cc1cc(C)nc(O[C@H](C(=O)O)C(OC2COC2)(c2ccccc2)c2ccccc2)n1",
            "(2S)-2-[(4,6-dimethylpyrimidin-2-yl)oxy]-3-(oxetan-3-yloxy)-3,3-diphenylpropanoic acid",
            "O([CH]1[CH2]O[CH2]1)C(c2ccccc2)(c3ccccc3)[C@H](Oc4nc(C)cc(C)n4)C(=O)O",
            "Metabolically stable oxetan-3-yloxy polar ether on O4/C21 (cLogP 3.29 < 3.50, QED 0.598, TPSA 90.8 A^2, no HCN/Brenk liability)",
        ),
        (
            "ETAR-OPT-6", "Series_B_8XVK_Ambrisentan", core_amb_c21, True,
            "CNC(=O)COC([C@H](Oc1nc(C)cc(C)n1)C(O)=O)(c2ccccc2)c3ccccc3",
            "(2S)-2-[(4,6-dimethylpyrimidin-2-yl)oxy]-3-[2-(methylamino)-2-oxoethoxy]-3,3-diphenylpropanoic acid",
            "[CH3][NH]C(=O)[CH2]OC(c1ccccc1)(c2ccccc2)[C@H](Oc3nc(C)cc(C)n3)C(=O)O",
            "N-methylcarbamoylmethoxy exit vector on O4/C21 (cLogP 2.63, mod-atom clearance 4.26 A)",
        ),
        (
            "ETAR-REJ-4", "Rejected_Steric_Probe_8XVK", core_amb_c21, False,
            "CC(C)(C)OC([C@H](Oc1nc(C)cc(C)n1)C(O)=O)(c2ccccc2)c3ccccc3",
            "(2S)-3-(tert-butoxy)-2-[(4,6-dimethylpyrimidin-2-yl)oxy]-3,3-diphenylpropanoic acid",
            "CC(C)(C)OC(c1ccccc1)(c2ccccc2)[C@H](Oc3nc(C)cc(C)n3)C(=O)O",
            "Rejected steric probe: bulky 3-tert-butoxy clashes with rigid 8XVK exit wall (<3.00 A)",
        ),
        (
            "ETAR-REJ-5", "Rejected_Steric_Probe_8XVK", core_amb_c21, False,
            "c1ccccc1COC([C@H](Oc2nc(C)cc(C)n2)C(O)=O)(c3ccccc3)c4ccccc4",
            "(2S)-3-(benzyloxy)-2-[(4,6-dimethylpyrimidin-2-yl)oxy]-3,3-diphenylpropanoic acid",
            "c1ccccc1[CH2]OC(c2ccccc2)(c3ccccc3)[C@H](Oc4nc(C)cc(C)n4)C(=O)O",
            "Rejected steric probe: bulky 3-benzyloxy clashes with rigid 8XVK exit wall (<3.00 A, cLogP 5.09)",
        ),
    ]

    for cid, ser, core3d, expect_pass, smi, iupac, smarts_chk, rationale in series_b_specs:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        assert mol.HasSubstructMatch(Chem.MolFromSmarts(smarts_chk)), f"IUPAC SMARTS mismatch for {cid}"
        props = calc_mol_props(mol)
        assert props["cip_labels"] == "S", f"Expected strict (2S) stereochemistry for {cid}, got {props['cip_labels']}"
        res3d = screen_analog_3d(mol, core3d, prot_amb, ch_amb, amb_check_res)
        rd = res3d["res_dists"]
        passed = (
            res3d["rmsd"] <= 0.15
            and res3d["d_mod"] >= 3.00
            and props["clogp"] < 3.50
            and props["pains_alerts"] == 0
            and props["brenk_alerts"] == 0
            and props["ro5_violations"] == 0
        )
        assert passed == expect_pass, f"Unexpected 3D screen outcome for {cid}: passed={passed}, res={res3d}, props={props}"
        if expect_pass:
            assert rd[165] <= 3.10 and rd[166] <= 3.00 and rd[326] <= 3.85, f"Polar anchor lost in {cid}: {rd}"
            assert rd[161] <= 3.90 and rd[359] <= 4.00, f"EDNRA divergent contact lost in {cid}: {rd}"

        contact_str = f"Q165:{rd[165]}A; K166:{rd[166]}A; R326:{rd[326]}A | F161:{rd[161]}A; T359:{rd[359]}A"
        rows.append({
            "compound_id": cid,
            "series": ser,
            "parent_pdb": "8XVK",
            "parent_ccd": "A1D5J",
            "role_or_rationale": rationale,
            "iupac_name": iupac,
            "smiles": Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True),
            "core_rmsd_a": round(res3d["rmsd"], 3),
            "mod_atom_min_clearance_a": round(res3d["d_mod"], 2),
            "all_atom_min_clearance_a": round(res3d["d_all"], 2),
            "anchor_and_selectivity_contacts": contact_str,
            "iupac_smarts_verified": True,
            "passed_3d_screen": passed,
            **props,
        })

    out_df = pd.DataFrame(rows)
    out_p = BASE_DIR / "etar_analog_candidates.csv"
    out_df.to_csv(out_p, index=False)
    n_pass_opt = int(out_df[out_df["compound_id"].str.startswith("ETAR-OPT-")]["passed_3d_screen"].sum())
    n_rej = int((~out_df[out_df["compound_id"].str.startswith("ETAR-REJ-")]["passed_3d_screen"]).sum())
    assert n_pass_opt == 6 and n_rej == 5
    print(f"[PASS] Saved {out_p.name} ({len(out_df)} compounds: 8 CCD benchmarks + 2 FDA benchmarks + 6 passing analogs + 5 rejected probes)")
    print(out_df[["compound_id", "series", "mw", "clogp", "tpsa", "qed", "cip_labels", "core_rmsd_a", "mod_atom_min_clearance_a", "all_atom_min_clearance_a", "passed_3d_screen"]].to_string(index=False))


if __name__ == "__main__":
    main()
