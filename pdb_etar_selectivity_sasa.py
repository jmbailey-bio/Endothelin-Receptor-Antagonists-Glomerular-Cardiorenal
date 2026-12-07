"""Pillar 3: Ten-Structure Tri-Receptor (EDNRA, EDNRB, AGTR1) 160-Point Shrake-Rupley
SASA Ablation, Coordinate-Verified Construct Mutation Audit, Cross-Receptor Pocket
Jaccard Overlap, and Human Mendelian Variant 3D Proximity.

Analyzes 10 live-fetched RCSB PDB mmCIF structures (2015-2024) under a unified
160-point Fibonacci-sphere Shrake-Rupley SASA algorithm (1.40 A probe, heavy atoms only;
excluding crystal lipids/buffers CLR/OLC/PO4/SO4/HOH/NAG and engineered BRIL/T4L fusion
domains >=1000 while quantifying partner-chain/fusion ablation separately):

- EDNRA (P25101, 427 aa, PMID 39075075):
  * 8XVL (3.22 A cryo-EM, A1D5L zibotentan, ultra-selective ETAR)
  * 8XVK (3.21 A cryo-EM, A1D5J ambrisentan, selective ETAR)
  * 8XVJ (3.26 A cryo-EM, A1D5I macitentan, dual ETAR/ETBR)
  * 8XVI (3.32 A cryo-EM, Chain T native Endothelin-1 21-aa peptide)
- EDNRB (P24530, 442 aa):
  * 5XPR (3.60 A X-ray, PMID 28805809, K86 bosentan, dual ETAR/ETBR)
  * 5X93 (2.20 A X-ray, PMID 28805809, K87 K-8794 high-res bosentan analog)
  * 6K1Q (2.70 A X-ray, PMID 31263780, D2U IRL2500 selective ETBR inverse agonist)
  * 8XVH (3.26 A cryo-EM, PMID 39075075, Chain T native Endothelin-1 21-aa peptide)
- AGTR1 (P30556, 359 aa):
  * 4ZUD (2.80 A X-ray, PMID 26420482, OLM olmesartan)
  * 4YAY (2.90 A XFEL X-ray, PMID 25913193, ZD7 ZD7155)

Tracked CSV outputs:
- pdb_etar_sasa_summary.csv
- pdb_etar_atom_sasa.csv
- pdb_etar_pocket_contacts.csv
- pdb_etar_variants_distance.csv
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio import Align
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB.MMCIFParser import MMCIFParser

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
PDB_DIR = CACHE_DIR / "pdb"
VAR_DIR = CACHE_DIR / "variants"
PDB_DIR.mkdir(parents=True, exist_ok=True)
VAR_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "ETARTriReceptorSASA/1.0 (academic)"})

VDW_RADII: dict[str, float] = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "FE": 1.40,
    "ZN": 1.39, "MG": 1.73, "SE": 1.90,
}
PROBE_RADIUS = 1.40
N_SPHERE_PTS = 160

EXCLUDED_HETS = frozenset({
    "HOH", "CLR", "OLC", "PO4", "SO4", "NAG", "GOL", "EDO", "PEG", "DMS",
    "ACT", "NA", "K", "CL", "MG", "CA", "ZN", "MPD", "BOG", "LMG", "CHS",
})

STRUCT_SPECS: list[dict[str, Any]] = [
    {"pdb": "8XVL", "receptor": "EDNRA", "uniprot": "P25101", "chain": "R", "lig_type": "HET", "lig": "A1D5L", "lig_name": "Zibotentan (Ultra-Selective ETAR)", "method": "Cryo-EM", "res": 3.22, "rel": "2024-08-28", "pmid": "39075075"},
    {"pdb": "8XVK", "receptor": "EDNRA", "uniprot": "P25101", "chain": "R", "lig_type": "HET", "lig": "A1D5J", "lig_name": "Ambrisentan (Selective ETAR)", "method": "Cryo-EM", "res": 3.21, "rel": "2024-08-28", "pmid": "39075075"},
    {"pdb": "8XVJ", "receptor": "EDNRA", "uniprot": "P25101", "chain": "R", "lig_type": "HET", "lig": "A1D5I", "lig_name": "Macitentan (Dual ETAR/ETBR)", "method": "Cryo-EM", "res": 3.26, "rel": "2024-08-28", "pmid": "39075075"},
    {"pdb": "8XVI", "receptor": "EDNRA", "uniprot": "P25101", "chain": "R", "lig_type": "PEPTIDE", "lig": "T", "lig_name": "Endothelin-1 (Native 21-aa Peptide)", "method": "Cryo-EM", "res": 3.32, "rel": "2024-08-28", "pmid": "39075075"},
    {"pdb": "5XPR", "receptor": "EDNRB", "uniprot": "P24530", "chain": "A", "lig_type": "HET", "lig": "K86", "lig_name": "Bosentan (Dual ETAR/ETBR)", "method": "X-ray", "res": 3.60, "rel": "2017-08-16", "pmid": "28805809"},
    {"pdb": "5X93", "receptor": "EDNRB", "uniprot": "P24530", "chain": "A", "lig_type": "HET", "lig": "K87", "lig_name": "K-8794 (High-Res Bosentan Analog)", "method": "X-ray", "res": 2.20, "rel": "2017-08-16", "pmid": "28805809"},
    {"pdb": "6K1Q", "receptor": "EDNRB", "uniprot": "P24530", "chain": "A", "lig_type": "HET", "lig": "D2U", "lig_name": "IRL2500 (Selective ETBR Inv. Agonist)", "method": "X-ray", "res": 2.70, "rel": "2019-07-17", "pmid": "31263780"},
    {"pdb": "8XVH", "receptor": "EDNRB", "uniprot": "P24530", "chain": "R", "lig_type": "PEPTIDE", "lig": "T", "lig_name": "Endothelin-1 (Native 21-aa Peptide)", "method": "Cryo-EM", "res": 3.26, "rel": "2024-08-28", "pmid": "39075075"},
    {"pdb": "4ZUD", "receptor": "AGTR1", "uniprot": "P30556", "chain": "A", "lig_type": "HET", "lig": "OLM", "lig_name": "Olmesartan (AT1R ARB Benchmark)", "method": "X-ray", "res": 2.80, "rel": "2015-10-07", "pmid": "26420482"},
    {"pdb": "4YAY", "receptor": "AGTR1", "uniprot": "P30556", "chain": "A", "lig_type": "HET", "lig": "ZD7", "lig_name": "ZD7155 (AT1R Biphenyl-Tetrazole Core)", "method": "XFEL", "res": 2.90, "rel": "2015-04-22", "pmid": "25913193"},
]

# Orthogonal pocket region definitions (canonical UniProt numbering; R1 > R2 > R3 > R4 strictly disjoint)
R1_POLAR_ANCHOR: dict[str, frozenset[int]] = {
    "EDNRA": frozenset({140, 165, 166, 255, 326}),          # Lys140, Gln165, Lys166, Lys255, Arg326
    "EDNRB": frozenset({161, 181, 182, 273, 343}),          # Lys161, Gln181, Lys182, Lys273, Arg343
    "AGTR1": frozenset({35, 84, 167, 199}),                 # Tyr35, Trp84, Arg167, Lys199
}

R3_ECL2_AND_SWITCH: dict[str, frozenset[int]] = {
    "EDNRA": frozenset(set(range(220, 248)) | {319, 322, 323, 348, 352}),   # ECL2 beta-hairpin + Trp319/Leu322/His323/Leu348/Tyr352
    "EDNRB": frozenset(set(range(236, 264)) | {336, 339, 340, 365, 369}),   # ECL2 beta-hairpin + Trp336/Leu339/His340/Leu365/Tyr369
    "AGTR1": frozenset(set(range(168, 191)) | {253, 256, 285, 288, 292}),   # ECL2 lid (Cys180/Phe182) + Trp253/His256/Pro285/Ile288/Tyr292
}


def fibonacci_sphere(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


UNIT_SPHERE = fibonacci_sphere(N_SPHERE_PTS)

# Exact International Tables Vol. A fractional symmetry operators for the 5 X-ray space groups
CRYSTAL_SG_OPS: dict[str, list[Any]] = {
    "P 32 2 1": [
        lambda x, y, z: (x, y, z),
        lambda x, y, z: (-y, x - y, z + 2.0 / 3.0),
        lambda x, y, z: (-x + y, -x, z + 1.0 / 3.0),
        lambda x, y, z: (y, x, -z),
        lambda x, y, z: (x - y, -y, -z + 2.0 / 3.0),
        lambda x, y, z: (-x, -x + y, -z + 1.0 / 3.0),
    ],
    "C 2 2 21": [
        (lambda x, y, z, fn=fn, sx=sx, sy=sy: (fn(x, y, z)[0] + sx, fn(x, y, z)[1] + sy, fn(x, y, z)[2]))
        for sx, sy in ((0.0, 0.0), (0.5, 0.5))
        for fn in (
            lambda x, y, z: (x, y, z),
            lambda x, y, z: (-x, -y, z + 0.5),
            lambda x, y, z: (-x, y, -z + 0.5),
            lambda x, y, z: (x, -y, -z),
        )
    ],
    "I 4 2 2": [
        (lambda x, y, z, fn=fn, sx=sx, sy=sy, sz=sz: (fn(x, y, z)[0] + sx, fn(x, y, z)[1] + sy, fn(x, y, z)[2] + sz))
        for sx, sy, sz in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
        for fn in (
            lambda x, y, z: (x, y, z),
            lambda x, y, z: (-x, -y, z),
            lambda x, y, z: (-y, x, z),
            lambda x, y, z: (y, -x, z),
            lambda x, y, z: (-x, y, -z),
            lambda x, y, z: (x, -y, -z),
            lambda x, y, z: (y, x, -z),
            lambda x, y, z: (-y, -x, -z),
        )
    ],
    "P 32": [
        lambda x, y, z: (x, y, z),
        lambda x, y, z: (-y, x - y, z + 2.0 / 3.0),
        lambda x, y, z: (-x + y, -x, z + 1.0 / 3.0),
    ],
    "C 1 2 1": [
        (lambda x, y, z, fn=fn, sx=sx, sy=sy: (fn(x, y, z)[0] + sx, fn(x, y, z)[1] + sy, fn(x, y, z)[2]))
        for sx, sy in ((0.0, 0.0), (0.5, 0.5))
        for fn in (
            lambda x, y, z: (x, y, z),
            lambda x, y, z: (-x, y, -z),
        )
    ],
}


def collect_crystal_symmate_neighbors(
    cif_path: Path,
    lig_coords: np.ndarray,
    asym_coords: np.ndarray,
    asym_radii: np.ndarray,
    cutoff_a: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate crystallographic symmetry mates for X-ray structures and return any heavy atoms
    within cutoff_a of the ligand plus exact nearest symmetry-mate heavy-atom distance (A).
    """
    cif_txt = cif_path.read_text(encoding="utf-8", errors="replace")
    sg_m = re.search(r"_symmetry\.space_group_name_H-M\s+'([^']+)'", cif_txt)
    if not sg_m:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float), float("nan")
    sg = sg_m.group(1).strip()
    if sg not in CRYSTAL_SG_OPS or len(asym_coords) == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float), float("nan")

    def _getf(tag: str) -> float:
        m = re.search(rf"{re.escape(tag)}\s+([0-9.\-]+)", cif_txt)
        assert m is not None, f"Missing {tag} in {cif_path.name}"
        return float(m.group(1))

    a, b, c = _getf("_cell.length_a"), _getf("_cell.length_b"), _getf("_cell.length_c")
    al, be, ga = map(math.radians, (_getf("_cell.angle_alpha"), _getf("_cell.angle_beta"), _getf("_cell.angle_gamma")))
    vol = math.sqrt(
        1.0
        - math.cos(al) ** 2
        - math.cos(be) ** 2
        - math.cos(ga) ** 2
        + 2.0 * math.cos(al) * math.cos(be) * math.cos(ga)
    )
    mat_m = np.array(
        [
            [a, b * math.cos(ga), c * math.cos(be)],
            [0.0, b * math.sin(ga), c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)],
            [0.0, 0.0, c * vol / math.sin(ga)],
        ],
        dtype=float,
    )
    mat_inv = np.linalg.inv(mat_m)
    pfrac = (mat_inv @ asym_coords.T).T
    lcenter = lig_coords.mean(axis=0)
    lfrac_center = mat_inv @ lcenter

    near_coords_list: list[np.ndarray] = []
    near_radii_list: list[np.ndarray] = []
    min_dist = float("inf")

    for oi, op in enumerate(CRYSTAL_SG_OPS[sg]):
        fx, fy, fz = op(pfrac[:, 0], pfrac[:, 1], pfrac[:, 2])
        base = np.column_stack([fx, fy, fz])
        base_center = base.mean(axis=0)
        shift0 = np.round(lfrac_center - base_center).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    tx, ty, tz = int(shift0[0] + dx), int(shift0[1] + dy), int(shift0[2] + dz)
                    if oi == 0 and tx == 0 and ty == 0 and tz == 0:
                        continue
                    cart = (mat_m @ (base + np.array([tx, ty, tz], dtype=float)).T).T
                    if float(np.min(np.linalg.norm(cart - lcenter, axis=1))) > 35.0:
                        continue
                    d_to_lig = np.min(np.linalg.norm(lig_coords[:, None, :] - cart[None, :, :], axis=2), axis=0)
                    dm = float(np.min(d_to_lig))
                    if dm < min_dist:
                        min_dist = dm
                    mask = d_to_lig <= cutoff_a
                    if np.any(mask):
                        near_coords_list.append(cart[mask])
                        near_radii_list.append(asym_radii[mask])

    if near_coords_list:
        return np.vstack(near_coords_list), np.concatenate(near_radii_list), min_dist
    return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float), (min_dist if math.isfinite(min_dist) else float("nan"))


def atom_element(atom: Any) -> str:
    el = (atom.element or "").strip().upper()
    if el:
        return el
    name = atom.get_name().strip().upper()
    for two in ("CL", "BR", "FE", "ZN", "MG", "SE"):
        if name.startswith(two):
            return two
    return name[0] if name else "C"


def atom_vdw(atom: Any) -> float:
    return VDW_RADII.get(atom_element(atom), 1.70)


def is_heavy(atom: Any) -> bool:
    return atom_element(atom) not in {"H", "D"}


def compute_ligand_sasa(
    lig_coords: np.ndarray,
    lig_radii: np.ndarray,
    env_coords: np.ndarray | None,
    env_radii: np.ndarray | None,
) -> np.ndarray:
    """160-point Fibonacci-sphere Shrake-Rupley SASA for each ligand heavy atom (A^2)."""
    n_lig = len(lig_coords)
    if env_coords is not None and len(env_coords) > 0:
        all_coords = np.vstack([lig_coords, env_coords])
        all_radii = np.concatenate([lig_radii, env_radii])
    else:
        all_coords = lig_coords
        all_radii = lig_radii

    occ_radii = all_radii + PROBE_RADIUS
    occ_r2 = occ_radii ** 2
    out = np.zeros(n_lig, dtype=float)

    for i in range(n_lig):
        r_i = lig_radii[i] + PROBE_RADIUS
        c_i = lig_coords[i]
        d_vec = all_coords - c_i
        d2 = np.sum(d_vec * d_vec, axis=1)
        nbr_mask = d2 < (r_i + occ_radii) ** 2
        nbr_mask[i] = False
        nbr_idx = np.where(nbr_mask)[0]
        if len(nbr_idx) == 0:
            out[i] = 4.0 * math.pi * r_i * r_i
            continue
        pts = c_i + r_i * UNIT_SPHERE
        nc = all_coords[nbr_idx]
        nr2 = occ_r2[nbr_idx]
        diff = pts[:, None, :] - nc[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        exposed = ~np.any(dist2 < nr2[None, :], axis=1)
        out[i] = (float(np.sum(exposed)) / N_SPHERE_PTS) * (4.0 * math.pi * r_i * r_i)
    return out


def load_uniprot_seqs_and_alignment() -> tuple[dict[str, str], dict[int, tuple[int, str, str, bool]], dict[int, tuple[int, str, str, bool]], frozenset[int], frozenset[int], dict[str, dict[int, str]]]:
    """Load live UniProt P25101 (EDNRA), P24530 (EDNRB), P30556 (AGTR1), compute exact EDNRA-EDNRB
    pairwise alignment & divergent positions, and derive exact Class-A Ballesteros-Weinstein anchors.
    """
    seqs: dict[str, str] = {}
    for sym, acc in [("EDNRA", "P25101"), ("EDNRB", "P24530"), ("AGTR1", "P30556")]:
        cf = VAR_DIR / f"uniprot_{acc}.json"
        if cf.exists():
            u = json.loads(cf.read_text(encoding="utf-8"))
        else:
            r = SESSION.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=30)
            r.raise_for_status()
            u = r.json()
            cf.write_text(json.dumps(u), encoding="utf-8")
        seqs[sym] = u["sequence"]["value"]

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seqs["EDNRA"], seqs["EDNRB"])[0]

    a_to_b: dict[int, tuple[int, str, str, bool]] = {}
    b_to_a: dict[int, tuple[int, str, str, bool]] = {}
    div_a: set[int] = set()
    div_b: set[int] = set()
    ia, ib = 0, 0
    for ca, cb in zip(aln[0], aln[1]):
        if ca != "-":
            ia += 1
        if cb != "-":
            ib += 1
        if ca != "-" and cb != "-":
            same = (ca == cb)
            a_to_b[ia] = (ib, ca, cb, same)
            b_to_a[ib] = (ia, cb, ca, same)
            if not same:
                div_a.add(ia)
                div_b.add(ib)
        elif ca != "-":
            div_a.add(ia)
        elif cb != "-":
            div_b.add(ib)

    # Verify canonical conserved anchors between EDNRA and EDNRB
    assert a_to_b[129][:3] == (150, "Y", "H") and 129 in div_a and 150 in div_b
    assert a_to_b[140][:3] == (161, "K", "K") and a_to_b[166][:3] == (182, "K", "K")
    assert a_to_b[161][:3] == (177, "F", "V") and 161 in div_a and 177 in div_b
    assert a_to_b[326][:3] == (343, "R", "R")
    assert a_to_b[359][:3] == (376, "T", "S") and 359 in div_a and 376 in div_b

    # Compute exact Ballesteros-Weinstein numbers anchored to conserved Class-A motifs in each sequence:
    # TM1 N1.50, TM2 D2.50, TM3 DRY R3.50, TM4 W4.50, TM5 P5.50, TM6 CWxP P6.50, TM7 NPxxY P7.50
    def _build_bw(seq: str, anchors: dict[int, int]) -> dict[int, str]:
        bw: dict[int, str] = {}
        for tm, pos50 in anchors.items():
            for delta in range(-22, 22):
                p = pos50 + delta
                if 1 <= p <= len(seq):
                    bw[p] = f"{tm}.{50 + delta}"
        return bw

    # Verify motif positions in live UniProt sequences:
    # EDNRA: N98(1.50), D126(2.50), R183(DRY 3.50), W210(4.50), P321(CWFP 6.50), P366(NPIALY 7.50)
    assert seqs["EDNRA"][97] == "N" and seqs["EDNRA"][125] == "D" and seqs["EDNRA"][181:184] == "DRY" and seqs["EDNRA"][209] == "W" and seqs["EDNRA"][317:321] == "CWFP" and seqs["EDNRA"][364:366] == "NP"
    # EDNRB: N119(1.50), D147(2.50), R199(DRY 3.50), W226(4.50), P338(CWLP 6.50), P383(NPIALY 7.50)
    assert seqs["EDNRB"][118] == "N" and seqs["EDNRB"][146] == "D" and seqs["EDNRB"][197:200] == "DRY" and seqs["EDNRB"][225] == "W" and seqs["EDNRB"][334:338] == "CWLP" and seqs["EDNRB"][381:383] == "NP"
    # AGTR1: N46(1.50), D74(2.50), R126(DRY 3.50), W153(4.50), W253/P255(6.48/6.50), P299(NPLFY 7.50)
    assert seqs["AGTR1"][45] == "N" and seqs["AGTR1"][73] == "D" and seqs["AGTR1"][124:127] == "DRY" and seqs["AGTR1"][152] == "W" and seqs["AGTR1"][252] == "W" and seqs["AGTR1"][297:299] == "NP"

    bw_maps = {
        "EDNRA": _build_bw(seqs["EDNRA"], {1: 98, 2: 126, 3: 183, 4: 210, 5: 272, 6: 321, 7: 366}),
        "EDNRB": _build_bw(seqs["EDNRB"], {1: 119, 2: 147, 3: 199, 4: 226, 5: 290, 6: 338, 7: 383}),
        "AGTR1": _build_bw(seqs["AGTR1"], {1: 46, 2: 74, 3: 126, 4: 153, 5: 207, 6: 255, 7: 299}),
    }
    print(f"[PASS] Live UniProt pairwise alignment & Class-A BW anchors verified (EDNRA Y129={bw_maps['EDNRA'][129]}, K140={bw_maps['EDNRA'][140]}, F161={bw_maps['EDNRA'][161]}, R326={bw_maps['EDNRA'][326]}, T359={bw_maps['EDNRA'][359]})")
    return seqs, a_to_b, b_to_a, frozenset(div_a), frozenset(div_b), bw_maps


def download_cif(pdb: str) -> Path:
    dest = PDB_DIR / f"{pdb}.cif"
    if not dest.exists() or dest.stat().st_size < 10_000:
        r = SESSION.get(f"https://files.rcsb.org/download/{pdb}.cif", timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def extract_arrays(atoms: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    if not atoms:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float)
    return np.array([a.get_coord() for a in atoms], dtype=float), np.array([atom_vdw(a) for a in atoms], dtype=float)


def analyze_all_structures() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seqs, a_to_b, b_to_a, div_a, div_b, bw_maps = load_uniprot_seqs_and_alignment()
    var_df = pd.read_csv(BASE_DIR / "etar_human_variants.csv")
    parser = MMCIFParser(QUIET=True)

    summary_rows: list[dict[str, Any]] = []
    atom_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    var_dist_rows: list[dict[str, Any]] = []
    unified_pockets: dict[str, tuple[str, set[int]]] = {}

    for spec in STRUCT_SPECS:
        pdb = spec["pdb"]
        rec = spec["receptor"]
        ch_id = spec["chain"]
        lig_type = spec["lig_type"]
        lig_id = spec["lig"]

        cif_p = download_cif(pdb)
        st = parser.get_structure(pdb, str(cif_p))[0]
        focal_ch = st[ch_id]

        # Extract ligand heavy atoms (small-molecule HET or native 21-aa ET-1 peptide chain T)
        lig_atoms: list[Any] = []
        lig_atom_meta: list[tuple[str, str, int]] = []
        if lig_type == "HET":
            lres = next(r for r in focal_ch if r.resname.strip() == lig_id)
            for a in lres.get_atoms():
                if is_heavy(a):
                    lig_atoms.append(a)
                    lig_atom_meta.append((a.get_name().strip(), atom_element(a), int(lres.id[1])))
        else:
            pep_ch = st[lig_id]
            for r in pep_ch:
                if r.id[0] == " ":
                    for a in r.get_atoms():
                        if is_heavy(a):
                            lig_atoms.append(a)
                            lig_atom_meta.append((f"{r.resname.strip()}{int(r.id[1])}.{a.get_name().strip()}", atom_element(a), int(r.id[1])))

        lig_coords, lig_radii = extract_arrays(lig_atoms)
        div_set = div_a if rec == "EDNRA" else (div_b if rec == "EDNRB" else frozenset())
        r1_set = R1_POLAR_ANCHOR[rec]
        r3_set = R3_ECL2_AND_SWITCH[rec]

        # Audit receptor coordinate-level mutations & partition receptor atoms into 4 strictly disjoint regions
        region_atoms: dict[str, list[Any]] = {
            "R1_Polar_Charge_Anchor": [],
            "R2_ETAR_vs_ETBR_Divergent_Shell": [],
            "R3_ECL2_Lid_and_TM6_7_Switch": [],
            "R4_Conserved_TM_Core": [],
        }
        receptor_env_atoms: list[Any] = []
        partner_fusion_atoms: list[Any] = []
        canon_res_atoms: dict[int, tuple[str, list[Any]]] = {}
        muts_found: list[str] = []
        fusion_res_count = 0
        seq_ref = seqs[rec]

        for res in focal_ch:
            if res.id[0] != " ":
                continue
            rnum = int(res.id[1])
            ha = [a for a in res.get_atoms() if is_heavy(a)]
            if rnum >= 1000 or rnum < 1 or rnum > len(seq_ref):
                fusion_res_count += 1
                partner_fusion_atoms.extend(ha)
                continue
            rname = res.resname.strip()
            aa1 = protein_letters_3to1.get(rname.capitalize(), "X")
            if seq_ref[rnum - 1] != aa1:
                muts_found.append(f"{seq_ref[rnum - 1]}{rnum}{aa1}")
            canon_res_atoms[rnum] = (rname, ha)
            receptor_env_atoms.extend(ha)
            # Strictly disjoint assignment: R1 > R2 > R3 > R4
            if rnum in r1_set:
                region_atoms["R1_Polar_Charge_Anchor"].extend(ha)
            elif rnum in div_set:
                region_atoms["R2_ETAR_vs_ETBR_Divergent_Shell"].extend(ha)
            elif rnum in r3_set:
                region_atoms["R3_ECL2_Lid_and_TM6_7_Switch"].extend(ha)
            else:
                region_atoms["R4_Conserved_TM_Core"].extend(ha)

        # Collect all other protein chains (Fab/G-protein) excluding peptide ligand T
        for ch in st:
            if ch.id == ch_id:
                continue
            if lig_type == "PEPTIDE" and ch.id == lig_id:
                continue
            for res in ch:
                if res.id[0] == " ":
                    partner_fusion_atoms.extend([a for a in res.get_atoms() if is_heavy(a)])

        # 1. Unbound, receptor-bound, asymmetric-unit partner/fusion, and X-ray crystal symmetry-mate SASA
        sasa_unbound = compute_ligand_sasa(lig_coords, lig_radii, None, None)
        env_c, env_r = extract_arrays(receptor_env_atoms)
        sasa_bound = compute_ligand_sasa(lig_coords, lig_radii, env_c, env_r)

        pf_c, pf_r = extract_arrays(receptor_env_atoms + partner_fusion_atoms)
        sasa_full = compute_ligand_sasa(lig_coords, lig_radii, pf_c, pf_r)

        # Crystallographic symmetry-mate neighbor burial audit for X-ray / XFEL structures
        sym_c, sym_r, min_sym_d = collect_crystal_symmate_neighbors(cif_p, lig_coords, pf_c, pf_r, cutoff_a=8.0)
        if len(sym_c) > 0:
            sasa_sym = compute_ligand_sasa(lig_coords, lig_radii, np.vstack([pf_c, sym_c]), np.concatenate([pf_r, sym_r]))
        else:
            sasa_sym = sasa_full

        tot_unb = float(np.sum(sasa_unbound))
        tot_bnd = float(np.sum(sasa_bound))
        tot_full = float(np.sum(sasa_full))
        tot_sym = float(np.sum(sasa_sym))
        tot_buried_pct = (1.0 - tot_bnd / tot_unb) * 100.0
        partner_ablation_delta = ((tot_bnd - tot_full) / tot_unb) * 100.0
        symmate_ablation_delta = ((tot_full - tot_sym) / tot_unb) * 100.0

        # 2. Exact single-region leave-one-out burial (% unbound SASA)
        reg_burial_pct: dict[str, float] = {}
        reg_burial_a2: dict[str, float] = {}
        for rkey, ratoms in region_atoms.items():
            if not ratoms:
                reg_burial_pct[rkey] = 0.0
                reg_burial_a2[rkey] = 0.0
                continue
            rem_atoms = [a for k, lst in region_atoms.items() if k != rkey for a in lst]
            rc, rr = extract_arrays(rem_atoms)
            sasa_without = compute_ligand_sasa(lig_coords, lig_radii, rc, rr)
            delta_a2 = float(np.sum(sasa_without) - tot_bnd)
            reg_burial_a2[rkey] = max(0.0, delta_a2)
            reg_burial_pct[rkey] = max(0.0, (delta_a2 / tot_unb) * 100.0)

        sum_single = sum(reg_burial_pct.values())
        joint_seam_pct = tot_buried_pct - sum_single

        # 3. Record per-atom SASA for small-molecule ligands (used directly by Pillar 4!)
        if lig_type == "HET":
            for idx_a, (aname, el, _) in enumerate(lig_atom_meta):
                u_a = float(sasa_unbound[idx_a])
                b_a = float(sasa_bound[idx_a])
                pct_exp = (b_a / u_a * 100.0) if u_a > 0 else 0.0
                atom_rows.append({
                    "pdb": pdb, "receptor": rec, "lig_id": lig_id,
                    "atom_name": aname, "element": el,
                    "unbound_sasa_a2": round(u_a, 3),
                    "bound_sasa_a2": round(b_a, 3),
                    "buried_sasa_a2": round(u_a - b_a, 3),
                    "pct_exposed": round(pct_exp, 2),
                })

        # 4. Pocket contacts <= 4.5 A + unified EDNRA-position set for Jaccard overlap
        unified_set: set[int] = set()
        n_contacts_45 = 0
        n_div_contacts_45 = 0
        div_contact_labels: list[str] = []

        for rnum, (rname, ha) in sorted(canon_res_atoms.items()):
            rc = np.array([a.get_coord() for a in ha], dtype=float)
            dmin = float(np.min(np.linalg.norm(lig_coords[:, None, :] - rc[None, :, :], axis=2)))
            if dmin <= 4.5:
                n_contacts_45 += 1
                is_div = rnum in div_set
                if is_div:
                    n_div_contacts_45 += 1
                reg_lbl = (
                    "R1_Polar_Charge_Anchor" if rnum in r1_set else
                    "R2_ETAR_vs_ETBR_Divergent_Shell" if is_div else
                    "R3_ECL2_Lid_and_TM6_7_Switch" if rnum in r3_set else
                    "R4_Conserved_TM_Core"
                )
                paralog_note = ""
                if rec == "EDNRA":
                    unified_set.add(rnum)
                    if rnum in a_to_b:
                        pb, aa_a, aa_b, same = a_to_b[rnum]
                        paralog_note = f"EDNRB_{aa_b}{pb}" + ("_SAME" if same else "_DIFF")
                        if not same:
                            div_contact_labels.append(f"{aa_a}{rnum}({dmin:.2f}A->{aa_b}{pb})")
                    else:
                        aa_a = seq_ref[rnum - 1]
                        paralog_note = "EDNRB_GAP_DIFF"
                        div_contact_labels.append(f"{aa_a}{rnum}({dmin:.2f}A->GAP)")
                elif rec == "EDNRB":
                    if rnum in b_to_a:
                        pa, aa_b, aa_a, same = b_to_a[rnum]
                        unified_set.add(pa)
                        paralog_note = f"EDNRA_{aa_a}{pa}" + ("_SAME" if same else "_DIFF")
                        if not same:
                            div_contact_labels.append(f"{aa_b}{rnum}({dmin:.2f}A->{aa_a}{pa})")
                    else:
                        aa_b = seq_ref[rnum - 1]
                        paralog_note = "EDNRA_GAP_DIFF"
                        div_contact_labels.append(f"{aa_b}{rnum}({dmin:.2f}A->GAP)")
                else:
                    unified_set.add(rnum)
                    paralog_note = "AGTR1_Paralog"

                contact_rows.append({
                    "pdb": pdb, "receptor": rec, "lig_id": lig_id,
                    "resnum": rnum, "resname": rname,
                    "bw_anchor": bw_maps[rec].get(rnum, ""),
                    "min_dist_a": round(dmin, 3),
                    "region": reg_lbl,
                    "is_etar_etbr_divergent": is_div,
                    "paralog_mapping": paralog_note,
                })

        assert len(div_contact_labels) == n_div_contacts_45, (
            f"{pdb}: divergent_contacts_list len ({len(div_contact_labels)}) != n_divergent_contacts_4p5a ({n_div_contacts_45})"
        )
        unified_pockets[pdb] = (rec, unified_set)

        # 5. Human Mendelian variant 3D proximity (strictly same-isoform scope!)
        same_vars = var_df[var_df["gene"] == rec]
        for _, vrow in same_vars.iterrows():
            vpos = int(vrow["canonical_pos"])
            resolved = vpos in canon_res_atoms
            if resolved:
                rname_v, ha_v = canon_res_atoms[vpos]
                rc_v = np.array([a.get_coord() for a in ha_v], dtype=float)
                d_v = float(np.min(np.linalg.norm(lig_coords[:, None, :] - rc_v[None, :, :], axis=2)))
                aa1_obs = protein_letters_3to1.get(rname_v.capitalize(), "X")
            else:
                rname_v, d_v, aa1_obs = "UNRESOLVED", np.nan, ""
            var_dist_rows.append({
                "pdb": pdb, "receptor": rec, "lig_id": lig_id, "lig_name": spec["lig_name"],
                "variant_label": vrow["variant_label"], "canonical_pos": vpos,
                "bw_anchor": bw_maps[rec].get(vpos, ""),
                "resolved_in_structure": resolved,
                "observed_residue": f"{rname_v}{vpos}" if resolved else "UNRESOLVED",
                "matches_wt_ref": (aa1_obs == vrow["ref_aa"]) if resolved else False,
                "min_heavy_atom_dist_a": round(d_v, 3) if np.isfinite(d_v) else np.nan,
                "direct_contact_le_4p5a": bool(np.isfinite(d_v) and d_v <= 4.5),
                "clinvar_significance": vrow["clinvar_significance"],
                "revel_score": vrow["revel_score"],
                "clinical_phenotype": vrow["clinical_phenotype"],
                "scope_note": f"Same-receptor ({rec}) static coordinate distance",
            })

        # Format mutation audit string
        mut_audit = (
            f"WT ({fusion_res_count} fusion res >=1000 excl.)" if not muts_found
            else f"{len(muts_found)} muts: {','.join(muts_found)} (+{fusion_res_count} fusion res)"
        )

        summary_rows.append({
            "pdb": pdb, "receptor": rec, "lig_id": lig_id, "lig_name": spec["lig_name"],
            "lig_type": lig_type, "method": spec["method"], "resolution_a": spec["res"],
            "release_date": spec["rel"], "pmid": spec["pmid"],
            "n_lig_heavy_atoms": len(lig_atoms),
            "unbound_sasa_a2": round(tot_unb, 2),
            "bound_sasa_a2": round(tot_bnd, 2),
            "buried_sasa_a2": round(tot_unb - tot_bnd, 2),
            "total_buried_pct": round(tot_buried_pct, 2),
            "R1_polar_anchor_pct": round(reg_burial_pct["R1_Polar_Charge_Anchor"], 2),
            "R2_divergent_shell_pct": round(reg_burial_pct["R2_ETAR_vs_ETBR_Divergent_Shell"], 2),
            "R3_ecl2_switch_pct": round(reg_burial_pct["R3_ECL2_Lid_and_TM6_7_Switch"], 2),
            "R4_conserved_core_pct": round(reg_burial_pct["R4_Conserved_TM_Core"], 2),
            "joint_multiregion_seam_pct": round(joint_seam_pct, 2),
            "partner_fusion_ablation_delta_pct": round(partner_ablation_delta, 3),
            "crystal_symmate_ablation_delta_pct": round(symmate_ablation_delta, 3),
            "nearest_symmate_dist_a": round(min_sym_d, 2) if math.isfinite(min_sym_d) else np.nan,
            "n_pocket_contacts_4p5a": n_contacts_45,
            "n_divergent_contacts_4p5a": n_div_contacts_45,
            "divergent_contacts_list": "; ".join(div_contact_labels),
            "coordinate_mutation_audit": mut_audit,
        })

    # Compute cross-receptor unified sequence-position pocket Jaccard overlap (vs 8XVL for ET receptors; 4ZUD vs 4YAY for AGTR1)
    ref_et_set = unified_pockets["8XVL"][1]
    ref_at_set = unified_pockets["4ZUD"][1]
    for row in summary_rows:
        pdb = row["pdb"]
        rec, pset = unified_pockets[pdb]
        if rec in ("EDNRA", "EDNRB"):
            j_vs_8xvl = len(pset & ref_et_set) / max(1, len(pset | ref_et_set))
            row["pocket_jaccard_vs_ref"] = round(j_vs_8xvl, 3)
            row["jaccard_ref_pdb"] = "8XVL (EDNRA unified alignment)"
        else:
            j_vs_4zud = len(pset & ref_at_set) / max(1, len(pset | ref_at_set))
            row["pocket_jaccard_vs_ref"] = round(j_vs_4zud, 3)
            row["jaccard_ref_pdb"] = "4ZUD (AGTR1)"

    sum_df = pd.DataFrame(summary_rows)
    atom_df = pd.DataFrame(atom_rows)
    cont_df = pd.DataFrame(contact_rows)
    vdist_df = pd.DataFrame(var_dist_rows)

    sum_df.to_csv(BASE_DIR / "pdb_etar_sasa_summary.csv", index=False)
    atom_df.to_csv(BASE_DIR / "pdb_etar_atom_sasa.csv", index=False)
    cont_df.to_csv(BASE_DIR / "pdb_etar_pocket_contacts.csv", index=False)
    vdist_df.to_csv(BASE_DIR / "pdb_etar_variants_distance.csv", index=False)
    print(f"[PASS] Saved Pillar 3 CSVs ({len(sum_df)} structures, {len(atom_df)} ligand heavy atoms, {len(cont_df)} pocket contacts, {len(vdist_df)} variant distances)")
    return sum_df, atom_df, cont_df, vdist_df


def main() -> None:
    sum_df, atom_df, _, vdist_df = analyze_all_structures()
    print("\n=== 10-Structure Tri-Receptor SASA Ablation Summary ===")
    cols = ["pdb", "receptor", "lig_id", "total_buried_pct", "R1_polar_anchor_pct", "R2_divergent_shell_pct", "R3_ecl2_switch_pct", "R4_conserved_core_pct", "joint_multiregion_seam_pct", "pocket_jaccard_vs_ref", "divergent_contacts_list"]
    print(sum_df[cols].to_string(index=False))

    print("\n=== Most Solvent-Exposed Atoms on 8XVL (A1D5L Zibotentan) & 8XVK (A1D5J Ambrisentan) ===")
    for pdb in ("8XVL", "8XVK"):
        sub = atom_df[atom_df["pdb"] == pdb].sort_values("bound_sasa_a2", ascending=False).head(10)
        print(f"--- {pdb} ---")
        print(sub.to_string(index=False))

    print("\n=== Direct-Contact (<=4.5 A) Human Mendelian / ClinVar Variants ===")
    dc = vdist_df[vdist_df["direct_contact_le_4p5a"]].sort_values(["receptor", "min_heavy_atom_dist_a"])
    print(dc[["pdb", "receptor", "lig_id", "variant_label", "bw_anchor", "min_heavy_atom_dist_a", "clinvar_significance"]].to_string(index=False))


if __name__ == "__main__":
    main()
