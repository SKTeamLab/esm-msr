#!/usr/bin/env python3
"""Update the ESM-MSR leakage audit reference bundle with UniStab, Rosetta external V,
ESM3ΔG MGnify/Rocklin exclusive counts, and MGnify/Rocklin audits for external baselines.

Updates (in-place inside the active worktree's ``analysis/reference/``):
  - ``analysis/reference/leak_audit_unistab.csv`` (created/overwritten: full UniStab audit)
  - ``analysis/reference/leak_audit_inventories.csv`` (adds ``unistab`` and ``esm_msr_mega``)
  - ``analysis/reference/leak_audit_matrix.csv`` (upserts UniStab, Rosetta external/curated/mega,
    ESM3ΔG MGnify/Rocklin exclusive codes, and MGnify/Rocklin rows for GeoDDG-3D/ESMtherm/IFUM/
    DDGemb/DDMut/ESM-MSR)
  - ``analysis/reference/leak_audit_pg_per_dms.csv`` (appends/upserts all 217 ProteinGym assays
    for ``inventory='unistab'``)
  - ``analysis/reference/leak_audit.sqlite`` (updates ``inventories``, ``cells``, ``pg_per_dms``
    and creates ``unistab_summary`` while preserving all other 8 tables untouched)

Run CPU-only:
    CUDA_VISIBLE_DEVICES="" python analysis/scripts/update_leakage_audit_unistab.py
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import os
import pickle
import re
import sqlite3
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(WORKTREE_ROOT / "src"), str(WORKTREE_ROOT / "analysis"), str(WORKTREE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audits.homology_and_splits.lib import (
    FOLDSEEK_BIN,
    MMSEQS_BIN,
    apply_mutations,
    check_against_seq,
    classify_hits,
    expand_lib_pids,
    make_canon,
    norm_wt_name,
    parse_mut_str,
    pdb_ca_sequence,
)
from msr_analysis.paths import (
    DATA_DIR,
    MGNIFY_TABLE,
    MSR_ROOT,
    TSUBOYAMA_PDB_DIR,
    atomic_to_csv,
)

REF_DIR = WORKTREE_ROOT / "analysis" / "reference"
PREP_DIR = WORKTREE_ROOT / "data" / "preprocessed"
SUPP_SRC = WORKTREE_ROOT / "analysis" / "results" / "00_supplementary_figs" / "source_data"
MEGA_SPLITS_PKL = WORKTREE_ROOT / "data" / "mega_splits.pkl"

LEAK_DATA = Path(os.environ.get("MSR_LEAK_AUDIT_DATA", MSR_ROOT / "leak_audit" / "data")).expanduser()
HOM_FILT = Path(os.environ.get("MSR_LEAK_HOM_FILT", MSR_ROOT / "leak_audit" / "out" / "homology_filter")).expanduser()
AF_PDBS = TSUBOYAMA_PDB_DIR
STRUCT_DATA_DIR = Path(os.environ.get("ESM_MSR_STRUCTURES_ROOT", DATA_DIR)).expanduser()
_FS_LOCAL = LEAK_DATA / "foldseek" / "bin" / "foldseek"
FOLDSEEK_EXE = str(_FS_LOCAL) if _FS_LOCAL.is_file() else FOLDSEEK_BIN
UNISTAB_MEGA_DIR = Path(
    os.environ.get("MSR_UNISTAB_MEGA_DIR", MSR_ROOT / "baselines" / "public" / "unistab" / "mega")
).expanduser()
_UNISTAB_DEFAULT_AUDIT = (
    REF_DIR / "unistab" / "unistab_leakage_audit.csv"
    if (REF_DIR / "unistab" / "unistab_leakage_audit.csv").is_file()
    else REF_DIR / "leak_audit_unistab.csv"
)
UNISTAB_AUDIT_CSV = Path(os.environ.get("MSR_UNISTAB_AUDIT_CSV", _UNISTAB_DEFAULT_AUDIT)).expanduser()
MGNIFY_MAPPED_CSV = MGNIFY_TABLE
KELLOGG_CSV = WORKTREE_ROOT / "analysis" / "audits" / "homology_and_splits" / "data" / "kellogg2011_1210.csv"
FLAGS_CSV = REF_DIR / "tsuboyama_rule_flags.csv"
CANON_AUDIT_CSV = SUPP_SRC / "_canonical_megascale_leak_audit.csv"

SUP = {"M": "ᴹ", "m": "ᵐ", "P": "ᴾ", "H": "ᴴ", "h": "ʰ", "V": "ⱽ"}
ROCKLIN2017 = re.compile(r"^(HHH|EHEE|HEEH|EEHEE)_rd[1-4]_")
E_MAX_4P, ID_MAX_4P, TM_MAX_4P = 1e-3, 0.40, 0.70

# Multiprocessing worker globals for BLOSUM62 local-alignment identity (4-part rule)
_BL_ALIGNER = None
_BL_RK_SEQS: dict[str, str] = {}
_BL_INV_SEQS: dict[str, list[str]] = {}


def _init_blosum_aligner() -> None:
    global _BL_ALIGNER
    a = Align.PairwiseAligner()
    a.mode = "local"
    a.open_gap_score = -10
    a.extend_gap_score = -1
    a.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
    _BL_ALIGNER = a


def _blosum_local_id(s1: str, s2: str) -> float:
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    try:
        aln = next(iter(_BL_ALIGNER.align(s1, s2)))
    except StopIteration:
        return 0.0
    return sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-") / min(len(s1), len(s2))


def _worker_rk_blosum(rk_code: str) -> tuple[str, dict[str, float]]:
    s1 = _BL_RK_SEQS[rk_code]
    out: dict[str, float] = {}
    for inv, tseqs in _BL_INV_SEQS.items():
        best = 0.0
        for s2 in tseqs:
            m = _blosum_local_id(s1, s2)
            if m > best:
                best = m
                if best > ID_MAX_4P:
                    break
        out[inv] = best
    return rk_code, out


def _worker_pair_blosum(pairs_chunk: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Return subset of (wt_seq, target_seq) pairs with BLOSUM62 local identity > ID_MAX_4P."""
    hits: list[tuple[str, str]] = []
    for s1, s2 in pairs_chunk:
        if _blosum_local_id(s1, s2) > ID_MAX_4P:
            hits.append((s1, s2))
    return hits


def reconstruct_wt_from_muts(df_sub: pd.DataFrame) -> str | None:
    """Reconstruct exact WT sequence from single-substitution rows in ESMtherm Dataset1/2."""
    sub_rows = df_sub[df_sub["mut"].astype(str).str.match(r"^[A-Z]\d+[A-Z]$")]
    if sub_rows.empty:
        lens = df_sub["sequence"].astype(str).str.len()
        if lens.empty:
            return None
        ml = int(lens.mode().iloc[0])
        cands = df_sub.loc[lens == ml, "sequence"].astype(str).tolist()
        if not cands:
            return None
        return "".join(collections.Counter(col).most_common(1)[0][0] for col in zip(*cands))
    r0 = sub_rows.iloc[0]
    m = re.match(r"^([A-Z])(\d+)([A-Z])$", str(r0["mut"]))
    seq = list(str(r0["sequence"]))
    pos = int(m.group(2))
    if 1 <= pos <= len(seq) and seq[pos - 1] == m.group(3):
        seq[pos - 1] = m.group(1)
        return "".join(seq)
    lens = sub_rows["sequence"].astype(str).str.len()
    ml = int(lens.mode().iloc[0])
    cands = sub_rows.loc[lens == ml, "sequence"].astype(str).tolist()
    return "".join(collections.Counter(col).most_common(1)[0][0] for col in zip(*cands))


def resolve_mega_pdb(
    code: str,
    corpus_map: dict[str, Path],
    af_map: dict[str, Path],
) -> tuple[Path | None, str | None]:
    """Resolve a MegaScale domain code to (pdb_path, corpus_key_or_None)."""
    c = str(code).replace(".pdb", "")
    cands = (c, c.replace("|", "_"), c.replace(":", "_"), norm_wt_name(c)[1], norm_wt_name(c)[0])
    for k in cands:
        if k in corpus_map:
            return corpus_map[k], k
    for k in cands:
        if k in af_map:
            return af_map[k], None
    return None, None


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def fmt_frac(x: int, n: int) -> str:
    if n <= 0 or x <= 0:
        return ".000"
    v = x / n
    if v < 0.001:
        return "<.001"
    if v < 0.01:
        return f"{v:.3f}".lstrip("0")
    if v >= 0.995:
        return "1"
    return f"{v:.2f}".lstrip("0")


def code_and_sup(
    n: int,
    exact: int = 0,
    const: int = 0,
    P: int = 0,
    H: int = 0,
    h: int = 0,
    V: int = 0,
    D: int = 0,
    bad: int = 0,
    *,
    unverified_m: bool = False,
) -> tuple[str, str]:
    if n <= 0:
        return "n.a.", ""
    parts: list[str] = []
    mk = "M?" if unverified_m else "M"
    for k, c in ((mk, exact), ("m", const), ("P", P), ("H", H), ("h", h)):
        if c > 0:
            parts.append(k + fmt_frac(c, n))
    if V > 0:
        vk = "V?" if unverified_m else "V"
        parts.append(vk if V >= n else vk + fmt_frac(V, n))
    if D:
        parts.append("D")
    if bad:
        parts.append("#")
    code = " ".join(parts) if parts else "–"

    sup = ""
    if bad:
        sup = "#"
    else:
        for k, c in (("M", exact), ("m", const), ("P", P), ("H", H), ("h", h), ("V", V)):
            if n > 0 and (c / n) >= 0.005:
                sup = SUP[k]
                break
    return code, sup


def mutant_seq(seq: str, mutstr: str) -> str | None:
    muts = parse_mut_str(mutstr)
    if not muts or not seq or not check_against_seq(seq, muts)[0]:
        return None
    return apply_mutations(seq, muts)


def run_mmseqs_search(
    queries: dict[str, str],
    targets: dict[str, str],
    threads: int = 8,
    max_seqs: int = 500,
    evalue: float = 10.0,
) -> pd.DataFrame:
    """Run MMseqs2 easy-search (-s 7.5 -e <evalue>) and return hit DataFrame."""
    if not queries or not targets:
        return pd.DataFrame(columns=["q", "t", "fident", "alnlen", "qlen", "tlen", "evalue", "bits", "qcov"])
    with tempfile.TemporaryDirectory(prefix="leak_upd_mm_") as td:
        q_fa = os.path.join(td, "q.fa")
        t_fa = os.path.join(td, "t.fa")
        m8 = os.path.join(td, "out.m8")
        tmp_d = os.path.join(td, "tmp")
        with open(q_fa, "w") as fh:
            for k, s in queries.items():
                if s:
                    fh.write(f">{k}\n{s}\n")
        with open(t_fa, "w") as fh:
            for k, s in targets.items():
                if s:
                    fh.write(f">{k}\n{s}\n")
        subprocess.run(
            [
                MMSEQS_BIN, "easy-search", q_fa, t_fa, m8, tmp_d,
                "-s", "7.5", "-e", str(evalue), "--max-seqs", str(max_seqs), "--threads", str(threads),
                "--format-output", "query,target,fident,alnlen,qlen,tlen,evalue,bits,qcov",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not os.path.exists(m8) or os.path.getsize(m8) == 0:
            return pd.DataFrame(columns=["q", "t", "fident", "alnlen", "qlen", "tlen", "evalue", "bits", "qcov"])
        return pd.read_csv(
            m8,
            sep="\t",
            names=["q", "t", "fident", "alnlen", "qlen", "tlen", "evalue", "bits", "qcov"],
        )


def classify_mmseqs_hits(
    q_seq: str,
    target_wt_seqs: set[str],
    rows: list[tuple[float, int, int, int, float, float]],
) -> str:
    """Classify query sequence against one inventory's MMseqs2 hits (same rule as audit_unistab_leakage.py)."""
    if q_seq in target_wt_seqs:
        return "sameprot"
    if not rows:
        return "none"
    seq_hits = []
    same_p = False
    for fident, alnlen, qlen, tlen, evalue, qcov in rows:
        min_len = min(qlen, tlen)
        max_len = max(qlen, tlen)
        min_cov = min(alnlen, min_len) / min_len if min_len > 0 else 0.0
        if (fident >= 0.95 and min_cov >= 0.90 and (min_len / max_len) >= 0.80) or (fident >= 0.90 and qcov >= 0.50):
            same_p = True
        seq_hits.append((fident, qcov, evalue))
    return "sameprot" if same_p else classify_hits(seq_hits)


def load_unistab_inventory() -> dict:
    with open(UNISTAB_MEGA_DIR / "splits.pkl", "rb") as f:
        sp = pickle.load(f)
    df = pd.read_csv(UNISTAB_MEGA_DIR / "all.csv", usecols=["WT_name", "mut_type", "wt_seq", "mut_seq"])
    tr_df = df[df["WT_name"].isin(set(sp["train"]))].copy()
    val_df = df[df["WT_name"].isin(set(sp["val"]))].copy()
    assert len(tr_df) == 373325, f"Expected 373325 UniStab train rows, got {len(tr_df)}"
    assert len(val_df) == 43070, f"Expected 43070 UniStab val rows, got {len(val_df)}"

    tr_pids = {"lib:" + norm_wt_name(w)[0] for w in sp["train"]}
    val_pids = {"lib:" + norm_wt_name(w)[0] for w in sp["val"]}
    tr_wt_df = tr_df[["WT_name", "wt_seq"]].drop_duplicates("wt_seq")
    tr_singles_by_seq: dict[str, set[str]] = collections.defaultdict(set)
    for wseq, mtype in zip(tr_df["wt_seq"], tr_df["mut_type"]):
        if isinstance(mtype, str) and ":" not in mtype and "ins" not in mtype and "del" not in mtype:
            tr_singles_by_seq[str(wseq)].add(mtype.strip())

    return {
        "sp": sp,
        "tr_df": tr_df,
        "val_df": val_df,
        "tr_pids": tr_pids,
        "val_pids": val_pids,
        "tr_wt_df": tr_wt_df,
        "tr_wt_seqs": set(tr_df["wt_seq"].dropna().astype(str).unique()),
        "val_wt_seqs": set(val_df["wt_seq"].dropna().astype(str).unique()),
        "tr_mut_seqs": set(tr_df["mut_seq"].dropna().astype(str).unique()),
        "val_mut_seqs": set(val_df["mut_seq"].dropna().astype(str).unique()),
        "tr_singles_by_seq": tr_singles_by_seq,
    }


def compute_unistab_pg_per_dms(uinv: dict) -> pd.DataFrame:
    """Compute all 217 ProteinGym per-DMS leakage rows for inventory='unistab'."""
    print("[1/6] Computing 217-assay pg_per_dms for inventory='unistab'...")
    prots = pd.read_pickle(LEAK_DATA / "proteins.pkl")
    seq_lens = dict(zip(prots["pid"], prots["seq"].str.len()))
    fam_map = dict(zip(prots["pid"], prots["family"]))

    fm = pickle.load(open(LEAK_DATA / "family_maps.pkl", "rb"))
    maps = fm["maps"]
    pid_fam = {pid: v[0] for pid, v in maps.items()}
    canon = make_canon(maps)

    def canon_keys(pid: str, mutstr: str):
        keys = set()
        for wt, pos, mt in parse_mut_str(mutstr) or []:
            c = canon(pid, wt, pos, mt)
            if c is None:
                return None
            keys.add(c)
        return frozenset(keys) if keys else None

    tr_pids = uinv["tr_pids"]
    tr_fams = {fam_map[p] for p in tr_pids if p in fam_map}

    tr_variants: dict[int, set] = collections.defaultdict(set)
    tr_singles: dict[int, set] = collections.defaultdict(set)
    for wname, mut_type in zip(uinv["tr_df"]["WT_name"], uinv["tr_df"]["mut_type"]):
        if not isinstance(mut_type, str) or "ins" in mut_type or "del" in mut_type:
            continue
        pid = "lib:" + norm_wt_name(wname)[0]
        if pid not in maps:
            continue
        k = canon_keys(pid, mut_type)
        if not k:
            continue
        f = pid_fam[pid]
        tr_variants[f].add(k)
        if len(k) == 1:
            tr_singles[f].update(k)

    pairs = pd.read_csv(LEAK_DATA / "mmseqs_pairs.csv")
    mm_adj: dict[str, list] = collections.defaultdict(list)
    for a, b, fident, evalue, alnlen in zip(pairs["p"], pairs["q"], pairs["fident"], pairs["evalue"], pairs["alnlen"]):
        mm_adj[a].append((b, float(fident), float(evalue), int(alnlen)))
        mm_adj[b].append((a, float(fident), float(evalue), int(alnlen)))

    fs_df = pd.read_pickle(LEAK_DATA / "foldseek_hits_dom_pg.pkl")
    fs_adj: dict[str, list] = collections.defaultdict(list)
    for r in fs_df.itertuples(index=False):
        fs_adj[r.q_pid].append((r.t_pid, float(r.struct_evalue), float(r.qcov), float(r.qtmscore)))

    pg = pd.read_pickle(LEAK_DATA / "testsets" / "proteingym.pkl")
    pg["DMS"] = pg["pid"].str.replace("^pg:", "", regex=True)

    tr_mseqs = uinv["tr_mut_seqs"]
    out_rows = []
    for dms, g in pg.groupby("DMS", sort=True):
        pid = str(g["pid"].iloc[0])
        L = seq_lens.get(pid, 0)
        seq_hits = [(fid, al / L, ev) for q, fid, ev, al in mm_adj.get(pid, ()) if q in tr_pids and L > 0]
        struct_hits = [(ev, cov, qtm) for t, ev, cov, qtm in fs_adj.get(pid, ()) if t in tr_pids]
        if fam_map.get(pid) in tr_fams:
            cls = "sameprot"
        else:
            cls = classify_hits(seq_hits, struct_hits)

        min_seq_ev = min((ev for _, _, ev in seq_hits), default=np.nan)
        min_struct_ev = min((ev for ev, _, _ in struct_hits), default=np.nan)
        max_struct_qtm = max((qtm for _, _, qtm in struct_hits), default=np.nan)

        f = pid_fam.get(pid)
        exact_cnt = 0
        const_cnt = 0
        if f in tr_fams or cls == "sameprot":
            for seq, mut in zip(g["seq"], g["mutation"]):
                k = canon_keys(pid, mut) if f in tr_fams else None
                ms = mutant_seq(seq, mut) if cls == "sameprot" else None
                if (f in tr_fams and k and k in tr_variants.get(f, ())) or (ms and ms in tr_mseqs):
                    exact_cnt += 1
                elif f in tr_fams and k and k <= tr_singles.get(f, set()):
                    const_cnt += 1

        n = int(len(g))
        out_rows.append({
            "DMS": dms,
            "n": n,
            "exact": exact_cnt,
            "const": const_cnt,
            "frac": (exact_cnt + const_cnt) / n if n > 0 else 0.0,
            "inventory": "unistab",
            "sameprot": int(cls == "sameprot"),
            "H": int(cls == "H"),
            "h": int(cls == "h"),
            "min_seq_evalue": min_seq_ev,
            "min_struct_evalue": min_struct_ev,
            "max_struct_qtm": max_struct_qtm,
        })

    out_df = pd.DataFrame(out_rows)
    n_exact_dms = int((out_df["exact"] > 0).sum())
    n_sp = int(out_df["sameprot"].sum())
    n_H = int(out_df["H"].sum())
    n_h = int(out_df["h"].sum())
    print(f"    UniStab pg_per_dms: 217 assays | exact>0={n_exact_dms}, sameprot={n_sp}, H={n_H}, h={n_h}, total exact={int(out_df['exact'].sum())}")
    return out_df


def compute_unistab_curated_multi(uinv: dict) -> list[dict]:
    """Audit UniStab against curated multi-mutant sets ptmulc (904) and m1261c (982).

    - ``ptmulc`` (904 rows) is a strict subset of ``ptmul`` (914 rows) and is evaluated using the
      exact Oct2026 ``family_maps.pkl`` + ``mmseqs_pairs.csv`` corpus (matching ``ptmul``).
    - ``m1261c`` (982 rows) is evaluated via MMseqs2 ``-s 7.5 -e 10`` + exact mutant sequence +
      BLOSUM62 construct-aligned constituent single-substitution matching.
    """
    print("[2/6] Auditing UniStab against ptmulc (904) and m1261c (982)...")
    from Bio import Align

    rows_out = []

    # --- A. ptmulc (904/914 subset of ptmul.pkl using Oct2026 family_maps + mmseqs_pairs) ---
    pt_pkl = pd.read_pickle(LEAK_DATA / "testsets" / "ptmul.pkl")
    pt_csv = pd.read_csv(PREP_DIR / "ptmul_mapped.csv", usecols=["uid", "wt_seq"])
    ptc_csv = pd.read_csv(PREP_DIR / "ptmulc_mapped.csv")
    assert len(pt_pkl) == len(pt_csv) and (pt_pkl["seq"].values == pt_csv["wt_seq"].values).all()
    pt_pkl = pt_pkl.copy()
    pt_pkl["uid"] = pt_csv["uid"].values
    ptc_df = pt_pkl[pt_pkl["uid"].isin(set(ptc_csv["uid"]))].copy()
    assert len(ptc_df) == len(ptc_csv) == 904

    prots = pd.read_pickle(LEAK_DATA / "proteins.pkl")
    seq_lens = dict(zip(prots["pid"], prots["seq"].str.len()))
    fam_map = dict(zip(prots["pid"], prots["family"]))
    fm = pickle.load(open(LEAK_DATA / "family_maps.pkl", "rb"))
    maps = fm["maps"]
    pid_fam = {pid: v[0] for pid, v in maps.items()}
    canon = make_canon(maps)

    def canon_keys(pid: str, mutstr: str):
        keys = set()
        for wt, pos, mt in parse_mut_str(mutstr) or []:
            c = canon(pid, wt, pos, mt)
            if c is None:
                return None
            keys.add(c)
        return frozenset(keys) if keys else None

    tr_pids = uinv["tr_pids"]
    val_pids = uinv["val_pids"]
    tr_fams = {fam_map[p] for p in tr_pids if p in fam_map}
    val_fams = {fam_map[p] for p in val_pids if p in fam_map}

    tr_variants: dict[int, set] = collections.defaultdict(set)
    tr_singles: dict[int, set] = collections.defaultdict(set)
    for wname, mut_type in zip(uinv["tr_df"]["WT_name"], uinv["tr_df"]["mut_type"]):
        if not isinstance(mut_type, str) or "ins" in mut_type or "del" in mut_type:
            continue
        pid = "lib:" + norm_wt_name(wname)[0]
        if pid not in maps:
            continue
        k = canon_keys(pid, mut_type)
        if not k:
            continue
        f = pid_fam[pid]
        tr_variants[f].add(k)
        if len(k) == 1:
            tr_singles[f].update(k)

    val_variants: dict[int, set] = collections.defaultdict(set)
    for wname, mut_type in zip(uinv["val_df"]["WT_name"], uinv["val_df"]["mut_type"]):
        if not isinstance(mut_type, str) or "ins" in mut_type or "del" in mut_type:
            continue
        pid = "lib:" + norm_wt_name(wname)[0]
        if pid not in maps:
            continue
        k = canon_keys(pid, mut_type)
        if not k:
            continue
        val_variants[pid_fam[pid]].add(k)

    pairs = pd.read_csv(LEAK_DATA / "mmseqs_pairs.csv")
    mm_adj: dict[str, list] = collections.defaultdict(list)
    for a, b, fident, evalue, alnlen in zip(pairs["p"], pairs["q"], pairs["fident"], pairs["evalue"], pairs["alnlen"]):
        mm_adj[a].append((b, float(fident), float(evalue), int(alnlen)))
        mm_adj[b].append((a, float(fident), float(evalue), int(alnlen)))

    def classify_pid(pid: str, target_pids: set[str], target_fams: set[int]) -> str:
        if fam_map.get(pid) in target_fams:
            return "sameprot"
        L = seq_lens.get(pid, 0)
        if L <= 0:
            return "none"
        seq_hits = [(fid, al / L, ev) for q, fid, ev, al in mm_adj.get(pid, ()) if q in target_pids]
        return classify_hits(seq_hits)

    rel_tr = {pid: classify_pid(pid, tr_pids, tr_fams) for pid in ptc_df["pid"].unique()}
    rel_val = {pid: classify_pid(pid, val_pids, val_fams) for pid in ptc_df["pid"].unique()}
    ex = co = P = H = h = V = 0
    for pid, seq, mut in zip(ptc_df["pid"], ptc_df["seq"], ptc_df["mutation"]):
        f = pid_fam.get(pid)
        k = canon_keys(pid, mut) if (f in tr_fams or f in val_fams) else None
        ms = mutant_seq(seq, mut) if (rel_tr[pid] == "sameprot" or rel_val[pid] == "sameprot") else None
        is_exact = False
        if (f in tr_fams and k and k in tr_variants.get(f, ())) or (ms and ms in uinv["tr_mut_seqs"]):
            is_exact = True
            ex += 1
        elif f in tr_fams and k and k <= tr_singles.get(f, set()):
            co += 1
        else:
            rt = rel_tr[pid]
            if rt == "sameprot":
                P += 1
            elif rt == "H":
                H += 1
            elif rt == "h":
                h += 1
        if ((f in val_fams and k and k in val_variants.get(f, ())) or (ms and ms in uinv["val_mut_seqs"])) and not is_exact:
            V += 1
    code, sup = code_and_sup(len(ptc_df), ex, co, P, H, h, V)
    print(f"    UniStab on {'ptmulc':8s}: n={len(ptc_df):4d} M={ex} m={co} P={P} H={H} h={h} V={V} -> {code}")
    rows_out.append({
        "dataset": "ptmulc",
        "n": int(len(ptc_df)),
        "n_groups": int(ptc_df["pid"].nunique()),
        "M": ex,
        "m": co,
        "P": P,
        "H": H,
        "h": h,
        "V": V,
        "unistab_code": code,
        "unistab_sup": sup,
        "method": "oct2026_corpus_mmseqs",
        "note": "Curated 904/914 subset of PTMUL (family-aligned)",
    })

    # --- B. m1261 (1,261) & m1261c (982) via MMseqs2 + BLOSUM62 construct-aligned constituent singles ---
    tr_targets = {f"utr_{i}": str(r.wt_seq) for i, r in enumerate(uinv["tr_wt_df"].itertuples(index=False))}
    m12_dfs = {
        "m1261": pd.read_csv(PREP_DIR / "m1261_mapped.csv"),
        "m1261c": pd.read_csv(PREP_DIR / "m1261c_mapped.csv"),
    }
    uniq_m12_seqs = sorted(
        set(m12_dfs["m1261"]["wt_seq"].dropna().astype(str)) | set(m12_dfs["m1261c"]["wt_seq"].dropna().astype(str))
    )
    seq_to_q = {s: f"q_{i}" for i, s in enumerate(uniq_m12_seqs)}
    q_to_seq = {q: s for s, q in seq_to_q.items()}
    m8 = run_mmseqs_search(q_to_seq, tr_targets, threads=8)
    by_q: dict[str, list] = collections.defaultdict(list)
    best_t_by_q: dict[str, list[str]] = collections.defaultdict(list)
    for r in m8.itertuples(index=False):
        by_q[str(r.q)].append((float(r.fident), int(r.alnlen), int(r.qlen), int(r.tlen), float(r.evalue), float(r.qcov)))
        if float(r.fident) >= 0.90:
            best_t_by_q[str(r.q)].append(str(r.t))

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.end_open_gap_score = 0
    aligner.end_extend_gap_score = 0
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -1
    aligner.substitution_matrix = Align.substitution_matrices.load("BLOSUM62")

    # Project UniStab train singles onto any sameprot m1261/m1261c wt_seq
    projected_singles: dict[str, set[str]] = {}
    seq_cls: dict[str, str] = {}
    for s, qid in seq_to_q.items():
        cls = classify_mmseqs_hits(s, uinv["tr_wt_seqs"], by_q.get(qid, []))
        seq_cls[s] = cls
        if cls != "sameprot":
            continue
        ps = set(uinv["tr_singles_by_seq"].get(s, set()))
        for tid in set(best_t_by_q.get(qid, [])):
            tseq = tr_targets[tid]
            if tseq == s or tseq not in uinv["tr_singles_by_seq"]:
                continue
            aln = next(iter(aligner.align(tseq, s)))
            A, B = str(aln[0]), str(aln[1])
            ti = qi = 0
            t2q = {}
            for x, y in zip(A, B):
                if x != "-":
                    ti += 1
                if y != "-":
                    qi += 1
                if x != "-" and y != "-":
                    t2q[ti] = qi
            for sm in uinv["tr_singles_by_seq"][tseq]:
                mm = re.fullmatch(r"([A-Z])(\d+)([A-Z])", sm)
                if not mm:
                    continue
                wt_a, tpos, mt_a = mm.group(1), int(mm.group(2)), mm.group(3)
                qpos = t2q.get(tpos)
                if qpos is not None and 1 <= qpos <= len(s) and s[qpos - 1] == wt_a:
                    ps.add(f"{wt_a}{qpos}{mt_a}")
        projected_singles[s] = ps

    for ds_name, m12_df in m12_dfs.items():
        n = len(m12_df)
        ex = co = P = H = h = V = 0
        for wseq, mseq, mtype in zip(m12_df["wt_seq"].astype(str), m12_df["mut_seq"].astype(str), m12_df["mut_type"].astype(str)):
            cls = seq_cls.get(wseq, "none")
            is_val = (wseq in uinv["val_wt_seqs"]) and (mseq in uinv["val_mut_seqs"])
            if mseq in uinv["tr_mut_seqs"]:
                ex += 1
            elif cls == "sameprot":
                parts = [p.strip() for p in mtype.split(":") if p.strip()]
                if parts and all(pt in projected_singles.get(wseq, ()) for pt in parts):
                    co += 1
                else:
                    P += 1
            elif cls == "H":
                H += 1
            elif cls == "h":
                h += 1
            if is_val and mseq not in uinv["tr_mut_seqs"]:
                V += 1
        code, sup = code_and_sup(n, ex, co, P, H, h, V)
        print(f"    UniStab on {ds_name:8s}: n={n:4d} M={ex} m={co} P={P} H={H} h={h} V={V} -> {code}")
        rows_out.append({
            "dataset": ds_name,
            "n": n,
            "n_groups": int((m12_df["code"].astype(str) + "_" + m12_df["chain"].astype(str)).nunique()),
            "M": ex,
            "m": co,
            "P": P,
            "H": H,
            "h": h,
            "V": V,
            "unistab_code": code,
            "unistab_sup": sup,
            "method": "mmseqs_easy_search",
            "note": "Construct-aligned constituents" if ds_name == "m1261" else "Curated 982/1,261 subset of M1261 (construct-aligned constituents)",
        })
    return rows_out


def compute_rosetta_curated_multi() -> dict[str, tuple[int, int, int]]:
    """Exact Kellogg-2011 + SIFTS V count for Rosetta on ptmulc (904) and m1261c (982)."""
    print("[3/6] Computing exact Rosetta Kellogg-2011 V overlap on ptmulc & m1261c...")
    def norm_num(x: str) -> str:
        s = str(x).strip()
        if re.fullmatch(r"-?\d+\.0", s):
            s = s[:-2]
        return s.upper()

    kel = pd.read_csv(KELLOGG_CSV, dtype=str)
    kel["pdb"] = kel["pdb"].str.upper()
    kel["resnum"] = kel["resnum"].map(norm_num)

    test_rows = {}
    need_pdbs = set(kel["pdb"].str.lower())
    for ds_name in ("ptmulc", "m1261c"):
        d = pd.read_csv(PREP_DIR / f"{ds_name}_mapped.csv", dtype=str)
        rows = []
        for r in d.itertuples(index=False):
            code = str(r.code).upper()
            chain = str(r.chain)
            need_pdbs.add(code.lower())
            muts = []
            mstr = str(r.mut_type_pdb) if pd.notna(r.mut_type_pdb) else str(r.mut_type)
            for part in mstr.split(":"):
                mm = re.fullmatch(r"([A-Z])(-?\d+[A-Z]?)([A-Z])", part.strip())
                if mm:
                    muts.append((mm.group(1), norm_num(mm.group(2)), mm.group(3)))
            rows.append((code, chain, muts))
        test_rows[ds_name] = rows

    seg: dict[tuple[str, str], list] = collections.defaultdict(list)
    with gzip.open(LEAK_DATA / "raw" / "pdb_chain_uniprot.tsv.gz", "rt") as f:
        for line in f:
            if line.startswith("#") or line.startswith("PDB\t"):
                continue
            p = line.rstrip("\n").split("\t")
            if p[0] in need_pdbs:
                seg[(p[0].upper(), p[1])].append(p[2:])

    def to_uniprot(pdb: str, chain: str, num: str):
        m = re.fullmatch(r"(-?\d+)([A-Z]?)", num)
        if not m or m.group(2):
            return None
        n_val = int(m.group(1))
        for acc, _, _, pb, pe, sb, se in seg.get((pdb, chain), []):
            sb_i, se_i = int(sb), int(se)
            if re.fullmatch(r"-?\d+", pb):
                off = int(pb) - sb_i
            elif re.fullmatch(r"-?\d+", pe):
                off = int(pe) - se_i
            else:
                continue
            if sb_i <= n_val - off <= se_i:
                return acc, n_val - off
        return None

    k_pdb = set(zip(kel["pdb"], kel["chain"], kel["resnum"], kel["wt"], kel["mt"]))
    k_uni = set()
    for r in kel.itertuples(index=False):
        u = to_uniprot(r.pdb, r.chain, r.resnum)
        if u:
            k_uni.add((u[0], u[1], r.wt, r.mt))
    k_pdbs = set(kel["pdb"])
    k_accs = {s[0] for (p, _), ss in seg.items() if p in k_pdbs for s in ss}

    res = {}
    for ds_name, rows in test_rows.items():
        tuned = sameprot = 0
        for code, chain, muts in rows:
            if not muts:
                continue
            hits = []
            for wt, num, mt in muts:
                u = to_uniprot(code, chain, num)
                hits.append((code, chain, num, wt, mt) in k_pdb or (u is not None and (u[0], u[1], wt, mt) in k_uni))
            if all(hits):
                tuned += 1
            accs = {s[0] for s in seg.get((code, chain), [])}
            if code in k_pdbs or (accs & k_accs):
                sameprot += 1
        res[ds_name] = (len(rows), tuned, sameprot)
        print(f"    Rosetta on {ds_name:8s}: n={len(rows)} V={tuned} ({tuned/len(rows):.4f}), sameprot={sameprot}")
    return res


def audit_mgnify_and_rocklin(uinv: dict, *, skip_esm3dg: bool = False) -> tuple[list[dict], list[dict]]:
    """Full 4-part sequence+structure leakage audit on MGnify (all / HR-heldout uncensored /
    HR-heldout >=10) and Rocklin de novo (all / HR-heldout uncensored) across ALL inventories:
    esm_msr_capped, esm_msr_mega, unistab, esmtherm (all 414), ifum (all 322), geoddg_s8754,
    ddmut (S9028 + SM1242), ddgemb_s2450, rosetta_beta_nov16, and (optionally) esm3dg_mgnify.

    Four-part strong-homolog (H) criterion (identical to ``tsuboyama_rule_flags.py``):
      1. MMseqs2 E_corpus <= 1e-3 (normalized to corpus.fa residue count Z_corpus)
      2. BLOSUM62 local-alignment identity > 0.40 (matches / min(len1, len2))
      3. Foldseek E <= 1e-3 (--exhaustive-search 1)
      4. Foldseek max(qtmscore, ttmscore) > 0.70

    Returns:
      - unistab_mgrk_rows: 5 rows (all MGnify/Rocklin slices) for leak_audit_unistab.csv
      - matrix_mgrk_rows: rows formatted for leak_audit_matrix.csv
    """
    global _BL_RK_SEQS, _BL_INV_SEQS

    assert Path(FOLDSEEK_EXE).is_file(), f"Foldseek binary not found at {FOLDSEEK_EXE}"
    print(f"[4/6] Loading mgnify_mapped.csv and building MGnify/Rocklin evaluation slices (foldseek={FOLDSEEK_EXE})...")
    mg = pd.read_csv(
        MGNIFY_MAPPED_CSV,
        usecols=["code_wt", "wt_seq", "aa_seq", "wt_split", "in_range_1_5"],
        low_memory=False,
    )
    flags = pd.read_csv(FLAGS_CSV, dtype={"item_id": str})
    hr_mg_clean = set(flags.loc[(flags["dataset"] == "mgnify") & (~flags["homologous"].astype(bool)), "item_id"])
    hr_rk_clean = set(flags.loc[(flags["dataset"] == "rocklin_denovo") & (~flags["homologous"].astype(bool)), "item_id"])

    # Canonical 4-part flags for esm_msr_capped keyed by bench_key ('mgnify__...' / 'rocklin_denovo__...')
    capped_flag_map: dict[str, tuple[bool, bool, bool, bool]] = {}
    for r in flags[flags["dataset"].isin(("mgnify", "rocklin_denovo"))].itertuples(index=False):
        bk = f"{r.dataset}__{r.item_id}"
        capped_flag_map[bk] = (bool(r.f_seq_e), bool(r.f_identity), bool(r.f_struct_e), bool(r.f_tm))

    is_rk = mg["wt_split"].isna()
    is_unc = mg["in_range_1_5"].astype(bool)
    mg["bench_key"] = np.where(is_rk, "rocklin_denovo__", "mgnify__") + mg["code_wt"].astype(str)

    mask_mg_all = ~is_rk
    mask_mg_hr = (~is_rk) & mg["code_wt"].isin(hr_mg_clean) & is_unc
    vc_hr = mg.loc[mask_mg_hr, "code_wt"].value_counts()
    ge10_wts = set(vc_hr[vc_hr >= 10].index)
    mask_mg_hr_ge10 = mask_mg_hr & mg["code_wt"].isin(ge10_wts)
    mask_rk_all = is_rk
    mask_rk_hr = is_rk & mg["code_wt"].isin(hr_rk_clean) & is_unc

    slices = [
        ("mgnify_all", mask_mg_all, "All MGnify Stability variants (180,367 WTs; 4-part seq+struct)"),
        ("mgnify_hr_heldout", mask_mg_hr, "HR-heldout uncensored MGnify (in_range_1_5=True; 140,694 WTs; 4-part seq+struct)"),
        ("mgnify_hr_heldout_ge10", mask_mg_hr_ge10, "HR-heldout uncensored MGnify >=10 muts/WT (5,505 WTs; 4-part seq+struct)"),
        ("rocklin_all", mask_rk_all, "All Rocklin de novo variants (1,000 designs; 4-part seq+struct)"),
        ("rocklin_hr_heldout", mask_rk_hr, "HR-heldout uncensored Rocklin de novo (in_range_1_5=True; 623 designs; 4-part seq+struct)"),
    ]
    for tag, msk, _ in slices:
        print(f"    Slice {tag:24s}: n={int(msk.sum()):7d}, WTs={mg.loc[msk, 'code_wt'].nunique():6d}")

    sc_df = mg[["bench_key", "code_wt", "wt_seq"]].drop_duplicates("bench_key")
    bk_to_seq = dict(zip(sc_df["bench_key"].astype(str), sc_df["wt_seq"].astype(str)))
    seq_to_bks: dict[str, list[str]] = collections.defaultdict(list)
    for bk, s in bk_to_seq.items():
        seq_to_bks[s].append(bk)
    uniq_seqs = list(seq_to_bks.keys())
    seq_to_qid = {s: f"q_{i}" for i, s in enumerate(uniq_seqs)}
    qid_to_seq = {qid: s for s, qid in seq_to_qid.items()}
    rk_bks = {bk: s for bk, s in bk_to_seq.items() if bk.startswith("rocklin_denovo__")}

    # -------------------------------------------------------------------------
    # 4a. Build COMPLETE WT sequence AND PDB inventories for all 8 supervised models
    # -------------------------------------------------------------------------
    print("[4a/6] Building complete sequence + structure inventories (8 supervised models)...")
    prots = pd.read_pickle(LEAK_DATA / "proteins.pkl")
    lib = pd.read_pickle(LEAK_DATA / "megascale_libraries.pkl")
    capped_sp = pickle.load(open(LEAK_DATA / "capped_split_sets.pkl", "rb"))
    mega_sp = pickle.load(open(MEGA_SPLITS_PKL, "rb"))
    inv_prots = pd.read_pickle(LEAK_DATA / "inventory_proteins" / "inventory_proteins.pkl")

    corpus_dir = HOM_FILT / "structs_corpus"
    bench_dir = HOM_FILT / "structs_bench"
    corpus_map = {p.stem.replace("lib__", ""): p.resolve() for p in corpus_dir.glob("*.pdb")}
    af_map = {p.stem: p.resolve() for p in AF_PDBS.glob("*.pdb")}

    # Corpus residue total for MMseqs2 E-value normalization (matching tsuboyama_rule_flags.py)
    corpus_fa_seqs: dict[str, str] = {}
    cur_h, cur_s = None, []
    with open(HOM_FILT / "corpus.fa") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_h:
                    corpus_fa_seqs[cur_h.replace("lib::", "")] = "".join(cur_s)
                cur_h, cur_s = line[1:].split()[0], []
            else:
                cur_s.append(line)
        if cur_h:
            corpus_fa_seqs[cur_h.replace("lib::", "")] = "".join(cur_s)
    z_corpus = sum(len(s) for s in corpus_fa_seqs.values())
    print(f"    corpus.fa reference scale: {len(corpus_fa_seqs):,} seqs, Z_corpus={z_corpus:,} residues")

    inv_wt_sets: dict[str, set[str]] = {}
    inv_corpus_keys: dict[str, set[str]] = collections.defaultdict(set)
    inv_extra_pdbs: dict[str, list[tuple[Path, str]]] = collections.defaultdict(list)

    # 1. esm_msr_capped (172 HR-train domains)
    cap_sc = set(capped_sp["train"])
    cap_pids = expand_lib_pids(lib, cap_sc)
    cap_seqs = set(lib.loc[[p[4:] for p in cap_pids if p.startswith("lib:") and p[4:] in lib.index], "wt_seq"].dropna().astype(str))
    for sc in sorted(cap_sc):
        p, ck = resolve_mega_pdb(sc, corpus_map, af_map)
        if ck is not None:
            inv_corpus_keys["esm_msr_capped"].add(ck)
        elif p is not None:
            s = str(lib.at[sc, "wt_seq"]) if sc in lib.index else pdb_ca_sequence(p)
            inv_extra_pdbs["esm_msr_capped"].append((p, s))
            cap_seqs.add(s)
    inv_wt_sets["esm_msr_capped"] = cap_seqs

    # 2. esm_msr_mega (239 Canonical MegaScale train parent domains; 249 expanded lib:* seqs)
    mega_tr_sc = {norm_wt_name(x)[1] for x in mega_sp["train"]}
    mega_pids = expand_lib_pids(lib, mega_tr_sc)
    mega_seqs = set(lib.loc[[p[4:] for p in mega_pids if p.startswith("lib:") and p[4:] in lib.index], "wt_seq"].dropna().astype(str))
    for sc in sorted(mega_tr_sc):
        p, ck = resolve_mega_pdb(sc, corpus_map, af_map)
        if ck is not None:
            inv_corpus_keys["esm_msr_mega"].add(ck)
        elif p is not None:
            s = str(lib.at[sc, "wt_seq"]) if sc in lib.index else pdb_ca_sequence(p)
            inv_extra_pdbs["esm_msr_mega"].append((p, s))
            mega_seqs.add(s)
    inv_wt_sets["esm_msr_mega"] = mega_seqs

    # 3. unistab (239 UniStab train WTs from all.csv)
    inv_wt_sets["unistab"] = set(uinv["tr_wt_seqs"])
    for wname, wseq in uinv["tr_wt_df"].itertuples(index=False):
        p, ck = resolve_mega_pdb(str(wname), corpus_map, af_map)
        if ck is not None:
            inv_corpus_keys["unistab"].add(ck)
        elif p is not None:
            inv_extra_pdbs["unistab"].append((p, str(wseq)))

    # 4. esmtherm (ALL 414 train+val domains from esmtherm_pcbi.1012248.s006.csv, incl. 118 Dataset1 domains!)
    et_df = pd.read_csv(LEAK_DATA / "raw" / "esmtherm_pcbi.1012248.s006.csv", usecols=["WT_name", "split", "sequence", "mut"])
    et_tr = et_df[et_df["split"].isin(["train", "val"])].copy()
    et_tr["wt_clean"] = et_tr["WT_name"].astype(str).str.replace(r"\.pdb$", "", regex=True)
    et_seqs: set[str] = set()
    for wt_c, g in et_tr.groupby("wt_clean", sort=True):
        p, ck = resolve_mega_pdb(wt_c, corpus_map, af_map)
        if wt_c in lib.index:
            s = str(lib.at[wt_c, "wt_seq"])
        else:
            s = reconstruct_wt_from_muts(g) or (pdb_ca_sequence(p) if p is not None else "")
        if s:
            et_seqs.add(s)
        if ck is not None:
            inv_corpus_keys["esmtherm"].add(ck)
        elif p is not None:
            inv_extra_pdbs["esmtherm"].append((p, s or pdb_ca_sequence(p)))
    inv_wt_sets["esmtherm"] = et_seqs

    # 5. ifum (ALL 322 train domains from ifum_train_proteins.csv)
    ifum_df = pd.read_csv(LEAK_DATA / "ifum_train_proteins.csv")
    if_tr_codes = sorted(ifum_df.loc[ifum_df["split"] == "train", "code"].astype(str).unique())
    if_vt_codes = set(ifum_df.loc[ifum_df["split"] != "train", "code"].astype(str))
    if_seqs: set[str] = set()
    for c in if_tr_codes:
        p, ck = resolve_mega_pdb(c, corpus_map, af_map)
        if c in lib.index:
            s = str(lib.at[c, "wt_seq"])
        elif p is not None:
            s = pdb_ca_sequence(p)
        else:
            s = ""
        if s:
            if_seqs.add(s)
        if ck is not None:
            inv_corpus_keys["ifum"].add(ck)
        elif p is not None:
            inv_extra_pdbs["ifum"].append((p, s))
    inv_wt_sets["ifum"] = if_seqs

    # Build shared sequence->PDB and family->PDB lookup for natural-protein inventories (GeoDDG, DDMut, DDGemb)
    inv_pdb_map: dict[str, Path] = {}
    seq_to_pdb: dict[str, Path] = {}
    pid_to_fam = dict(zip(prots["pid"].astype(str), prots["family"]))
    seq_to_fam = dict(zip(prots["seq"].astype(str), prots["family"]))
    fam_to_pdb: dict[int, Path] = {}

    for r in inv_prots.itertuples(index=False):
        pp = str(r.pdb_path).strip() if pd.notna(r.pdb_path) else ""
        if pp and Path(pp).is_file():
            p_res = Path(pp).resolve()
            inv_pdb_map[str(r.pid)] = p_res
            seq_to_pdb.setdefault(str(r.seq), p_res)
            f = pid_to_fam.get(str(r.pid))
            if f is not None:
                fam_to_pdb.setdefault(int(f), p_res)

    for csv_p in sorted(PREP_DIR.glob("*_mapped.csv")):
        d_sub = pd.read_csv(csv_p, usecols=["wt_seq", "pdb_file"]).drop_duplicates("wt_seq")
        for r in d_sub.itertuples(index=False):
            cand = STRUCT_DATA_DIR / str(r.pdb_file).replace("data/", "", 1)
            if cand.is_file():
                p_res = cand.resolve()
                w = str(r.wt_seq)
                seq_to_pdb.setdefault(w, p_res)
                f = seq_to_fam.get(w)
                if f is not None:
                    fam_to_pdb.setdefault(int(f), p_res)

    pg_q_dir = LEAK_DATA / "foldseek_dom_pg" / "queries"
    for r in prots.itertuples(index=False):
        pid = str(r.pid)
        if pid.startswith("pg:"):
            cand = pg_q_dir / f"pg__{pid[3:]}.pdb"
            if cand.is_file():
                seq_to_pdb.setdefault(str(r.seq), cand.resolve())
        elif pid.startswith("dom:"):
            cand = pg_q_dir / f"dom__{pid[4:]}.pdb"
            if cand.is_file():
                seq_to_pdb.setdefault(str(r.seq), cand.resolve())

    all_pdb_seq_items = list(seq_to_pdb.items())

    # 6. geoddg_s8754 (305 S8754 PDBs + 74 GeoFitness DMS WTs & matched PG/struct PDBs)
    gd_seqs: set[str] = set()
    for r in prots[prots["pid"].astype(str).str.startswith("inv:geoddg8754:")].itertuples(index=False):
        pid, s = str(r.pid), str(r.seq)
        if s:
            gd_seqs.add(s)
        p = inv_pdb_map.get(pid) or seq_to_pdb.get(s)
        if p is not None:
            inv_extra_pdbs["geoddg_s8754"].append((p, s))
    cur_h, cur_s = None, []
    with open(LEAK_DATA / "raw" / "geofitness_dms_wt.fasta") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_h and cur_s:
                    gs = "".join(cur_s)
                    gd_seqs.add(gs)
                    gp = seq_to_pdb.get(gs)
                    if gp is None:
                        for ps, pp in all_pdb_seq_items:
                            if len(ps) >= 30 and (ps in gs or gs in ps):
                                gp = pp
                                break
                    if gp is not None:
                        inv_extra_pdbs["geoddg_s8754"].append((gp, gs))
                cur_h, cur_s = line[1:].split()[0], []
            else:
                cur_s.append(line)
        if cur_h and cur_s:
            gs = "".join(cur_s)
            gd_seqs.add(gs)
            gp = seq_to_pdb.get(gs)
            if gp is None:
                for ps, pp in all_pdb_seq_items:
                    if len(ps) >= 30 and (ps in gs or gs in ps):
                        gp = pp
                        break
            if gp is not None:
                inv_extra_pdbs["geoddg_s8754"].append((gp, gs))
    inv_wt_sets["geoddg_s8754"] = gd_seqs

    # 7. ddmut (S9028 + SM1242: all sequences & PDBs)
    dm_seqs: set[str] = set()
    dm_seen_pdbs: set[Path] = set()
    for r in inv_prots[inv_prots["pid"].astype(str).str.startswith(("inv:ddmut9028:", "inv:ddmutsm1242:"))].itertuples(index=False):
        pid, s = str(r.pid), str(r.seq)
        if s:
            dm_seqs.add(s)
        p = inv_pdb_map.get(pid) or seq_to_pdb.get(s)
        if p is not None and p not in dm_seen_pdbs:
            inv_extra_pdbs["ddmut"].append((p, s))
            dm_seen_pdbs.add(p)
    inv_wt_sets["ddmut"] = dm_seqs

    # 8. ddgemb_s2450 (115 S2450 seqs + exact/substring/family matched PDBs)
    de_seqs: set[str] = set()
    de_seen_pdbs: set[Path] = set()
    for r in prots[prots["pid"].astype(str).str.startswith("inv:ddgemb2450:")].itertuples(index=False):
        s = str(r.seq)
        if s:
            de_seqs.add(s)
        p = seq_to_pdb.get(s)
        if p is None:
            for ps, pp in all_pdb_seq_items:
                if len(ps) >= 30 and (ps in s or s in ps):
                    p = pp
                    break
        if p is None and pd.notna(r.family):
            p = fam_to_pdb.get(int(r.family))
        if p is not None and p not in de_seen_pdbs:
            inv_extra_pdbs["ddgemb_s2450"].append((p, s))
            de_seen_pdbs.add(p)
    inv_wt_sets["ddgemb_s2450"] = de_seqs

    inv_order = [
        "esm_msr_capped", "esm_msr_mega", "unistab",
        "esmtherm", "ifum", "geoddg_s8754", "ddmut", "ddgemb_s2450",
    ]
    for inv_name in inv_order:
        n_c = len(inv_corpus_keys[inv_name])
        n_e = len({p for p, _ in inv_extra_pdbs[inv_name]})
        print(f"    Inventory {inv_name:15s}: {len(inv_wt_sets[inv_name]):4d} uniq WT seqs | {n_c:3d} corpus PDBs + {n_e:3d} extra PDBs = {n_c + n_e:3d} PDBs")

    # Per-inventory classification state keyed by bench_key
    sameprot_bks: dict[str, set[str]] = {k: set() for k in inv_order}
    mm_H_bks: dict[str, set[str]] = {k: set() for k in inv_order}
    bl_H_bks: dict[str, set[str]] = {k: set() for k in inv_order}
    fs_e_H_bks: dict[str, set[str]] = {k: set() for k in inv_order}
    fs_tm_H_bks: dict[str, set[str]] = {k: set() for k in inv_order}
    weak_h_bks: dict[str, set[str]] = {k: set() for k in inv_order}
    mg_bl_cands: dict[str, set[tuple[str, str]]] = {k: set() for k in inv_order}

    # Exact WT sequence matches immediately classify as sameprot
    for inv_name in inv_order:
        wt_set = inv_wt_sets[inv_name]
        for s in wt_set:
            for bk in seq_to_bks.get(s, ()):
                sameprot_bks[inv_name].add(bk)

    # -------------------------------------------------------------------------
    # 4b. Per-inventory MMseqs2 (-s 7.5 -e 10) with corpus-DB E-value scaling
    # -------------------------------------------------------------------------
    print("[4b/6] Running per-inventory MMseqs2 (-s 7.5 -e 10) with corpus-DB E-value scaling...")
    for inv_name in inv_order:
        sorted_seqs = sorted(s for s in inv_wt_sets[inv_name] if s)
        t_id_to_seq = {f"{inv_name}|{i}": s for i, s in enumerate(sorted_seqs)}
        z_inv = sum(len(s) for s in sorted_seqs)
        scale = (z_corpus / z_inv) if z_inv > 0 else 1.0
        print(f"    MMseqs2 {inv_name:15s}: {len(qid_to_seq):,} queries vs {len(t_id_to_seq):4d} targets (scale={scale:.2f})...")
        m8_inv = run_mmseqs_search(qid_to_seq, t_id_to_seq, threads=8, max_seqs=500, evalue=10.0)
        if not m8_inv.empty:
            min_len = np.minimum(m8_inv["qlen"].values, m8_inv["tlen"].values)
            max_len = np.maximum(m8_inv["qlen"].values, m8_inv["tlen"].values)
            min_cov = np.where(min_len > 0, np.minimum(m8_inv["alnlen"].values, min_len) / np.maximum(min_len, 1), 0.0)
            len_ratio = np.where(max_len > 0, min_len / np.maximum(max_len, 1), 0.0)
            fident = m8_inv["fident"].values.astype(float)
            qcov = m8_inv["qcov"].values.astype(float)
            e_norm = m8_inv["evalue"].values.astype(float) * scale

            m_sp = ((fident >= 0.95) & (min_cov >= 0.90) & (len_ratio >= 0.80)) | ((fident >= 0.90) & (qcov >= 0.50))
            m_H = (~m_sp) & (e_norm <= E_MAX_4P)
            m_h = (~m_sp) & (~m_H) & (qcov >= 0.30) & ((e_norm <= 1e-2) | (fident >= 0.30))

            for qid in m8_inv.loc[m_sp, "q"].unique():
                sameprot_bks[inv_name].update(seq_to_bks[qid_to_seq[str(qid)]])
            for qid in m8_inv.loc[m_H, "q"].unique():
                mm_H_bks[inv_name].update(seq_to_bks[qid_to_seq[str(qid)]])
            for qid in m8_inv.loc[m_h, "q"].unique():
                weak_h_bks[inv_name].update(seq_to_bks[qid_to_seq[str(qid)]])

            if inv_name != "esm_msr_capped":
                cand_df = m8_inv.loc[(~m_sp) & (~m_H), ["q", "t"]].drop_duplicates()
                for qid, tid in zip(cand_df["q"], cand_df["t"]):
                    tseq = t_id_to_seq[str(tid)]
                    for bk in seq_to_bks[qid_to_seq[str(qid)]]:
                        if bk.startswith("mgnify__"):
                            mg_bl_cands[inv_name].add((bk, tseq))
        print(f"      -> {len(m8_inv):,} hits | sameprot={len(sameprot_bks[inv_name])}, mm_H={len(mm_H_bks[inv_name])}")

    # -------------------------------------------------------------------------
    # 4c. Foldseek: (1) precomputed foldseek_fwd_v2.m8 + (2) ONE exhaustive search
    #     of MGnify+Rocklin PDBs against all unique extra PDBs not in structs_corpus
    # -------------------------------------------------------------------------
    print("[4c/6] Parsing precomputed foldseek_fwd_v2.m8 for structs_corpus targets (vectorized)...")
    corpus_key_to_invs: dict[str, list[str]] = collections.defaultdict(list)
    for inv_name in inv_order:
        for ck in inv_corpus_keys[inv_name]:
            corpus_key_to_invs[ck].append(inv_name)
    all_corpus_keys = set(corpus_key_to_invs.keys())
    corpus_noncap_keys = {ck for ck, invs in corpus_key_to_invs.items() if any(iv != "esm_msr_capped" for iv in invs)}

    fs_fwd_p = HOM_FILT / "foldseek_fwd_v2.m8"
    for ch in pd.read_csv(fs_fwd_p, sep="\t", names=["q", "t", "e", "qtm", "ttm"], chunksize=2_000_000):
        t_key = ch["t"].astype(str).str.removesuffix(".pdb").str.replace("^lib__", "", regex=True)
        q_str = ch["q"].astype(str).str.removesuffix(".pdb")
        keep = q_str.str.startswith(("mgnify__", "rocklin_denovo__")) & t_key.isin(all_corpus_keys)
        if not keep.any():
            continue
        sub = pd.DataFrame({
            "q": q_str[keep].values,
            "tk": t_key[keep].values,
            "e": ch.loc[keep, "e"].values.astype(float),
            "tm": np.maximum(ch.loc[keep, "qtm"].values.astype(float), ch.loc[keep, "ttm"].values.astype(float)),
        })
        m_eH = sub["e"].values <= E_MAX_4P
        m_tmH = sub["tm"].values > TM_MAX_4P
        m_eh = (~m_eH) & (~m_tmH) & (sub["e"].values <= 1e-2)

        if m_eH.any():
            for tk, grp in sub.loc[m_eH].groupby("tk", sort=False)["q"]:
                qs = grp.tolist()
                for inv_name in corpus_key_to_invs[tk]:
                    fs_e_H_bks[inv_name].update(qs)
        if m_tmH.any():
            for tk, grp in sub.loc[m_tmH].groupby("tk", sort=False)["q"]:
                qs = grp.tolist()
                for inv_name in corpus_key_to_invs[tk]:
                    fs_tm_H_bks[inv_name].update(qs)
        if m_eh.any():
            for tk, grp in sub.loc[m_eh].groupby("tk", sort=False)["q"]:
                qs = grp.tolist()
                for inv_name in corpus_key_to_invs[tk]:
                    weak_h_bks[inv_name].update(qs)

        # Collect MGnify BLOSUM62 candidates for non-H Foldseek hits (e <= 2.0 or tm >= 0.40)
        m_cand = (~m_eH) & (~m_tmH) & ((sub["e"].values <= 2.0) | (sub["tm"].values >= 0.40)) & sub["q"].str.startswith("mgnify__").values & sub["tk"].isin(corpus_noncap_keys).values
        if m_cand.any():
            for tk, grp in sub.loc[m_cand].groupby("tk", sort=False)["q"]:
                tseq = corpus_fa_seqs.get(tk, "")
                if not tseq:
                    continue
                qs = grp.unique()
                for inv_name in corpus_key_to_invs[tk]:
                    if inv_name != "esm_msr_capped":
                        mg_bl_cands[inv_name].update((q, tseq) for q in qs)

    # Stage 2: Unique extra PDBs not in structs_corpus
    pdb_to_tid: dict[Path, str] = {}
    tid_to_inv_seqs: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for inv_name in inv_order:
        for p, s in inv_extra_pdbs[inv_name]:
            p_res = p.resolve()
            if p_res not in pdb_to_tid:
                pdb_to_tid[p_res] = f"ex_{len(pdb_to_tid):04d}"
            tid = pdb_to_tid[p_res]
            tid_to_inv_seqs[tid].append((inv_name, s))

    print(f"[4d/6] Running exhaustive Foldseek on {len(bk_to_seq):,} MGnify+Rocklin PDBs vs {len(pdb_to_tid)} unique extra PDBs...")
    if pdb_to_tid:
        with tempfile.TemporaryDirectory(prefix="leak_fs_extra_") as td:
            q_dir = Path(td) / "q_bench"
            t_dir = Path(td) / "t_extra"
            q_dir.mkdir()
            t_dir.mkdir()
            n_q_linked = 0
            for bk in bk_to_seq:
                src = bench_dir / f"{bk}.pdb"
                if src.exists():
                    (q_dir / f"{bk}.pdb").symlink_to(src.resolve())
                    n_q_linked += 1
            for p_res, tid in pdb_to_tid.items():
                (t_dir / f"{tid}.pdb").symlink_to(p_res)
            print(f"    Symlinked {n_q_linked:,} bench PDBs and {len(pdb_to_tid)} target PDBs; launching foldseek easy-search...")
            m8_ex = Path(td) / "extra.m8"
            tmp_fs = Path(td) / "tmp_fs"
            subprocess.run(
                [
                    FOLDSEEK_EXE, "easy-search", str(q_dir), str(t_dir), str(m8_ex), str(tmp_fs),
                    "--exhaustive-search", "1", "-e", "10", "--threads", "8",
                    "--format-output", "query,target,evalue,qcov,qtmscore,ttmscore",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if m8_ex.exists() and m8_ex.stat().st_size > 0:
                n_ex_hits = 0
                for ch in pd.read_csv(m8_ex, sep="\t", names=["q", "t", "e", "qcov", "qtm", "ttm"], chunksize=2_000_000):
                    n_ex_hits += len(ch)
                    q_arr = ch["q"].astype(str).str.removesuffix(".pdb")
                    t_arr = ch["t"].astype(str).str.removesuffix(".pdb")
                    e_arr = ch["e"].values.astype(float)
                    qc_arr = ch["qcov"].values.astype(float)
                    tm_arr = np.maximum(ch["qtm"].values.astype(float), ch["ttm"].values.astype(float))
                    sub = pd.DataFrame({"q": q_arr.values, "t": t_arr.values, "e": e_arr, "qcov": qc_arr, "tm": tm_arr})

                    m_eH = e_arr <= E_MAX_4P
                    m_tmH = tm_arr > TM_MAX_4P
                    m_eh = (~m_eH) & (~m_tmH) & (qc_arr >= 0.30) & (e_arr <= 1e-2)

                    if m_eH.any():
                        for tid, grp in sub.loc[m_eH].groupby("t", sort=False)["q"]:
                            qs = grp.tolist()
                            for inv_name, _ in tid_to_inv_seqs.get(tid, ()):
                                fs_e_H_bks[inv_name].update(qs)
                    if m_tmH.any():
                        for tid, grp in sub.loc[m_tmH].groupby("t", sort=False)["q"]:
                            qs = grp.tolist()
                            for inv_name, _ in tid_to_inv_seqs.get(tid, ()):
                                fs_tm_H_bks[inv_name].update(qs)
                    if m_eh.any():
                        for tid, grp in sub.loc[m_eh].groupby("t", sort=False)["q"]:
                            qs = grp.tolist()
                            for inv_name, _ in tid_to_inv_seqs.get(tid, ()):
                                weak_h_bks[inv_name].update(qs)

                    m_cand = (~m_eH) & (~m_tmH) & ((e_arr <= 2.0) | (tm_arr >= 0.40)) & q_arr.str.startswith("mgnify__").values
                    if m_cand.any():
                        for tid, grp in sub.loc[m_cand].groupby("t", sort=False)["q"]:
                            qs = grp.unique()
                            for inv_name, tseq in tid_to_inv_seqs.get(tid, ()):
                                if inv_name != "esm_msr_capped" and tseq:
                                    mg_bl_cands[inv_name].update((q, tseq) for q in qs)
                print(f"    Extra Foldseek finished: {n_ex_hits:,} hits parsed.")

    # -------------------------------------------------------------------------
    # 4e. Exact BLOSUM62 local identity (> 0.40):
    #     - Rocklin (1,000 WTs): 100% exhaustive all-pairs across all inventories
    #     - MGnify (180,367 WTs): exact BLOSUM62 on all non-H candidate pairs
    #       from MMseqs2 (-e 100) U Foldseek (-e 10)
    # -------------------------------------------------------------------------
    print("[4e/6] Running exact BLOSUM62 local identity (> 0.40) on Rocklin (all-pairs) & MGnify (candidates)...")
    _BL_RK_SEQS = dict(rk_bks)
    _BL_INV_SEQS = {inv_name: sorted(inv_wt_sets[inv_name]) for inv_name in inv_order if inv_name != "esm_msr_capped"}
    with Pool(8, initializer=_init_blosum_aligner) as pool:
        for rk_bk, inv_best in pool.imap_unordered(_worker_rk_blosum, list(rk_bks.keys()), chunksize=25):
            for inv_name, b_id in inv_best.items():
                if b_id > ID_MAX_4P:
                    bl_H_bks[inv_name].add(rk_bk)

    # Filter MGnify candidate pairs to ONLY (bk, inv) not already flagged sameprot or H
    needed_seq_pairs: set[tuple[str, str]] = set()
    pair_to_bk_invs: dict[tuple[str, str], list[tuple[str, str]]] = collections.defaultdict(list)
    for inv_name in inv_order:
        if inv_name == "esm_msr_capped":
            continue
        already_hi = sameprot_bks[inv_name] | mm_H_bks[inv_name] | fs_e_H_bks[inv_name] | fs_tm_H_bks[inv_name]
        for bk, tseq in mg_bl_cands[inv_name]:
            if bk in already_hi or not tseq:
                continue
            wseq = bk_to_seq[bk]
            spair = (wseq, tseq)
            needed_seq_pairs.add(spair)
            pair_to_bk_invs[spair].append((bk, inv_name))
    mg_bl_cands.clear()

    pairs_list = list(needed_seq_pairs)
    print(f"    MGnify non-H unique (wt_seq, target_seq) BLOSUM62 candidate pairs: {len(pairs_list):,}")
    if pairs_list:
        chunk_sz = max(500, len(pairs_list) // 64 + 1)
        chunks = [pairs_list[i:i + chunk_sz] for i in range(0, len(pairs_list), chunk_sz)]
        n_bl_hits = 0
        with Pool(8, initializer=_init_blosum_aligner) as pool:
            for hit_chunk in pool.imap_unordered(_worker_pair_blosum, chunks):
                for spair in hit_chunk:
                    n_bl_hits += 1
                    for bk, inv_name in pair_to_bk_invs[spair]:
                        bl_H_bks[inv_name].add(bk)
        print(f"    MGnify BLOSUM62 candidate pairs >0.40: {n_bl_hits:,}")

    # Enforce canonical tsuboyama_rule_flags.csv exact 4-part H on esm_msr_capped
    mm_H_bks["esm_msr_capped"] = {bk for bk, fl in capped_flag_map.items() if fl[0]}
    bl_H_bks["esm_msr_capped"] = {bk for bk, fl in capped_flag_map.items() if fl[1]}
    fs_e_H_bks["esm_msr_capped"] = {bk for bk, fl in capped_flag_map.items() if fl[2]}
    fs_tm_H_bks["esm_msr_capped"] = {bk for bk, fl in capped_flag_map.items() if fl[3]}

    # Assemble final per-bench_key class map per inventory
    inv_bk_cls: dict[str, dict[str, str]] = {}
    for inv_name in inv_order:
        h_union = mm_H_bks[inv_name] | bl_H_bks[inv_name] | fs_e_H_bks[inv_name] | fs_tm_H_bks[inv_name]
        sp_set = sameprot_bks[inv_name]
        wk_set = weak_h_bks[inv_name]
        cmap: dict[str, str] = {}
        for bk in bk_to_seq:
            if bk in sp_set:
                cmap[bk] = "sameprot"
            elif bk in h_union:
                cmap[bk] = "H"
            elif bk in wk_set:
                cmap[bk] = "h"
            else:
                cmap[bk] = "none"
        inv_bk_cls[inv_name] = cmap

    # -------------------------------------------------------------------------
    # 4f. Exact mutant-sequence matches (MegaScale-derived models)
    # -------------------------------------------------------------------------
    print("[4f/6] Checking exact mutant-sequence matches (ESMtherm, IFUM, UniStab, Canonical, ESM-MSR)...")
    et_train_seqs = set(et_df.loc[et_df["split"] == "train", "sequence"].dropna().astype(str))
    et_val_seqs = set(et_df.loc[et_df["split"] == "val", "sequence"].dropna().astype(str))

    msv = pd.read_pickle(LEAK_DATA / "megascale_variants.pkl")
    msv = msv[msv["mutation"].notna()]
    d2 = msv[pd.to_numeric(msv["dG_ML"], errors="coerce").notna()]
    mg_all_mseqs = set(mg["aa_seq"].dropna().astype(str).unique())

    def collect_matching_mutseqs(sub_df: pd.DataFrame) -> set[str]:
        found = set()
        for c, m in zip(sub_df["code"], sub_df["mutation"]):
            if c not in lib.index:
                continue
            ms = mutant_seq(str(lib.at[c, "wt_seq"]), str(m))
            if ms and ms in mg_all_mseqs:
                found.add(ms)
        return found

    if_has_sp = bool(sameprot_bks["ifum"])
    if_tr_set = set(if_tr_codes)
    if_train_mseqs = collect_matching_mutseqs(d2[d2["code_wt"].isin(if_tr_set)]) if if_has_sp else set()
    if_vt_mseqs = collect_matching_mutseqs(d2[d2["code_wt"].isin(if_vt_codes)]) if if_has_sp else set()

    cap_train_mseqs = collect_matching_mutseqs(msv[msv["code_wt"].isin(cap_sc)]) if bool(sameprot_bks["esm_msr_capped"]) else set()
    mega_train_mseqs = collect_matching_mutseqs(msv[msv["code_wt"].isin(mega_tr_sc)]) if bool(sameprot_bks["esm_msr_mega"]) else set()

    exact_pools: dict[str, tuple[set[str], set[str], bool]] = {
        "esm_msr_capped": (cap_train_mseqs, set(), False),
        "esm_msr_mega": (mega_train_mseqs, set(), False),
        "unistab": (uinv["tr_mut_seqs"], uinv["val_mut_seqs"], False),
        "esmtherm": (et_train_seqs, et_val_seqs, False),
        "ifum": (if_train_mseqs, if_vt_mseqs, True),
        "geoddg_s8754": (set(), set(), False),
        "ddmut": (set(), set(), False),
        "ddgemb_s2450": (set(), set(), False),
    }

    inv_to_model_names: dict[str, list[str]] = {
        "esm_msr_capped": ["ESM-MSR (released)", "ESM-MSR (devel)"],
        "esm_msr_mega": ["Canonical Retrains (mega_splits)"],
        "unistab": ["UniStab"],
        "esmtherm": ["ESMtherm"],
        "ifum": ["IFUM (WT backbone)", "IFUM (native, ESMFold)"],
        "geoddg_s8754": ["GeoDDG-3D"],
        "ddmut": ["DDMut"],
        "ddgemb_s2450": ["DDGemb"],
    }

    unistab_mgrk_rows: list[dict] = []
    matrix_mgrk_rows: list[dict] = []

    aa_series = mg["aa_seq"].astype(str)
    bk_series = mg["bench_key"].astype(str)

    for inv_name in inv_order:
        tr_mset, val_mset, unv_m = exact_pools[inv_name]
        cls_col = bk_series.map(inv_bk_cls[inv_name])
        is_exact_all = aa_series.isin(tr_mset) if tr_mset else pd.Series(False, index=mg.index)
        is_val_all = (aa_series.isin(val_mset) & (~is_exact_all)) if val_mset else pd.Series(False, index=mg.index)

        for tag, msk, note_txt in slices:
            n = int(msk.sum())
            ex = int((msk & is_exact_all).sum())
            V = int((msk & is_val_all).sum())
            rem = msk & (~is_exact_all)
            P = int((rem & (cls_col == "sameprot")).sum())
            H = int((rem & (cls_col == "H")).sum())
            h = int((rem & (cls_col == "h")).sum())
            code, sup = code_and_sup(n, ex, 0, P, H, h, V, unverified_m=unv_m)

            # Detailed WT breakdown for log verification
            slice_bks = set(bk_series[msk].unique())
            n_wt_h = len(slice_bks & (mm_H_bks[inv_name] | bl_H_bks[inv_name] | fs_e_H_bks[inv_name] | fs_tm_H_bks[inv_name]))
            n_mm = len(slice_bks & mm_H_bks[inv_name])
            n_bl = len(slice_bks & bl_H_bks[inv_name])
            n_fe = len(slice_bks & fs_e_H_bks[inv_name])
            n_ft = len(slice_bks & fs_tm_H_bks[inv_name])
            print(
                f"    {inv_name:15s} | {tag:22s} | n={n:7d} M={ex:4d} P={P:5d} H={H:6d} ({100*H/n:5.2f}%) h={h:6d} "
                f"[WT_H={n_wt_h:5d}: E={n_mm} I={n_bl} S={n_fe} T={n_ft}] -> {code}"
            )

            if inv_name == "unistab":
                unistab_mgrk_rows.append({
                    "dataset": tag,
                    "n": n,
                    "n_groups": int(mg.loc[msk, "code_wt"].nunique()),
                    "M": ex,
                    "m": 0,
                    "P": P,
                    "H": H,
                    "h": h,
                    "V": V,
                    "unistab_code": code,
                    "unistab_sup": sup,
                    "method": "4part_mmseqs_blosum_foldseek",
                    "note": note_txt,
                })

            for mname in inv_to_model_names[inv_name]:
                matrix_mgrk_rows.append({
                    "model": mname,
                    "dataset": tag,
                    "rho": np.nan,
                    "inventory": inv_name,
                    "n": float(n),
                    "exact": ex,
                    "constituent": 0,
                    "P": P,
                    "H": H,
                    "h": h,
                    "D": 0,
                    "V": V,
                    "bad": 0,
                    "note": note_txt if note_txt else np.nan,
                    "code": code,
                    "sup": sup if sup else np.nan,
                })

    # -------------------------------------------------------------------------
    # B. Exact ESM3ΔG (`esm3dg_mgnify`) exclusive M / P / H / h / # audit
    # -------------------------------------------------------------------------
    if (not skip_esm3dg) and ("--skip-esm3dg" not in sys.argv):
        print("[4g/6] Computing exact exclusive ESM3ΔG (esm3dg_mgnify) MGnify & Rocklin overlap...")
        mg_idx = pd.read_csv(LEAK_DATA / "raw" / "mgnify_index.csv", usecols=["split", "seq"])
        tr_seqs_e3 = set(mg_idx.loc[mg_idx["split"] == "train", "seq"].dropna().astype(str))
        print(f"    ESM3ΔG mgnify_index train unique seqs: {len(tr_seqs_e3):,}")

        e3_exact = aa_series.isin(tr_seqs_e3)
        wt_series = mg["wt_seq"].astype(str)
        e3_wt_in = wt_series.isin(tr_seqs_e3)

        non_tr_wts = sc_df[~sc_df["wt_seq"].astype(str).isin(tr_seqs_e3)]
        print(f"    Non-train MGnify+Rocklin WTs to MMseqs2 vs mgnify_train.fa: {len(non_tr_wts):,}")

        e3_wt_cls: dict[str, str] = {}
        if len(non_tr_wts) > 0:
            with tempfile.TemporaryDirectory(prefix="e3_vs_mg_") as td:
                q_fa = os.path.join(td, "q.fa")
                m8_p = os.path.join(td, "out.m8")
                tmp_d = os.path.join(td, "tmp")
                with open(q_fa, "w") as fh:
                    for r in non_tr_wts.itertuples(index=False):
                        fh.write(f">{r.code_wt}\n{r.wt_seq}\n")
                subprocess.run(
                    [
                        MMSEQS_BIN, "easy-search", q_fa, str(LEAK_DATA / "raw" / "mgnify_train.fa"), m8_p, tmp_d,
                        "-s", "7.5", "-e", "10", "--max-seqs", "500", "--threads", "8",
                        "--format-output", "query,target,fident,alnlen,qlen,tlen,evalue,bits,qcov",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if os.path.exists(m8_p) and os.path.getsize(m8_p) > 0:
                    m8_e3 = pd.read_csv(
                        m8_p,
                        sep="\t",
                        names=["q", "t", "fident", "alnlen", "qlen", "tlen", "evalue", "bits", "qcov"],
                    )
                    by_q_e3: dict[str, list] = collections.defaultdict(list)
                    for r in m8_e3.itertuples(index=False):
                        by_q_e3[str(r.q)].append(
                            (float(r.fident), int(r.alnlen), int(r.qlen), int(r.tlen), float(r.evalue), float(r.qcov))
                        )
                    for r in non_tr_wts.itertuples(index=False):
                        e3_wt_cls[str(r.code_wt)] = classify_mmseqs_hits(str(r.wt_seq), set(), by_q_e3.get(str(r.code_wt), []))
                else:
                    for r in non_tr_wts.itertuples(index=False):
                        e3_wt_cls[str(r.code_wt)] = "none"

        e3_cls_col = mg["code_wt"].map(lambda c: e3_wt_cls.get(str(c), "none"))
        for tag, msk, note_txt in slices:
            n = int(msk.sum())
            ex = int((msk & e3_exact).sum())
            rem = msk & (~e3_exact)
            P_exact_wt = rem & e3_wt_in
            P_mm = rem & (~e3_wt_in) & (e3_cls_col == "sameprot")
            P = int((P_exact_wt | P_mm).sum())
            rem2 = rem & (~P_exact_wt) & (~P_mm)
            H = int((rem2 & (e3_cls_col == "H")).sum())
            h = int((rem2 & (e3_cls_col == "h")).sum())
            bad = 1 if tag.startswith("mgnify") else 0
            code, sup = code_and_sup(n, ex, 0, P, H, h, 0, bad=bad)
            print(f"    esm3dg_mgnify   | {tag:22s} | n={n:7d} M={ex:6d} P={P:6d} H={H:6d} h={h:6d}{' #' if bad else ''} -> {code}")
            matrix_mgrk_rows.append({
                "model": "ESM3dG",
                "dataset": tag,
                "rho": np.nan,
                "inventory": "esm3dg_mgnify",
                "n": float(n),
                "exact": ex,
                "constituent": 0,
                "P": P,
                "H": H,
                "h": h,
                "D": 0,
                "V": 0,
                "bad": bad,
                "note": f"Trained on MGnify Stability ({note_txt}); exclusive M/P/H/h counts",
                "code": code,
                "sup": sup if sup else np.nan,
            })
    else:
        print("[4g/6] Skipping ESM3ΔG MGnify/Rocklin MMseqs2 (preserving existing verified # rows).")

    # -------------------------------------------------------------------------
    # C. Rosetta on MGnify & Rocklin (0 exact/same-protein Rocklin-2017 matches -> clean)
    # -------------------------------------------------------------------------
    for tag, msk, note_txt in slices:
        n = int(msk.sum())
        v_cnt = int(mg.loc[msk, "code_wt"].astype(str).str.match(ROCKLIN2017).sum())
        code, sup = code_and_sup(n, 0, 0, 0, 0, 0, v_cnt)
        matrix_mgrk_rows.append({
            "model": "Rosetta",
            "dataset": tag,
            "rho": np.nan,
            "inventory": "rosetta_beta_nov16",
            "n": float(n),
            "exact": 0,
            "constituent": 0,
            "P": 0,
            "H": 0,
            "h": 0,
            "D": 0,
            "V": v_cnt,
            "bad": 0,
            "note": f"0 exact Rocklin-2017 calibration matches; global physics score function ({note_txt})",
            "code": code,
            "sup": sup if sup else np.nan,
        })

    return unistab_mgrk_rows, matrix_mgrk_rows


def audit_proteingym_hr_heldout() -> list[dict]:
    """Compute exact ProteinGym all-217 (`PG avg`) and HR-heldout 176 (`proteingym_hr_heldout`)
    leakage rows for `esm3dg_mgnify`, `esmtherm`, `ifum`, `ddgemb_s2450`, and `ddmut` using
    the precomputed Oct2026 MMseqs2 + Foldseek + sequence-index corpus (`LEAK_DATA`).
    """
    print("[PG-HO] Computing exact ProteinGym all-217 & HR-heldout 176 rows for external models...")
    flags = pd.read_csv(FLAGS_CSV, dtype={"item_id": str})
    pg_held = set(flags.loc[(flags["dataset"] == "proteingym") & (~flags["homologous"].astype(bool)), "item_id"])

    pg_all = pd.read_pickle(LEAK_DATA / "testsets" / "proteingym.pkl")
    pg_all["DMS"] = pg_all["pid"].str.replace("^pg:", "", regex=True)
    pg_ho = pg_all[pg_all["DMS"].isin(pg_held)].copy()
    assert len(pg_ho) == 2367688 and pg_ho["DMS"].nunique() == 176, (len(pg_ho), pg_ho["DMS"].nunique())

    prots = pd.read_pickle(LEAK_DATA / "proteins.pkl")
    seq_lens = dict(zip(prots["pid"], prots["seq"].str.len()))
    fam_map = dict(zip(prots["pid"], prots["family"]))
    lib = pd.read_pickle(LEAK_DATA / "megascale_libraries.pkl")
    msv = pd.read_pickle(LEAK_DATA / "megascale_variants.pkl")
    msv = msv[msv["mutation"].notna()]

    pairs = pd.read_csv(LEAK_DATA / "mmseqs_pairs.csv")
    mm_adj: dict[str, list] = collections.defaultdict(list)
    for a, b, fid, ev, al in zip(pairs["p"], pairs["q"], pairs["fident"], pairs["evalue"], pairs["alnlen"]):
        mm_adj[a].append((b, float(fid), float(ev), int(al)))
        mm_adj[b].append((a, float(fid), float(ev), int(al)))

    fs_df = pd.read_pickle(LEAK_DATA / "foldseek_hits_dom_pg.pkl")
    fs_adj: dict[str, list] = collections.defaultdict(list)
    for r in fs_df.itertuples(index=False):
        fs_adj[r.q_pid].append((r.t_pid, float(r.struct_evalue), float(r.qcov), float(r.qtmscore)))

    def classify_pid(pid: str, inv_pids: set[str], inv_fams: set[int]) -> str:
        if fam_map.get(pid) in inv_fams:
            return "sameprot"
        L = seq_lens.get(pid, 0)
        if L <= 0:
            return "none"
        seq_hits = [(fid, al / L, ev) for q, fid, ev, al in mm_adj.get(pid, ()) if q in inv_pids]
        struct_hits = [(ev, cov, qtm) for t, ev, cov, qtm in fs_adj.get(pid, ()) if t in inv_pids]
        return classify_hits(seq_hits, struct_hits)

    out_rows: list[dict] = []

    # 1. ESM3ΔG (`esm3dg_mgnify`) from precomputed test_vs_mgnify_s75.m8 + mgnify_train.fa (exact 0 mutant matches verified)
    m8_e3 = pd.read_csv(
        LEAK_DATA / "raw" / "test_vs_mgnify_s75.m8",
        sep="\t",
        header=None,
        names=["q", "t", "fident", "alnlen", "qlen", "tlen", "evalue", "bits"],
    )
    m8_pg = m8_e3[m8_e3["q"].astype(str).str.startswith("pg:")].copy()
    m8_pg["cov"] = m8_pg["alnlen"] / m8_pg["qlen"].replace(0, np.nan)
    hits_e3: dict[str, list] = collections.defaultdict(list)
    for q, f, c, e in zip(m8_pg["q"], m8_pg["fident"], m8_pg["cov"], m8_pg["evalue"]):
        hits_e3[str(q)].append((float(f), float(c), float(e)))
    # Check exact WT seq match against mgnify_train.fa
    train_hashes = set()
    with open(LEAK_DATA / "raw" / "mgnify_train.fa") as fh:
        for line in fh:
            if not line.startswith(">"):
                train_hashes.add(_sha1(line.strip()))
    pg_pids = pg_all[["pid", "seq"]].drop_duplicates("pid")
    e3_cls = {}
    for r in pg_pids.itertuples(index=False):
        if _sha1(str(r.seq)) in train_hashes:
            e3_cls[str(r.pid)] = "sameprot"
        else:
            e3_cls[str(r.pid)] = classify_hits(hits_e3.get(str(r.pid), []))

    for ds_key, sub_df in (("PG avg", pg_all), ("proteingym_hr_heldout", pg_ho)):
        rc = sub_df["pid"].map(lambda x: e3_cls.get(str(x), "none")).value_counts().to_dict()
        n = len(sub_df)
        P, H, h = int(rc.get("sameprot", 0)), int(rc.get("H", 0)), int(rc.get("h", 0))
        code, sup = code_and_sup(n, 0, 0, P, H, h, 0)
        print(f"    esm3dg_mgnify | {ds_key:22s} | n={n:7d} P={P:5d} H={H:5d} h={h:6d} -> {code}")
        out_rows.append({
            "model": "ESM3dG",
            "dataset": ds_key,
            "rho": np.nan,
            "inventory": "esm3dg_mgnify",
            "n": float(n),
            "exact": 0,
            "constituent": 0,
            "P": P,
            "H": H,
            "h": h,
            "D": 0,
            "V": 0,
            "bad": 0,
            "note": np.nan,
            "code": code,
            "sup": sup if sup else np.nan,
        })

    # 2. ESMtherm & IFUM on PG all-217 and PG HR-heldout 176 (exact mutant sequence join on sameprot assays!)
    et_df = pd.read_csv(LEAK_DATA / "raw" / "esmtherm_pcbi.1012248.s006.csv", usecols=["split", "sequence"])
    et_tr_seqs = set(et_df.loc[et_df["split"] == "train", "sequence"].dropna().astype(str))
    et_val_seqs = set(et_df.loc[et_df["split"] == "val", "sequence"].dropna().astype(str))
    et_meta = pd.read_csv(LEAK_DATA / "esmtherm_train_proteins.csv")
    et_tr_sc = {norm_wt_name(x)[1] for x in et_meta.loc[et_meta["split"].isin(("train", "val")), "code"].astype(str)}
    et_pids = expand_lib_pids(lib, et_tr_sc)
    et_fams = {fam_map[p] for p in et_pids if p in fam_map}

    ifum_meta = pd.read_csv(LEAK_DATA / "ifum_train_proteins.csv")
    if_tr_codes = {norm_wt_name(x)[1] for x in ifum_meta.loc[ifum_meta["split"] == "train", "code"].astype(str)}
    if_vt_codes = {norm_wt_name(x)[1] for x in ifum_meta.loc[ifum_meta["split"] != "train", "code"].astype(str)}
    if_pids = expand_lib_pids(lib, if_tr_codes)
    if_vt_pids = expand_lib_pids(lib, if_vt_codes)
    if_fams = {fam_map[p] for p in if_pids if p in fam_map}
    if_vt_fams = {fam_map[p] for p in if_vt_pids if p in fam_map}

    # Build IFUM Dataset2 mutant seqs only for libraries matching PG sameprot families (very fast!)
    d2 = msv[pd.to_numeric(msv["dG_ML"], errors="coerce").notna()]
    pg_fams_all = {fam_map.get(p) for p in pg_all["pid"].unique()}
    rel_codes = {c for c in lib.index if fam_map.get("lib:" + str(c)) in pg_fams_all}
    d2_rel = d2[d2["code"].isin(rel_codes)]
    if_tr_mseqs: set[str] = set()
    if_vt_mseqs: set[str] = set()
    for c, cwt, m in zip(d2_rel["code"], d2_rel["code_wt"], d2_rel["mutation"]):
        ms = mutant_seq(str(lib.at[c, "wt_seq"]), str(m))
        if not ms:
            continue
        if cwt in if_tr_codes:
            if_tr_mseqs.add(ms)
        elif cwt in if_vt_codes:
            if_vt_mseqs.add(ms)

    pg_uniq_pids = list(pg_all["pid"].unique())
    for inv_name, mnames, inv_pids, inv_fams, tr_mseqs, val_mseqs, val_fams, unv_m in [
        ("esmtherm", ["ESMtherm"], et_pids, et_fams, et_tr_seqs, et_val_seqs, et_fams, False),
        ("ifum", ["IFUM (WT backbone)", "IFUM (native, ESMFold)"], if_pids, if_fams, if_tr_mseqs, if_vt_mseqs, if_vt_fams, True),
    ]:
        rel_map = {pid: classify_pid(pid, inv_pids, inv_fams) for pid in pg_uniq_pids}
        val_sp_pids = {pid for pid in pg_uniq_pids if fam_map.get(pid) in val_fams}
        sp_pids = {pid for pid, c in rel_map.items() if c == "sameprot"} | val_sp_pids

        # Compute exact & val counts per pid (only expanding mutant sequences on sameprot assays)
        pid_counts = {}
        for pid, g in pg_all.groupby("pid", sort=False):
            cls = rel_map[pid]
            n_g = len(g)
            ex = V = 0
            if pid in sp_pids:
                for seq, mut in zip(g["seq"], g["mutation"]):
                    ms = mutant_seq(seq, mut)
                    if ms and ms in tr_mseqs:
                        ex += 1
                    elif ms and ms in val_mseqs:
                        V += 1
            P = max(0, n_g - ex) if cls == "sameprot" else 0
            H = n_g if cls == "H" else 0
            h = n_g if cls == "h" else 0
            pid_counts[pid] = (n_g, ex, P, H, h, V)

        for ds_key, sub_df in (("PG avg", pg_all), ("proteingym_hr_heldout", pg_ho)):
            sub_pids = sub_df["pid"].unique()
            n = sum(pid_counts[p][0] for p in sub_pids)
            ex = sum(pid_counts[p][1] for p in sub_pids)
            P = sum(pid_counts[p][2] for p in sub_pids)
            H = sum(pid_counts[p][3] for p in sub_pids)
            h = sum(pid_counts[p][4] for p in sub_pids)
            V = sum(pid_counts[p][5] for p in sub_pids)
            code, sup = code_and_sup(n, ex, 0, P, H, h, V, unverified_m=unv_m)
            print(f"    {inv_name:13s} | {ds_key:22s} | n={n:7d} M={ex:6d} P={P:6d} H={H:6d} h={h:6d} V={V:5d} -> {code}")
            for mn in mnames:
                out_rows.append({
                    "model": mn,
                    "dataset": ds_key,
                    "rho": np.nan,
                    "inventory": inv_name,
                    "n": float(n),
                    "exact": ex,
                    "constituent": 0,
                    "P": P,
                    "H": H,
                    "h": h,
                    "D": 0,
                    "V": V,
                    "bad": 0,
                    "note": np.nan,
                    "code": code,
                    "sup": sup if sup else np.nan,
                })

    # 3. DDGemb (`ddgemb_s2450`) & DDMut (`ddmut`) protein-level homology on PG all-217 & HR-heldout 176
    for inv_name, mname, prefixes in [
        ("ddgemb_s2450", "DDGemb", ("inv:ddgemb2450:",)),
        ("ddmut", "DDMut", ("inv:ddmut9028:", "inv:ddmutsm1662:")),
    ]:
        inv_pids = {str(p) for p in prots["pid"] if str(p).startswith(prefixes)}
        inv_fams = {fam_map[p] for p in inv_pids if p in fam_map}
        rel_map = {pid: classify_pid(pid, inv_pids, inv_fams) for pid in pg_uniq_pids}
        for ds_key, sub_df in (("PG avg", pg_all), ("proteingym_hr_heldout", pg_ho)):
            rc = sub_df["pid"].map(rel_map).value_counts().to_dict()
            n = len(sub_df)
            P, H, h = int(rc.get("sameprot", 0)), int(rc.get("H", 0)), int(rc.get("h", 0))
            code, sup = code_and_sup(n, 0, 0, P, H, h, 0)
            print(f"    {inv_name:13s} | {ds_key:22s} | n={n:7d} P={P:6d} H={H:6d} h={h:6d} -> {code}")
            out_rows.append({
                "model": mname,
                "dataset": ds_key,
                "rho": np.nan,
                "inventory": inv_name,
                "n": float(n),
                "exact": 0,
                "constituent": 0,
                "P": P,
                "H": H,
                "h": h,
                "D": 0,
                "V": 0,
                "bad": 0,
                "note": "Protein-level sequence+structure audit (model not evaluated on ProteinGym)",
                "code": code,
                "sup": sup if sup else np.nan,
            })

    return out_rows


def update_sqlite_from_csvs() -> None:
    """Rebuild inventories, cells, pg_per_dms, and unistab_summary tables in leak_audit.sqlite
    from the committed reference CSVs, preserving all other 8 tables and extra DMS rows in cells."""
    print("[6/6] Updating leak_audit.sqlite...")
    inv_df = pd.read_csv(REF_DIR / "leak_audit_inventories.csv")
    mat_new = pd.read_csv(REF_DIR / "leak_audit_matrix.csv")
    pg_new = pd.read_csv(REF_DIR / "leak_audit_pg_per_dms.csv")
    u_all = pd.read_csv(REF_DIR / "leak_audit_unistab.csv")

    db_path = REF_DIR / "leak_audit.sqlite"
    con = sqlite3.connect(db_path)
    try:
        cells_old = pd.read_sql("SELECT * FROM cells", con)
        col_rename = {
            "P": "same_protein",
            "H": "strong_homolog",
            "h": "weak_homolog",
            "D": "documented",
            "V": "validation",
            "bad": "invalid",
        }
        mat_cells = mat_new.rename(columns=col_rename)[list(cells_old.columns)]
        mat_keys = set(zip(mat_cells["model"].astype(str), mat_cells["dataset"].astype(str)))
        existing_cells_rho = {
            (str(r.model), str(r.dataset)): r.rho
            for r in cells_old.itertuples(index=False)
            if pd.notna(r.rho)
        }
        for i, r in mat_cells.iterrows():
            key = (str(r["model"]), str(r["dataset"]))
            if pd.isna(r["rho"]) and key in existing_cells_rho:
                mat_cells.at[i, "rho"] = existing_cells_rho[key]

        keep_extra_mask = [
            (str(m), str(d)) not in mat_keys
            for m, d in zip(cells_old["model"], cells_old["dataset"])
        ]
        cells_new = pd.concat([cells_old.loc[keep_extra_mask], mat_cells], ignore_index=True)

        pg_sql = pg_new.rename(columns={"H": "strong_homolog", "h": "weak_homolog"})
        u_sql = u_all.rename(
            columns={
                "M": "exact",
                "m": "constituent",
                "P": "same_protein",
                "H": "strong_homolog",
                "h": "weak_homolog",
                "V": "validation",
            }
        )

        inv_df.to_sql("inventories", con, if_exists="replace", index=False)
        cells_new.to_sql("cells", con, if_exists="replace", index=False)
        pg_sql.to_sql("pg_per_dms", con, if_exists="replace", index=False)
        u_sql.to_sql("unistab_summary", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_cells ON cells(model, dataset)")
        con.commit()

        print("    SQLite table row counts:")
        for (tname,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall():
            cnt = con.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
            print(f"      {tname:26s}: {cnt:6d}")
    finally:
        con.close()

    # Smoke-test LeakAuditIndex integration
    from analysis.scripts._si_table_conventions import LEAK_INDEX
    LEAK_INDEX.reload()
    assert LEAK_INDEX.has_unistab_inv, "LEAK_INDEX failed to detect unistab inventory!"
    print("\n[Verification] LEAK_INDEX checks:")
    for model, ds, canon_flag in [
        ("ESM-MSR", "mgnify_hr_heldout", False),
        ("ESM-MSR", "rocklin_hr_heldout", False),
        ("ESM-MSR", "mgnify_hr_heldout", True),
        ("ESM-MSR", "rocklin_hr_heldout", True),
        ("UniStab", "tsu_capped_test", False),
        ("UniStab", "s461", False),
        ("UniStab", "ssym", False),
        ("UniStab", "ptmulc", False),
        ("UniStab", "m1261c", False),
        ("UniStab", "domainome_heldout", False),
        ("UniStab", "proteingym_heldout", False),
        ("UniStab", "mgnify_hr_heldout", False),
        ("UniStab", "rocklin_hr_heldout", False),
        ("UniStab", "tsuboyama_mega_test", False),
        ("Rosetta", "s2648", False),
        ("Rosetta", "q3421", False),
        ("Rosetta", "ptmulc", False),
        ("Rosetta", "m1261c", False),
        ("Rosetta", "mgnify_hr_heldout", False),
        ("Rosetta", "rocklin_hr_heldout", False),
        ("ESM3ΔG", "mgnify_hr_heldout", False),
        ("ESM3ΔG", "rocklin_hr_heldout", False),
        ("GeoDDG-3D", "mgnify_hr_heldout", False),
        ("GeoDDG-3D", "rocklin_hr_heldout", False),
        ("ESMtherm", "mgnify_hr_heldout", False),
        ("ESMtherm", "rocklin_hr_heldout", False),
        ("IFUM", "mgnify_hr_heldout", False),
        ("IFUM", "rocklin_hr_heldout", False),
        ("DDMut", "mgnify_hr_heldout", False),
        ("DDMut", "rocklin_hr_heldout", False),
        ("DDGemb", "mgnify_hr_heldout", False),
        ("DDGemb", "rocklin_hr_heldout", False),
    ]:
        code = LEAK_INDEX.lookup_code(model, ds, canonical_megascale=canon_flag)
        lk = LEAK_INDEX.is_leaked(model, ds, canonical_megascale=canon_flag)
        lbl = f"{model} (canon)" if canon_flag else model
        print(f"    {lbl:18s} | {ds:20s} | code={code or '---':28s} | leaked={lk}")
    print("\n[DONE] Leakage audit reference bundle successfully updated.")


def _upsert_matrix_csv(upserts: list[dict]) -> None:
    mat_path = REF_DIR / "leak_audit_matrix.csv"
    mat = pd.read_csv(mat_path)
    existing_rho = {
        (str(r.model), str(r.dataset)): r.rho
        for r in mat.itertuples(index=False)
        if pd.notna(r.rho)
    }
    upsert_df = pd.DataFrame(upserts, columns=list(mat.columns))
    for i, r in upsert_df.iterrows():
        key = (str(r["model"]), str(r["dataset"]))
        if pd.isna(r["rho"]) and key in existing_rho:
            upsert_df.at[i, "rho"] = existing_rho[key]

    upsert_keys = set(zip(upsert_df["model"].astype(str), upsert_df["dataset"].astype(str)))
    keep_mask = [
        (str(m), str(d)) not in upsert_keys
        for m, d in zip(mat["model"], mat["dataset"])
    ]
    mat_new = pd.concat([mat.loc[keep_mask], upsert_df], ignore_index=True)
    atomic_to_csv(mat_new, mat_path, index=False)
    print(f"    Updated {mat_path}: {len(mat)} -> {len(mat_new)} rows (upserted {len(upsert_df)} rows)")


def main() -> None:
    if "--sqlite-only" in sys.argv:
        update_sqlite_from_csvs()
        return

    if "--pg-heldout-only" in sys.argv:
        pg_rows = audit_proteingym_hr_heldout()
        _upsert_matrix_csv(pg_rows)
        update_sqlite_from_csvs()
        return

    if "--mgrk-4part-only" in sys.argv:
        uinv = load_unistab_inventory()
        print(f"Loaded UniStab inventory: {len(uinv['tr_pids'])} train WTs ({len(uinv['tr_df']):,} rows), "
              f"{len(uinv['val_pids'])} val WTs ({len(uinv['val_df']):,} rows)")
        u_mgrk_rows, matrix_mgrk_rows = audit_mgnify_and_rocklin(uinv, skip_esm3dg=True)

        # Update leak_audit_unistab.csv in-place for the 5 MGnify/Rocklin slices
        u_path = REF_DIR / "leak_audit_unistab.csv"
        u_old = pd.read_csv(u_path)
        u_order = [
            "tsu_capped_val", "tsu_capped_test",
            "tsuboyama_mega_val", "tsuboyama_mega_test",
            "s571", "s783", "s2648", "s8754", "s669", "s461", "ssym",
            "q3421", "k3822", "k2369", "ptmul", "ptmuld", "m1261", "ptmulc", "m1261c",
            "domainome", "domainome_hr_heldout",
            "PG avg", "proteingym_hr_heldout",
            "mgnify_all", "mgnify_hr_heldout", "mgnify_hr_heldout_ge10",
            "rocklin_all", "rocklin_hr_heldout",
        ]
        u_new = pd.concat([u_old, pd.DataFrame(u_mgrk_rows)], ignore_index=True)
        u_new = u_new.drop_duplicates(subset=["dataset"], keep="last")
        u_new["_ord"] = u_new["dataset"].map(lambda d: u_order.index(d) if d in u_order else 999)
        u_new = u_new.sort_values(["_ord", "dataset"]).drop(columns=["_ord"]).reset_index(drop=True)
        atomic_to_csv(u_new, u_path, index=False)
        print(f"    Updated {u_path} ({len(u_new)} rows)")

        _upsert_matrix_csv(matrix_mgrk_rows)
        update_sqlite_from_csvs()
        return

    uinv = load_unistab_inventory()
    print(f"Loaded UniStab inventory: {len(uinv['tr_pids'])} train WTs ({len(uinv['tr_df']):,} rows), "
          f"{len(uinv['val_pids'])} val WTs ({len(uinv['val_df']):,} rows)")

    # 1. UniStab pg_per_dms (217 assays)
    u_pg_df = compute_unistab_pg_per_dms(uinv)

    # 2. UniStab curated multi-mutants (ptmulc, m1261c)
    u_cur_rows = compute_unistab_curated_multi(uinv)

    # 3. Rosetta curated multi-mutants (ptmulc, m1261c)
    ros_cur = compute_rosetta_curated_multi()

    # 4. MGnify & Rocklin audits across inventories
    u_mgrk_rows, matrix_mgrk_rows = audit_mgnify_and_rocklin(uinv)

    # -------------------------------------------------------------------------
    # 5. Assemble leak_audit_unistab.csv and all upsert rows for leak_audit_matrix.csv
    # -------------------------------------------------------------------------
    print("[5/6] Assembling leak_audit_unistab.csv and upserting leak_audit_matrix.csv...")
    u_base = pd.read_csv(UNISTAB_AUDIT_CSV)
    # Map pre-audited dataset labels to canonical leak_audit_matrix dataset keys
    u_ds_map = {
        "domainome_all522": "domainome",
        "domainome_held436": "domainome_hr_heldout",
        "proteingym_all217": "PG avg",
        "proteingym_held176": "proteingym_hr_heldout",
        "mega_splits-val": "tsuboyama_mega_val",
        "mega_splits-test": "tsuboyama_mega_test",
        "mg_mgnify": "mgnify_all",
        "mg_rocklin": "rocklin_all",
    }
    u_base["dataset"] = u_base["dataset"].map(lambda x: u_ds_map.get(x, x))
    u_extra = pd.DataFrame(u_cur_rows + u_mgrk_rows)
    u_all = pd.concat([u_base, u_extra], ignore_index=True)
    # Clean ordering and dedupe
    u_order = [
        "tsu_capped_val", "tsu_capped_test",
        "tsuboyama_mega_val", "tsuboyama_mega_test",
        "s571", "s783", "s2648", "s8754", "s669", "s461", "ssym",
        "q3421", "k3822", "k2369", "ptmul", "ptmuld", "m1261", "ptmulc", "m1261c",
        "domainome", "domainome_hr_heldout",
        "PG avg", "proteingym_hr_heldout",
        "mgnify_all", "mgnify_hr_heldout", "mgnify_hr_heldout_ge10",
        "rocklin_all", "rocklin_hr_heldout",
    ]
    u_all = u_all.drop_duplicates(subset=["dataset"], keep="last")
    u_all["_ord"] = u_all["dataset"].map(lambda d: u_order.index(d) if d in u_order else 999)
    u_all = u_all.sort_values(["_ord", "dataset"]).drop(columns=["_ord"]).reset_index(drop=True)
    atomic_to_csv(u_all, REF_DIR / "leak_audit_unistab.csv", index=False)
    print(f"    Wrote {REF_DIR / 'leak_audit_unistab.csv'} ({len(u_all)} rows)")

    # Build upsert rows for leak_audit_matrix.csv
    upserts: list[dict] = []

    # 5a. UniStab rows
    for r in u_all.itertuples(index=False):
        row = {
            "model": "UniStab",
            "dataset": r.dataset,
            "rho": np.nan,
            "inventory": "unistab",
            "n": float(r.n),
            "exact": int(r.M),
            "constituent": int(r.m),
            "P": int(r.P),
            "H": int(r.H),
            "h": int(r.h),
            "D": 0,
            "V": int(r.V),
            "bad": 0,
            "note": r.note if pd.notna(r.note) and str(r.note).strip() else np.nan,
            "code": r.unistab_code,
            "sup": r.unistab_sup if pd.notna(r.unistab_sup) and str(r.unistab_sup).strip() else np.nan,
        }
        upserts.append(row)
        # Also add PG DMS mean and PG Stability aliases matching existing matrix convention
        if r.dataset == "PG avg":
            for alias in ("PG DMS mean", "PG Stability"):
                alias_row = dict(row)
                alias_row["dataset"] = alias
                upserts.append(alias_row)

    # 5b. Rosetta external 12 rows from leak_audit_rosetta.csv + curated ptmulc/m1261c + canonical mega val/test
    ros_csv = pd.read_csv(REF_DIR / "leak_audit_rosetta.csv")
    ext12 = {"s571", "s783", "s2648", "s8754", "s669", "s461", "ssym", "q3421", "k3822", "k2369", "ptmul", "ptmuld"}
    for r in ros_csv.itertuples(index=False):
        if r.dataset in ext12:
            code, sup = code_and_sup(int(r.n), V=int(r.n_tuned))
            upserts.append({
                "model": "Rosetta",
                "dataset": r.dataset,
                "rho": np.nan,
                "inventory": "rosetta_beta_nov16",
                "n": float(r.n),
                "exact": 0,
                "constituent": 0,
                "P": 0,
                "H": 0,
                "h": 0,
                "D": 0,
                "V": int(r.n_tuned),
                "bad": 0,
                "note": f"beta_nov16 tuning data: {r.basis} (sameprot={int(r.n_sameprot)})",
                "code": code,
                "sup": sup if sup else np.nan,
            })

    for ds_name, (n_val, v_cnt, sp_cnt) in ros_cur.items():
        code, sup = code_and_sup(n_val, V=v_cnt)
        upserts.append({
            "model": "Rosetta",
            "dataset": ds_name,
            "rho": np.nan,
            "inventory": "rosetta_beta_nov16",
            "n": float(n_val),
            "exact": 0,
            "constituent": 0,
            "P": 0,
            "H": 0,
            "h": 0,
            "D": 0,
            "V": int(v_cnt),
            "bad": 0,
            "note": f"beta_nov16 tuning data: Kellogg-2011 constituent substitutions (PDB/SIFTS; sameprot={sp_cnt})",
            "code": code,
            "sup": sup if sup else np.nan,
        })

    if CANON_AUDIT_CSV.exists():
        cam = pd.read_csv(CANON_AUDIT_CSV)
        for r in cam[cam["inventory"] == "rosetta_beta_nov16"].itertuples(index=False):
            code, sup = code_and_sup(int(r.n), V=int(r.V))
            upserts.append({
                "model": "Rosetta",
                "dataset": r.dataset,
                "rho": np.nan,
                "inventory": "rosetta_beta_nov16",
                "n": float(r.n),
                "exact": 0,
                "constituent": 0,
                "P": 0,
                "H": 0,
                "h": 0,
                "D": 0,
                "V": int(r.V),
                "bad": 0,
                "note": "beta_nov16 tuning data: Rocklin 2017 design library (protein level)",
                "code": code,
                "sup": sup if sup else np.nan,
            })

    # 5c. MGnify & Rocklin rows + ProteinGym all-217 / HR-heldout 176 rows
    seen_u = {(r["model"], r["dataset"]) for r in upserts}
    for r in matrix_mgrk_rows + audit_proteingym_hr_heldout():
        if (r["model"], r["dataset"]) not in seen_u:
            upserts.append(r)
            seen_u.add((r["model"], r["dataset"]))

    # Merge upserts into leak_audit_matrix.csv preserving existing rho values
    _upsert_matrix_csv(upserts)

    # 5d. Update leak_audit_inventories.csv
    inv_path = REF_DIR / "leak_audit_inventories.csv"
    inv_df = pd.read_csv(inv_path)
    new_invs = pd.DataFrame([
        {
            "inventory": "unistab",
            "description": (
                "UniStab (released weights/unistab.ckpt): MegaScale all.csv filtered by splits.pkl train "
                "(239 WT_names, 373,325 rows: 341,242 substitutions + 32,083 indels); "
                "selected on val (31 WT_names, 43,070 rows; best-epoch=06)"
            ),
            "provenance": "UniStab repos/UniStab/data/mega/{all.csv,splits.pkl} (= data/mega_splits.pkl)",
            "evidence": "row-level verified",
        },
        {
            "inventory": "esm_msr_mega",
            "description": (
                "Canonical MegaScale split (mega_splits.pkl train=239 WT_names, val=31 WT_names, test=28 WT_names): "
                "all substitutions on the 239 parent domains (249 expanded lib:* PIDs); used for canonical-split sensitivity controls"
            ),
            "provenance": "data/mega_splits.pkl + Tsuboyama2023_Dataset2_Dataset3_20230416.csv",
            "evidence": "row-level verified",
        },
    ])
    inv_df = inv_df[~inv_df["inventory"].isin(set(new_invs["inventory"]))]
    inv_df = pd.concat([inv_df, new_invs], ignore_index=True)
    atomic_to_csv(inv_df, inv_path, index=False)
    print(f"    Updated {inv_path}: {len(inv_df)} inventories")

    # 5e. Update leak_audit_pg_per_dms.csv
    pg_path = REF_DIR / "leak_audit_pg_per_dms.csv"
    pg_old = pd.read_csv(pg_path)
    pg_old = pg_old[pg_old["inventory"] != "unistab"]
    pg_new = pd.concat([pg_old, u_pg_df[list(pg_old.columns)]], ignore_index=True)
    atomic_to_csv(pg_new, pg_path, index=False)
    print(f"    Updated {pg_path}: {len(pg_old)} -> {len(pg_new)} rows (inventories={sorted(pg_new['inventory'].unique().tolist())})")

    # -------------------------------------------------------------------------
    # 6. Update leak_audit.sqlite preserving all existing tables + extra DMS rows
    # -------------------------------------------------------------------------
    update_sqlite_from_csvs()


if __name__ == "__main__":
    main()
