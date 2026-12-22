#!/usr/bin/env python3
"""Prepare canonical M1261 benchmark files matching the PTMUL schema.

Reads the official GeoStab M1261.csv (1,261 multi-mutant entries, 1,005 unique
variants, 133 PDB chains; Gonglab-THU/GeoStab/data/ddG/M1261.csv) and writes:
  1. data/preprocessed/m1261_mapped.csv   (matches ptmul_mapped.csv schema)
  2. baselines/public/_tasks/m1261.csv.gz (matches _tasks/ptmul.csv.gz schema)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd
from esm.utils.structure.protein_chain import ProteinChain

from esm_msr import inference, utils
from esm_msr.preprocess import get_pdb_to_seq_mapping, get_seq, normalize_mapped_df

DEFAULT_RAW = Path(os.environ.get("M1261_RAW_CSV", str(REPO_ROOT / "data" / "M1261_geostab.csv")))
DEFAULT_STRUCT_LOCAL = Path(os.environ.get("MSR_STRUCTURES_DIR", str(REPO_ROOT / "data" / "structures")))
CLUSTER_STRUCT_STR = os.environ.get("MSR_TASK_STRUCTURES_DIR", "data/structures")
DEFAULT_OUT_MAPPED = REPO_ROOT / "data" / "preprocessed" / "m1261_mapped.csv"
DEFAULT_OUT_TASK = Path(os.environ.get("MSR_M1261_TASK", str(REPO_ROOT / "baselines" / "public" / "_tasks" / "m1261.csv.gz")))


def seq_diff_muts(wt: str, mt: str) -> str:
    return ":".join(f"{a}{i+1}{b}" for i, (a, b) in enumerate(zip(wt, mt)) if a != b)


def build_m1261(raw_csv: Path, struct_dir: Path, out_mapped: Path, out_task: Path):
    m = pd.read_csv(raw_csv)
    assert len(m) == 1261, f"Expected 1261 rows in M1261, got {len(m)}"

    parts = m["name"].str.split("_")
    m["code"] = parts.str[1].str.upper()
    m["chain"] = parts.str[2]
    m["PDB"] = m["code"] + m["chain"]
    m["pdb_id"] = m["PDB"]
    m["#CLUID"] = m["PDB"]
    m["CHAIN"] = m["chain"]
    m["muts_raw"] = parts.str[3]

    # Exact 1-based sequence-indexed mutations (sorted by position)
    m["mut_info_seq_pos"] = [seq_diff_muts(w, t) for w, t in zip(m["wt_seq"], m["mut_seq"])]
    m["NMUT"] = m["mut_info_seq_pos"].str.count(":") + 1
    assert (m["NMUT"] >= 2).all(), "M1261 should contain only multi-mutants (NMUT >= 2)"
    max_k = int(m["NMUT"].max())
    print(f"[prepare_m1261] {len(m)} rows, {m['PDB'].nunique()} PDB chains, max_k={max_k}")

    # Verify every structure and compute PDB-numbered mutation string & orig_to_new map
    pdb_files = []
    orig_to_new_map = {}
    seq_to_pdb_map = {}
    for (code, chain), grp in m.groupby(["code", "chain"], sort=True):
        pdb_path = struct_dir / f"{code}_{chain}_processed.pdb"
        assert pdb_path.exists(), f"Missing processed structure: {pdb_path}"
        chain_obj = ProteinChain.from_pdb(str(pdb_path), chain)
        pseq = chain_obj.sequence
        wt = grp["wt_seq"].iloc[0]
        assert pseq == wt, f"Sequence mismatch for {code}_{chain}: pdb len {len(pseq)} vs wt len {len(wt)}"
        s2p, p2s = get_pdb_to_seq_mapping(str(pdb_path), chain, pseq)
        orig_to_new_map[(code, chain)] = str(p2s)
        seq_to_pdb_map[(code, chain)] = s2p

    mut_info_pdb_list = []
    muts_semicolon_list = []
    orig_to_new_list = []
    for _, row in m.iterrows():
        key = (row["code"], row["chain"])
        pdb_files.append(str(struct_dir / f"{row['code']}_{row['chain']}_processed.pdb"))
        orig_to_new_list.append(orig_to_new_map[key])
        s2p = seq_to_pdb_map[key]
        pdb_toks = []
        for tok in row["mut_info_seq_pos"].split(":"):
            wt_aa, pos_i, mt_aa = tok[0], int(tok[1:-1]), tok[-1]
            pdb_toks.append(f"{wt_aa}{s2p[pos_i]}{mt_aa}")
        mut_info_pdb_list.append(":".join(pdb_toks))
        muts_semicolon_list.append(";".join(pdb_toks))

    m["pdb_file"] = pdb_files
    m["mut_type"] = m["mut_info_seq_pos"]
    m["mut_type_pdb"] = mut_info_pdb_list
    m["ddG"] = m["ddG"].astype(float)
    m["uid"] = m["PDB"] + "_" + m["mut_type_pdb"]

    mapped = normalize_mapped_df(m, dataset_name="m1261")

    out_mapped.parent.mkdir(parents=True, exist_ok=True)
    tmp_mapped = out_mapped.with_suffix(".csv.tmp")
    mapped.to_csv(tmp_mapped, index=False)
    os.replace(tmp_mapped, out_mapped)
    print(f"[prepare_m1261] Wrote {len(mapped)} rows -> {out_mapped}")

    # Build canonical _tasks/m1261.csv.gz matching build_tasks.py::build_external
    df_true = mapped.copy()
    df_true["pdb_file"] = df_true["pdb_file"].map(
        lambda p: str(struct_dir / os.path.basename(str(p)))
    )
    df_true["id"] = df_true["code"] + df_true["chain"] + "_" + df_true["mut_type"]
    df_true = df_true.set_index("id")
    df_true = utils.parse_multimutant_column(df_true, "mut_type", max_mutations=max_k)

    keep = []
    for (pdb, code, chain), data in df_true.groupby(["pdb_file", "code", "chain"], sort=True):
        unique_data = data[~data.index.duplicated(keep="first")]
        std = inference.standardize_input_df(unique_data, quiet=True).copy()
        ref = get_seq(pdb, chain)
        std["id"] = code + chain + "_" + std["mut_type_renumbered"]
        std = std.set_index("id")
        joined = data.join(std[["mut_type_renumbered", "mut_type_pdb"]].loc[~std.index.duplicated()], how="left", rsuffix="_std")
        joined["ref_seq"] = ref
        joined["backbone_mutation"] = ""
        joined["group"] = f"{code}{chain}"
        keep.append(joined)

    res = pd.concat(keep)
    assert len(res) == len(df_true), f"Lost rows during standardize join: {len(res)} vs {len(df_true)}"
    assert res["mut_type_renumbered"].notna().all(), "Found NaN in mut_type_renumbered"
    res = res.rename(columns={"mut_type_renumbered": "mut_renum", "mut_type_pdb": "mut_pdb"})
    res["truth"] = res["ddG"].astype(float)
    res["code"] = res["code"].astype(str)
    res["pdb_file"] = res["pdb_file"].str.replace(str(struct_dir), CLUSTER_STRUCT_STR, regex=False)
    res["dataset"] = "m1261"
    res["row_id"] = range(len(res))

    out_task.parent.mkdir(parents=True, exist_ok=True)
    tmp_task = out_task.with_suffix(".gz.tmp")
    res.to_csv(tmp_task, index_label="id", compression="gzip")
    os.replace(tmp_task, out_task)
    print(f"[prepare_m1261] Wrote {len(res)} rows, {res['group'].nunique()} groups -> {out_task}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_csv", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--struct_dir", type=Path, default=DEFAULT_STRUCT_LOCAL)
    ap.add_argument("--out_mapped", type=Path, default=DEFAULT_OUT_MAPPED)
    ap.add_argument("--out_task", type=Path, default=DEFAULT_OUT_TASK)
    args = ap.parse_args()
    build_m1261(args.raw_csv, args.struct_dir, args.out_mapped, args.out_task)


if __name__ == "__main__":
    main()
