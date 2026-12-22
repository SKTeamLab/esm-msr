#!/usr/bin/env python3
"""Prepare Rosetta (FastRelax + cartesian_ddg) tasks for M1261 variants missing from PTMUL Rosetta.

Reuses all 441 unique M1261 variants that already have exact (PDB, chain, mut_type_renumbered)
predictions in rosetta_external_predictions/PTMUL/rosetta/cartesian_ddg.csv, and writes
clean 1..N renumbered heavy-atom PDBs + mutfiles + chunks.csv for the remaining 564 unique
variants (87 PDB chains) to run on a Slurm HPC cluster with rosetta/3.15.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR",
}
ONE = {v: k for k, v in THREE.items()}


def clean_and_renumber_pdb(src: str, dst: str, chain: str) -> str:
    """Extract first model, target chain heavy ATOM records, renumbered 1..N sequentially."""
    out = []
    seen_res = {}
    seq = []
    next_res = 0
    for line in open(src):
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and line[21] == chain:
            elem = line[76:78].strip() or line[12:16].strip()[0]
            if elem == "H":
                continue
            alt = line[16]
            if alt not in (" ", "A", "1"):
                continue
            reskey = (line[22:26], line[26])
            if reskey not in seen_res:
                next_res += 1
                seen_res[reskey] = next_res
                seq.append(ONE.get(line[17:20].strip(), "X"))
            rn = seen_res[reskey]
            # Normalize chain to 'A', altloc to ' ', insertion code to ' ', resseq to 1..N
            new_line = line[:16] + " " + line[17:21] + "A" + f"{rn:4d}" + " " + line[27:]
            out.append(new_line)
    assert out, f"No ATOM records for chain {chain} in {src}"
    with open(dst, "w") as f:
        f.writelines(out)
        f.write("TER\nEND\n")
    return "".join(seq)


def label(mut_type: str) -> str:
    ms = sorted(mut_type.split(":"), key=lambda m: int(m[1:-1]))
    return "MUT_" + "_".join(f"{m[1:-1]}{THREE[m[-1]]}" for m in ms)


def main():
    repo_root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=os.environ.get("MSR_M1261_TASK", str(repo_root / "baselines" / "public" / "_tasks" / "m1261.csv.gz")))
    ap.add_argument("--ptmul_rosetta", default=os.environ.get("MSR_PTMUL_ROSETTA", str(repo_root / "rosetta_external_predictions" / "PTMUL" / "rosetta" / "cartesian_ddg.csv")))
    ap.add_argument("--struct_dir", default=os.environ.get("MSR_STRUCTURES_DIR", str(repo_root / "data" / "structures")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk_cost", type=int, default=6)
    args = ap.parse_args()

    t = pd.read_csv(args.task)
    r = pd.read_csv(args.ptmul_rosetta, index_col=0)
    have_ids = set(r.index.astype(str))

    u = t.drop_duplicates("id").copy()
    u["has_ptmul_ros"] = u["id"].astype(str).isin(have_ids)
    todo = u[~u["has_ptmul_ros"]].copy()
    print(f"[prepare_m1261_rosetta] total unique={len(u)}, reused from PTMUL={u['has_ptmul_ros'].sum()}, to_run={len(todo)} across {todo['group'].nunique()} PDBs")

    for sub in ("inputs", "tasks/mutfiles", "logs"):
        os.makedirs(f"{args.out}/{sub}", exist_ok=True)

    codes = []
    lens = {}
    for grp, g in todo.groupby("group", sort=True):
        code = g["code"].iloc[0]
        chain = g["chain"].iloc[0]
        src_pdb = os.path.join(args.struct_dir, f"{code}_{chain}_processed.pdb")
        dst_pdb = f"{args.out}/inputs/{grp}.pdb"
        seq = clean_and_renumber_pdb(src_pdb, dst_pdb, chain)
        ref = g["ref_seq"].iloc[0]
        assert seq == ref, f"{grp}: cleaned seq len {len(seq)} != ref_seq len {len(ref)}"
        codes.append(grp)
        lens[grp] = len(seq)

    pd.DataFrame({"code": codes}).to_csv(f"{args.out}/tasks/structures.csv", index=False)

    rows, chunks = [], []
    for grp, g in todo.groupby("group", sort=True):
        L = lens[grp]
        # Scale chunk size by protein length so every chunk finishes well under 3h
        max_per_chunk = max(1, min(args.chunk_cost, int(round(1200 / max(L, 60)))))
        cur, uids = [], []
        mts = list(g["mut_renum"].astype(str))
        ids = list(g["id"].astype(str))
        for i, (mt, uid) in enumerate(zip(mts, ids)):
            cur.append(mt)
            uids.append(uid)
            if len(cur) >= max_per_chunk or i == len(mts) - 1:
                k = len(chunks)
                with open(f"{args.out}/tasks/mutfiles/chunk_{k:05d}.mut", "w") as f:
                    f.write(f"total {sum(m.count(':') + 1 for m in cur)}\n")
                    for m in cur:
                        parts = m.split(":")
                        f.write(f"{len(parts)}\n" + "".join(f"{x[0]} {x[1:-1]} {x[-1]}\n" for x in parts))
                chunks.append(dict(chunk=k, code=grp, mut_structure="-", n_mut=len(cur), cost=len(cur), n_res=L))
                for m, uu in zip(cur, uids):
                    rows.append(dict(code=grp, mut_structure="-", mut_type=m, chunk=k, label=label(m), uid=uu))
                cur, uids = [], []

    pd.DataFrame(chunks).to_csv(f"{args.out}/tasks/chunks.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{args.out}/tasks/mutations.csv", index=False)
    print(f"[prepare_m1261_rosetta] Wrote {len(codes)} structures, {len(rows)} unique mutants, {len(chunks)} chunks -> {args.out}")


if __name__ == "__main__":
    main()
