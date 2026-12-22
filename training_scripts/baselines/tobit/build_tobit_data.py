"""Build Tobit-enabled baseline datasets (censor_range=True) on splits_oct06_capped.pkl.

Writes:
  $BASELINE_TOBIT_DIR/data/items_{train,val,test}.csv   (with dG_wt, dG_bound, cens)
  $BASELINE_TOBIT_DIR/data/pdbs -> symlink to baselines_capped_allbl/data/pdbs
  $BASELINE_TOBIT_DIR/MutateEverything-tobit/data/oct06_capped_tobit/mutations/*.csv
    (with dG_wt, dG_bound, cens; fasta/ and msa/ symlinked to oct06_capped_allbl)

Train keeps ALL cens in {-1, 0, +1} rows (221,378 rows: 160,047 singles + 61,331 doubles).
Val and test keep cens == 0 rows (matching baseline checkpoint selection & test scoring),
with dG_wt, dG_bound, cens=0 attached so val Tobit NLL is exact on numeric rows.
"""
import json
import logging
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

REPO = os.environ.get("MSR_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, os.path.join(REPO, "src"))
from esm_msr.preprocess_megascale import MegaScaleDatasetPreprocessor  # noqa: E402

BG_RE = re.compile(r"_([A-Z])([0-9]+)([A-Z])$")
THREE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def pdb_sequence(path, chain="A"):
    seq, seen = [], set()
    with open(path) as f:
        for line in f:
            if not line.startswith("ATOM") or line[21] != chain or line[12:16].strip() != "CA":
                continue
            key = line[22:27]
            if key in seen:
                continue
            seen.add(key)
            seq.append(THREE.get(line[17:20], "X"))
    return "".join(seq)


def parse_muts(mut_type, ref_seq):
    return [
        (m[0], int(m[1:-1]), m[-1])
        for m in mut_type.split(":")
        if len(m) >= 3 and ref_seq[int(m[1:-1]) - 1] == m[0]
    ]


def build_split(df, dG_wt, af_dir, split_name, keep_censored, stats):
    rows = []
    for code, g in df.groupby("code", sort=True):
        code_wt = g["code_wt"].iloc[0]
        wt_seq_struct = pdb_sequence(os.path.join(af_dir, f"{code_wt}.pdb"))
        m = BG_RE.search(code) if code != code_wt else None
        bb = None
        ref_seq = wt_seq_struct
        if m:
            bb = m.group(0)[1:]
            w, p, t = m.group(1), int(m.group(2)), m.group(3)
            assert wt_seq_struct[p - 1] == w, f"{code}: bg {bb} mismatch"
            ref_seq = wt_seq_struct[: p - 1] + t + wt_seq_struct[p:]

        dgw = dG_wt.get(code)
        dgw = float(dgw) if dgw is not None and np.isfinite(dgw) else np.nan
        if not np.isfinite(dgw):
            # Fallback: compute from dG_ML - ddG_ML on uncensored rows
            unc = g[g["cens"] == 0]
            if len(unc):
                dgw = float((unc["dG_ML"] - unc["ddG_ML"]).median())

        for _, r in g.iterrows():
            muts = parse_muts(r["mut_type"], ref_seq)
            n_listed = r["mut_type"].count(":") + 1
            if len(muts) != n_listed or n_listed > 2:
                stats[f"{split_name}/drop_invalid_or_gt2"] += 1
                continue
            cens = int(r["cens"]) if np.isfinite(r["cens"]) else 0
            if cens != 0 and not keep_censored:
                stats[f"{split_name}/drop_censored"] += 1
                continue
            dgb = float(r["dG_bound"]) if ("dG_bound" in r and np.isfinite(r["dG_bound"])) else np.nan
            if cens != 0 and not np.isfinite(dgb):
                stats[f"{split_name}/drop_censored_nan_bound"] += 1
                continue
            if not np.isfinite(dgw):
                stats[f"{split_name}/drop_nan_dgwt"] += 1
                continue
            kind = "double" if len(muts) == 2 else ("native_cond" if bb else "single")
            rows.append(
                dict(
                    code=code,
                    code_wt=code_wt,
                    bb_mut=bb,
                    wt_seq=ref_seq,
                    mut_type=r["mut_type"],
                    ddG_ML=float(r["ddG_ML"]),
                    dG_wt=dgw,
                    dG_bound=dgb,
                    cens=cens,
                    kind=kind,
                )
            )
            stats[f"{split_name}/{kind}_c{cens}"] += 1
    return pd.DataFrame(rows)


def to_me(items):
    rows = []
    for r in items.itertuples(index=False):
        ms = sorted(r.mut_type.split(":"), key=lambda m: int(m[1:-1]))
        mut_info = ":".join(ms)
        seq = list(r.wt_seq)
        for m in ms:
            assert seq[int(m[1:-1]) - 1] == m[0], (r.code, m)
            seq[int(m[1:-1]) - 1] = m[-1]
        row = dict(
            pdb_id=r.code,
            code_wt=r.code_wt,
            bb_mut=r.bb_mut,
            kind=r.kind,
            mut_info=mut_info,
            ddg=-float(r.ddG_ML),
            ddG_ML=float(r.ddG_ML),
            dG_wt=float(r.dG_wt),
            dG_bound=float(r.dG_bound) if np.isfinite(r.dG_bound) else np.nan,
            cens=int(r.cens),
            wt_seq=r.wt_seq,
            mut_seq="".join(seq),
        )
        for i, m in enumerate(ms, 1):
            row[f"fr{i}"] = m[0]
            row[f"pos{i}"] = int(m[1:-1])
            row[f"to{i}"] = m[-1]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    logging.basicConfig(level=logging.WARNING)
    raw = os.path.join(REPO, "data/tsuboyama/Tsuboyama2023_Dataset2_Dataset3_20230416.csv")
    af_dir = os.path.join(REPO, "data/tsuboyama/AlphaFold_model_PDBs")
    split_pkl = os.path.join(REPO, "data/splits_oct06_capped.pkl")
    tobit_root = os.environ.get("BASELINE_TOBIT_DIR", os.path.expanduser("~/baseline_tobit"))
    out_dir = os.path.join(tobit_root, "data")
    allbl_dir = os.path.join(REPO, "outputs/baselines_capped_allbl/data")

    pre = MegaScaleDatasetPreprocessor(raw, af_dir, censor_range=True)
    pre.create_training_splits(split_pkl, -1)

    stats = Counter()
    tables = {
        "train": build_split(pre.split_dfs["train"], pre.dG_wt, af_dir, "train", True, stats),
        "val": build_split(pre.split_dfs["val"], pre.dG_wt, af_dir, "val", False, stats),
        "test": build_split(pre.split_dfs["test"], pre.dG_wt, af_dir, "test", False, stats),
    }

    for sp, df in tables.items():
        p = os.path.join(out_dir, f"items_{sp}.csv")
        df.to_csv(p, index=False)
        print(f"Wrote {p}: {len(df)} rows, libs={df['code'].nunique()}, cens={df['cens'].value_counts().to_dict()}")
        assert df["dG_wt"].notna().all(), f"NaN dG_wt in {sp}"

    # Verify every library PDB exists in allbl_dir/pdbs and symlink pdbs/
    pdbs_src = os.path.join(allbl_dir, "pdbs")
    pdbs_dst = os.path.join(out_dir, "pdbs")
    if not os.path.lexists(pdbs_dst):
        os.symlink(pdbs_src, pdbs_dst)
    all_codes = set().union(*(set(t["code"].unique()) for t in tables.values()))
    missing_pdbs = [c for c in sorted(all_codes) if not os.path.exists(os.path.join(pdbs_dst, f"{c}.pdb"))]
    assert not missing_pdbs, f"Missing PDBs: {missing_pdbs[:10]}"
    print(f"Verified all {len(all_codes)} PDBs exist via {pdbs_dst}")

    # Build MutateEverything-tobit data directory (symlinking fasta & msa from oct06_capped_allbl)
    me_src = os.environ.get("ME_DATA_SRC", os.path.expanduser("~/software/MutateEverything/data/oct06_capped_allbl"))
    me_dst = os.path.join(tobit_root, "me_data", "oct06_capped_tobit")
    os.makedirs(os.path.join(me_dst, "mutations"), exist_ok=True)
    for sub in ("fasta", "msa"):
        link = os.path.join(me_dst, sub)
        if not os.path.lexists(link):
            os.symlink(os.path.join(me_src, sub), link)
    missing_msa = [c for c in sorted(all_codes) if not os.path.exists(os.path.join(me_dst, "msa", c, f"{c}.a3m"))]
    assert not missing_msa, f"Missing MSAs: {missing_msa[:10]}"
    print(f"Verified all {len(all_codes)} MSAs exist via {me_dst}/msa")

    for sp, df in tables.items():
        me_df = to_me(df)
        out_csv = os.path.join(me_dst, "mutations", f"oct06_capped_tobit_{sp}.csv")
        me_df.to_csv(out_csv, index=False)
        print(f"Wrote ME {sp}: {len(me_df)} rows -> {out_csv}")

    with open(os.path.join(out_dir, "prep_stats.json"), "w") as f:
        json.dump(dict(stats), f, indent=2, sort_keys=True)
    print("Stats:", json.dumps(dict(stats), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
