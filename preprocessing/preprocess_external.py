#!/usr/bin/env python3
"""Preprocess external stability/DMS benchmark CSVs onto cleaned, 1-indexed PDB chains.

Downloads structures from RCSB or AlphaFold DB as needed, strips caps/heteroatoms,
replaces non-canonical residues, renumbers chains from 1, repairs missing heavy atoms
and loop/terminal residues with PDBFixer (or MODELLER with ``--modeller``), maps
PDB residue coordinates to 1-based sequence positions, and writes canonical
``*_mapped.csv`` tables via :func:`esm_msr.preprocess.normalize_mapped_df`.
"""
from __future__ import annotations

import argparse
import ast
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from esm_msr.preprocess import (  # noqa: E402
    CANONICAL_CORE_COLUMNS,
    add_lines,
    create_residue_mapping,
    d,
    download_pdb,
    fix_noncanonical_residues,
    get_alphafold_structure,
    get_seq,
    normalize_mapped_df,
    prepare_single_chain,
    remove_caps,
    remove_heteroatoms,
    renumber_pdb,
    reorder_muts,
    repair_pdb,
)


def _atomic_to_csv(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)


def _resolve_raw_dataset_args(args: argparse.Namespace) -> argparse.Namespace:
    ds_raw = (args.dataset or "").lower()
    ext_dir = REPO_ROOT / "data" / "external_datasets"

    if getattr(args, "db_loc", None):
        return args

    if ds_raw in ("q3421",):
        args.db_loc = str(ext_dir / "Q3421.csv")
    elif ds_raw in ("fireprot", "fireprotdb"):
        args.dataset = "fireprot"
        args.db_loc = str(ext_dir / "fireprotdb_results.csv")
    elif ds_raw in ("s669", "s461"):
        args.dataset = "s669"
        args.db_loc = str(ext_dir / "Data_s669_with_predictions.csv")
    elif ds_raw in ("ssym",):
        args.dataset = "ssym"
        args.db_loc = str(ext_dir / "ssym.csv")
    elif ds_raw in ("korpm", "korpm_reduced", "k2369", "k3822"):
        args.dataset = "k3822"
        args.db_loc = str(ext_dir / "Id25c03_1merNCL.txt")
    elif ds_raw in ("ptmul_filtered", "ptmuld"):
        args.dataset = "ptmul_filtered"
        args.db_loc = str(ext_dir / "protherm_multiple.csv")
    elif ds_raw in ("ptmul_orig", "ptmul"):
        args.dataset = "ptmul_orig"
        args.db_loc = str(ext_dir / "ptmul.csv")
    elif ds_raw in ("s571",):
        args.dataset = "s571"
        args.db_loc = str(ext_dir / "S571.csv")
    elif ds_raw in ("s4346",):
        args.dataset = "s4346"
        args.db_loc = str(ext_dir / "S4346.csv")
    elif ds_raw in ("s783",):
        args.dataset = "s783"
        args.db_loc = str(ext_dir / "S783.csv")
    elif ds_raw in ("s2648",):
        args.dataset = "s2648"
        args.db_loc = str(ext_dir / "S2648.csv")
    elif ds_raw in ("s8754",):
        args.dataset = "s8754"
        args.db_loc = str(ext_dir / "S8754.csv")
    elif "grb2_binding" in ds_raw:
        args.dataset = "grb2_binding"
        args.db_loc = str(ext_dir / "GRB2_HUMAN_Faure_2021_binding_domain.csv")
    elif "dlg4_binding" in ds_raw:
        args.dataset = "dlg4_binding"
        args.db_loc = str(ext_dir / "DLG4_HUMAN_Faure_2021_binding_domain.csv")
    elif "myo" in ds_raw:
        args.dataset = "myo_kung"
        args.db_loc = str(ext_dir / "MYO_HUMAN_Kung_2025_display.csv")
    else:
        raise ValueError(
            f"Unknown dataset '{args.dataset}' without --db_loc. "
            "Pass --db_loc for custom tables containing code, chain, wild_type, position, mutation."
        )
    return args


def run_external_preprocessing(args: argparse.Namespace) -> pd.DataFrame:
    """Preprocess an external benchmark dataset CSV, download/repair its structures, and write canonical ``*_mapped.csv``."""
    args = _resolve_raw_dataset_args(args)
    use_modeller = bool(getattr(args, "modeller", False))
    if use_modeller:
        if getattr(args, "modlib_dir", None):
            sys.path.append(args.modlib_dir)
        if getattr(args, "modeller_dir", None):
            sys.path.append(args.modeller_dir)

    if "Id25c03_1merNCL.txt" in args.db_loc:
        for loc in ("1merNCL", "1merNCLB"):
            db_ = pd.read_csv(args.db_loc.replace("1merNCL", loc), sep=" ", header=None)
            db_ = db_.rename({0: "code", 1: "mutant", 2: "ddG", 3: "pos2"}, axis=1)
            db_["wild_type"] = db_["mutant"].str[0]
            db_["chain"] = db_["mutant"].str[1]
            db_["position"] = db_["mutant"].str[2:-1].astype(int)
            db_["mutation"] = db_["mutant"].str[-1]
            db_["uid"] = (
                db_["code"]
                + db_["chain"]
                + "_"
                + db_["wild_type"]
                + db_["position"].astype(str)
                + db_["mutation"]
            )
            db_ = db_.drop_duplicates(subset=["uid"], keep="first")
            if loc == "1merNCL":
                db_.to_csv(args.db_loc.replace("Id25c03_1merNCL.txt", "K3822.csv"))
            elif loc == "1merNCLB":
                db_.to_csv(args.db_loc.replace("Id25c03_1merNCL.txt", "K2369.csv"))
        args.db_loc = args.db_loc.replace("Id25c03_1merNCL.txt", "K3822.csv")

    if "cdna" in args.db_loc:
        db_ = pd.read_csv(args.db_loc)
        db_.columns = [
            "uniprot_id", "code", "chain", "position", "wild_type",
            "mutation", "from", "to", "rel_rsa", "ddG", "sequence",
        ]
        db_["code"] = db_["code"].str.upper()
        db_["wild_type"] = db_["wild_type"].map(d)
        db_["mutation"] = db_["mutation"].map(d)
        db_["uid"] = db_["code"] + "_" + db_["position"].astype(str) + db_["mutation"]
        args.db_loc = args.db_loc.replace(".csv", "_mapped.csv")
        db_.to_csv(args.db_loc)

    db = pd.read_csv(args.db_loc)
    print("Loaded", args.db_loc, "len =", len(db))

    dataset = args.dataset
    dataset_outname = args.dataset
    sym = False

    if dataset == "fireprot":
        db = db.dropna(subset=["pdb_id"])
        db["code"] = db["pdb_id"].apply(lambda x: x.split("|")[0])
        db.loc[db["code"] == "1HTI", "position"] -= 37
        db.loc[db["code"] == "1LVE", "position"] -= 20
        db.loc[db["code"] == "1ZNJ", "chain"] = "B"
        db.loc[(db["code"] == "1ZNJ") & (db["wild_type"] == "T"), "chain"] = "A"
    elif dataset == "s669":
        db["code"] = db["Protein"].str[0:4]
        db["chain"] = db["Protein"].str[-1]
        db["wild_type"] = db["PDB_Mut"].str[0]
        db["position"] = db["PDB_Mut"].str[1:-1].astype(int)
        db["mutation"] = db["PDB_Mut"].str[-1]
        db["ddG"] = db["DDG_checked_dir"]
    elif dataset == "ssym":
        sym = True
        db = db.rename(
            {"PDB": "structureD", "PDB.1": "structureR", "ddG_D": "ddGD", "ddG_R": "ddGR", "MUT_D": "MUTD", "MUT_R": "MUTR"},
            axis=1,
        )
        db_dir = db[[c for c in db.columns if c[-1] == "D"]]
        db_dir.columns = [c[:-1] for c in db_dir.columns]
        db_rev = db[[c for c in db.columns if c[-1] == "R"]]
        db_rev.columns = [c[:-1] for c in db_rev.columns]
        db = pd.concat([db_dir, db_rev])
        db["code"] = pd.concat([db["structure"][:342], db["structure"][:342]])
        db["code"] = db["code"].str[:4]
        db["wild_type"] = db["MUT"].str[0]
        db["chain"] = db["MUT"].str[1]
        db["position"] = db["MUT"].str[2:-1].astype(int)
        db["mutation"] = db["MUT"].str[-1]
    elif dataset == "q3421":
        db = db.rename(
            {"PDB_ID": "code", "Chain ": "chain", "Wildtype": "wild_type", "Pos(PDB)": "position", "mutant ": "mutation"},
            axis=1,
        )
    elif dataset == "k3822":
        pass
    elif dataset == "ptmul_filtered":
        db["code"] = db["pdb_id"].str[:-1]
        db["chain"] = db["chain_id"]
        db["ddG"] = db["ddg"]
        db["mut_info_seq_pos"] = None
        db = db.rename({"mut_seq": "mut_seq_trunc", "wt_seq": "wt_seq_trunc"}, axis=1)
        db.loc[(db["code"] == "1QJP") & (db["pos1"] > 17), "pos1"] += 13
        db.loc[(db["code"] == "1QJP") & (db["pos2"] > 17), "pos2"] += 13
        db.loc[(db["code"] == "1QJP") & (db["pos3"] > 17), "pos3"] += 13
        db.loc[(db["code"] == "1QJP") & (db["pos1"] > 76), "pos1"] += 7
        db.loc[(db["code"] == "1QJP") & (db["pos2"] > 76), "pos2"] += 7
        db.loc[(db["code"] == "1QJP") & (db["pos3"] > 76), "pos3"] += 7
        db.loc[(db["code"] == "1QJP") & (db["pos1"] > 150), "pos1"] += 14
        db.loc[(db["code"] == "1QJP") & (db["pos2"] > 150), "pos2"] += 14
        db.loc[(db["code"] == "1QJP") & (db["pos3"] > 150), "pos3"] += 14
        db.loc[db["code"] == "1QJP", "mut_info"] = (
            db.loc[db["code"] == "1QJP", "fr1"] + db.loc[db["code"] == "1QJP", "pos1"].astype(str) + db.loc[db["code"] == "1QJP", "to1"]
            + ":" + db.loc[db["code"] == "1QJP", "fr2"] + db.loc[db["code"] == "1QJP", "pos2"].astype(str) + db.loc[db["code"] == "1QJP", "to2"]
        )
        m_1qjp_3 = (db["code"] == "1QJP") & (~db["pos3"].isna())
        db.loc[m_1qjp_3, "mut_info"] += (
            ":" + db.loc[m_1qjp_3, "fr3"] + db.loc[m_1qjp_3, "pos3"].astype(int).astype(str) + db.loc[m_1qjp_3, "to3"]
        )
        db.loc[(db["code"] == "1RHG") & (db["pos1"] > 100), "pos1"] += 19
        db.loc[(db["code"] == "1RHG") & (db["pos2"] > 100), "pos2"] += 19
        db.loc[db["code"] == "1RHG", "mut_info"] = (
            db.loc[db["code"] == "1RHG", "fr1"] + db.loc[db["code"] == "1RHG", "pos1"].astype(str) + db.loc[db["code"] == "1RHG", "to1"]
            + ":" + db.loc[db["code"] == "1RHG", "fr2"] + db.loc[db["code"] == "1RHG", "pos2"].astype(str) + db.loc[db["code"] == "1RHG", "to2"]
        )
        db.loc[(db["code"] == "1WQ5") & (db["pos1"] > 100), "pos1"] += 8
        db.loc[(db["code"] == "1WQ5") & (db["pos2"] > 100), "pos2"] += 8
        db.loc[(db["code"] == "1WQ5") & (db["pos1"] > 200), "pos1"] += 2
        db.loc[(db["code"] == "1WQ5") & (db["pos2"] > 200), "pos2"] += 2
        db.loc[db["code"] == "1WQ5", "mut_info"] = (
            db.loc[db["code"] == "1WQ5", "fr1"] + db.loc[db["code"] == "1WQ5", "pos1"].astype(str) + db.loc[db["code"] == "1WQ5", "to1"]
            + ":" + db.loc[db["code"] == "1WQ5", "fr2"] + db.loc[db["code"] == "1WQ5", "pos2"].astype(str) + db.loc[db["code"] == "1WQ5", "to2"]
        )
        db.loc[(db["code"] == "2WSY") & (db["pos1"] > 150), "pos1"] += 9
        db.loc[(db["code"] == "2WSY") & (db["pos2"] > 150), "pos2"] += 9
        db.loc[(db["code"] == "2WSY") & (db["pos1"] > 185), "pos1"] += 19
        db.loc[(db["code"] == "2WSY") & (db["pos2"] > 185), "pos2"] += 19
        db.loc[(db["code"] == "2WSY") & (db["pos1"] > 230), "pos1"] += 1
        db.loc[(db["code"] == "2WSY") & (db["pos2"] > 230), "pos2"] += 1
        db.loc[db["code"] == "2WSY", "mut_info"] = (
            db.loc[db["code"] == "2WSY", "fr1"] + db.loc[db["code"] == "2WSY", "pos1"].astype(str) + db.loc[db["code"] == "2WSY", "to1"]
            + ":" + db.loc[db["code"] == "2WSY", "fr2"] + db.loc[db["code"] == "2WSY", "pos2"].astype(str) + db.loc[db["code"] == "2WSY", "to2"]
        )
    elif dataset == "ptmul_orig":
        db["code"] = db["PDB"]
        db["chain"] = db["CHAIN"]
        db["PDB"] = db["PDB"] + db["CHAIN"]
        db["pdb_id"] = db["PDB"]
        db["ddG"] = db["DDG"]
        db["ddg"] = db["DDG"]
        db["mut_info_seq_pos"] = None
        db["mut_info"] = db["MUTS"].str.replace(";", ":")
        db["mut_info"] = db["mut_info"].str.replace("Q28N:Y27DD", "Q27N:Y27DD")
        dataset_outname = "ptmul"
    elif dataset == "s571":
        db["code"] = db["name"].str[5:9]
        db["chain"] = db["name"].str[10:11]
        db["mut_info"] = db["name"].apply(lambda x: x.split("_")[-2])
        db["wild_type"] = db["mut_info"].str[0]
        db["position"] = db["mut_info"].str[1:-1]
        db["mutation"] = db["mut_info"].str[-1]
        dataset_outname = "s571"
    elif dataset == "s4346":
        db["code"] = db["name"].apply(lambda x: x.split("_")[1])
        db["chain"] = db["name"].apply(lambda x: x.split("_")[2])
        db["mut_info"] = db["name"].apply(lambda x: x.split("_")[3])
        db["wild_type"] = db["mut_info"].str[0]
        db["position"] = db["mut_info"].str[1:-1]
        db["mutation"] = db["mut_info"].str[-1]
        dataset_outname = "s4346"
    elif dataset == "s783":
        db["code"] = db["name"].str[5:9]
        db["chain"] = db["name"].str[10:11]
        db["mut_info"] = db["name"].apply(lambda x: x.split("_")[-3])
        db["wild_type"] = db["mut_info"].str[0]
        db["position"] = db["mut_info"].str[1:-1]
        db["mutation"] = db["mut_info"].str[-1]
        dataset_outname = "s783"
    elif dataset == "s2000":
        raise NotImplementedError
    elif dataset == "s2648":
        db["code"] = db["PDB"]
        db["chain"] = db["CHAIN"]
        db["mut_info"] = db["MUT"]
        db["wild_type"] = db["mut_info"].str[0]
        db["position"] = db["mut_info"].str[1:-1]
        db["mutation"] = db["mut_info"].str[-1]
        db["ddG"] = db["DDG"]
        dataset_outname = "s2648"
    elif dataset == "s8754":
        db["name"] = db["name"].str.replace("__M01", "__M1")
        db["code"] = db["name"].apply(lambda x: x.split("_")[1])
        db["chain"] = db["name"].apply(lambda x: x.split("_")[2])
        db["chain"] = db["chain"].apply(lambda x: "A" if x == "" else x)
        db["mut_info"] = db["name"].apply(lambda x: x.split("_")[3])
        db["wild_type"] = db["mut_info"].str[0]
        db["position"] = db["mut_info"].str[1:-1]
        db["mutation"] = db["mut_info"].str[-1]
        dataset_outname = "s8754"
    elif dataset == "grb2_binding":
        db["code"] = "2VWF"
        db["chain"] = "A"
    elif dataset == "dlg4_binding":
        db["code"] = "1BE9"
        db["chain"] = "A"
    elif dataset == "myo_kung":
        raise NotImplementedError

    if sym:
        db["uid"] = db["structure"] + db["chain"] + "_" + db["wild_type"] + db["position"].astype(str) + db["mutation"]
        grouper = ["code", "structure", "chain"]
    elif dataset in ("ptmul_filtered", "ptmul_orig", "grb2_binding", "dlg4_binding"):
        db["uid"] = db["code"] + db["chain"] + "_" + db["mut_info"]
        grouper = ["code", "code", "chain"]
    else:
        db["uid"] = db["code"] + db["chain"] + "_" + db["wild_type"] + db["position"].astype(str) + db["mutation"]
        grouper = ["code", "code", "chain"]

    db = db.set_index("uid")
    struct_dir = os.path.abspath(getattr(args, "structures_dir", None) or str(REPO_ROOT / "data" / "structures"))
    if not getattr(args, "skip_single_chain", False):
        os.makedirs(os.path.join(struct_dir, "single_chain"), exist_ok=True)
    else:
        os.makedirs(struct_dir, exist_ok=True)

    for (code, struct, chain), group in db.groupby(grouper):
        if chain == "":
            chain = "A"
        pdb_file = os.path.join(struct_dir, f"{struct}_{chain}_processed.pdb")
        original_pdb = os.path.join(struct_dir, f"{struct}_{chain}_original.pdb")
        intermediate_pdb = os.path.join(struct_dir, f"{struct}_{chain}_intermediate.pdb")
        db.loc[(db["code" if not sym else "structure"] == struct) & (db["chain"] == chain), "pdb_file"] = pdb_file
        if not os.path.exists(pdb_file):
            if len(struct) == 4:
                result = download_pdb(struct, struct_dir, dataset=dataset_outname.upper())
                downloaded = os.path.join(struct_dir, f"{struct.lower()}.pdb")
            else:
                downloaded = os.path.join(struct_dir, f"{struct}.pdb")
                result = get_alphafold_structure(struct, downloaded, sequence=group["wt_seq"].head(1).item())
            if result["pdb"] is None:
                raise RuntimeError(f"Could not download a structure for {struct}")
            shutil.move(downloaded, original_pdb)
            remove_caps(original_pdb, verbose=not getattr(args, "quiet", False))
            remove_heteroatoms(original_pdb, intermediate_pdb)
            fix_noncanonical_residues(intermediate_pdb, intermediate_pdb)
            renumber_pdb(intermediate_pdb, intermediate_pdb)
            repair_pdb(
                intermediate_pdb,
                pdb_file,
                sequence_file=result["fasta"],
                chain_id=chain,
                verbose=not getattr(args, "quiet", False),
                use_modeller=use_modeller,
            )
            add_lines(pdb_file)

    for (code, struct, chain), group in db.groupby(grouper):
        pdb_file = group["pdb_file"].head(1).item()
        wt_seq = get_seq(pdb_file, chain)
        original_pdb = os.path.join(struct_dir, f"{struct}_{chain}_original.pdb")
        repaired_pdb = pdb_file
        if not getattr(args, "skip_single_chain", False):
            single_chain_loc = os.path.join(struct_dir, "single_chain", f"{struct}_{chain}_processed.pdb")
            prepare_single_chain(pdb_file, chain, single_chain_loc)
        orig_to_new, _orig, _new = create_residue_mapping(original_pdb, repaired_pdb, chain)

        if dataset not in ("ptmul_filtered", "ptmul_orig", "m1261"):
            for i, row in group.iterrows():
                db.at[i, "wt_seq"] = wt_seq
                wt = row["wild_type"]
                pos = orig_to_new[str(row["position"])]
                db.at[i, "seq_pos"] = pos
                mt = row["mutation"]
                assert wt_seq[pos - 1] == wt, (code, wt, pos, mt)
                mut_seq = list(wt_seq)
                mut_seq[pos - 1] = mt
                db.at[i, "mut_seq"] = "".join(mut_seq)
        elif dataset == "ptmul_orig":
            for i, row in group.iterrows():
                db.at[i, "orig_to_new"] = str(orig_to_new)
                mut_seq = list(wt_seq)
                db.at[i, "wt_seq"] = wt_seq
                seq_pos_list = []
                for mut in reorder_muts(row["mut_info"].split(":")):
                    wt = mut[0]
                    pos = orig_to_new[mut[1:-1]]
                    mt = mut[-1]
                    seq_pos_list.append(f"{wt}{pos}{mt}")
                    assert wt_seq[pos - 1] == wt
                    mut_seq[pos - 1] = mt
                db.at[i, "mut_seq"] = "".join(mut_seq)
                db.at[i, "mut_info_seq_pos"] = ":".join(seq_pos_list)
        elif dataset == "ptmul_filtered":
            for i, row in group.iterrows():
                db.at[i, "orig_to_new"] = str(orig_to_new)
                mut_seq = list(wt_seq)
                db.at[i, "wt_seq"] = wt_seq
                seq_pos_list = []
                for mut in reorder_muts(row["mut_info"].split(":")):
                    wt = mut[0]
                    pos = int(mut[1:-1]) + list(orig_to_new.values())[0] - 1
                    if code == "1ONC":
                        pos -= 1
                    mt = mut[-1]
                    seq_pos_list.append(f"{wt}{pos}{mt}")
                    assert wt_seq[pos - 1] == wt
                    mut_seq[pos - 1] = mt
                db.at[i, "mut_seq"] = "".join(mut_seq)
                db.at[i, "mut_info_seq_pos"] = ":".join(seq_pos_list)
        elif dataset == "m1261":
            for i, row in group.iterrows():
                db.at[i, "orig_to_new"] = str(orig_to_new)
                assert wt_seq == row["wt_seq"], f"{row['code']}\n{wt_seq}\n{row['wt_seq']}"
                mut_seq = list(wt_seq)
                db.at[i, "wt_seq"] = wt_seq
                seq_pos_list = []
                for mut in reorder_muts(row["mut_info"].split(":")):
                    wt = mut[0]
                    pos = orig_to_new[mut[1:-1]]
                    mt = mut[-1]
                    seq_pos_list.append(f"{wt}{pos}{mt}")
                    assert wt_seq[pos - 1] == wt
                    mut_seq[pos - 1] = mt
                db.at[i, "mut_seq"] = "".join(mut_seq)
                db.at[i, "mut_info_seq_pos"] = ":".join(seq_pos_list)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if sym:
        db = db.rename({"code": "wt_code"}, axis=1).rename({"structure": "code"}, axis=1)

    canonical = normalize_mapped_df(db, dataset_name=dataset_outname)
    _atomic_to_csv(canonical, out_dir / f"{dataset_outname}_mapped.csv")

    if dataset_outname == "s669":
        db_full = db.copy(deep=True)
        db_full["uid2"] = db["code"] + "_" + db["PDB_Mut"].str[1:]
        db_full = db_full.reset_index().set_index("uid2")
        db_full = db_full.rename({"ddG": "ddG_s669"}, axis=1)

        s461 = pd.read_csv(REPO_ROOT / "data" / "external_datasets" / "S461.csv")
        s461["uid2"] = s461["PDB"] + "_" + s461["MUT_D"].str[2:]
        s461 = s461.set_index("uid2")
        s461["ddG_I"] = -s461["ddG_D"]
        s461.columns = [s + "_dir" for s in s461.columns]
        s461 = s461.rename({"ddG_D_dir": "ddG", "ddG_I_dir": "ddG_inv"}, axis=1)

        db_s461 = s461.join(db_full, how="left").reset_index(drop=True)
        assert len(db_s461) == 461
        _atomic_to_csv(normalize_mapped_df(db_s461, dataset_name="s461"), out_dir / "s461_mapped.csv")

    if dataset_outname == "k3822":
        k2369 = pd.read_csv(REPO_ROOT / "data" / "external_datasets" / "K2369.csv").set_index("uid")
        db_k2369 = db.loc[k2369.index]
        assert len(db_k2369) == 2369
        _atomic_to_csv(normalize_mapped_df(db_k2369, dataset_name="k2369"), out_dir / "k2369_mapped.csv")

    if dataset_outname == "ptmul_filtered":
        ptmuld = pd.read_csv(REPO_ROOT / "data" / "external_datasets" / "PTMUL-D.csv")
        ptmuld = ptmuld.rename({"PDB": "pdb_id", "SEQ": "wt_seq_trunc"}, axis=1)
        ptmuld = ptmuld.merge(
            db[["pdb_id", "wt_seq_trunc", "orig_to_new", "wt_seq"]].drop_duplicates(),
            on=["pdb_id", "wt_seq_trunc"],
            how="left",
        )
        for i, row in ptmuld.iterrows():
            seq = list(row["wt_seq"])
            muts = row["MUTS"].split(";")
            orig_to_new = ast.literal_eval(row["orig_to_new"])
            for mut in muts:
                wt, pos, mt = mut[0], orig_to_new[mut[1:-1]], mut[-1]
                assert seq[pos - 1] == wt
                seq[pos - 1] = mt
            ptmuld.at[i, "mut_seq"] = "".join(seq)

        db_pt = db.rename({"ddG": "ddG_ptmul"}, axis=1).reset_index()
        ptmuld = ptmuld.rename({"DDG": "ddG"}, axis=1)
        ptmuld["ddG"] *= -1
        db_ptd = ptmuld.merge(db_pt.drop(["pdb_id", "wt_seq_trunc", "orig_to_new", "wt_seq"], axis=1), on="mut_seq")
        assert len(db_ptd) == 536
        _atomic_to_csv(normalize_mapped_df(db_ptd, dataset_name="ptmuld"), out_dir / "ptmuld_mapped.csv")

    return canonical


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, required=True, help="External benchmark dataset key (e.g. s669, ssym, q3421, k3822, ptmul, s571, s783, s2648, s8754)")
    parser.add_argument("--db_loc", type=str, default=None, help="Optional explicit path to raw input CSV")
    parser.add_argument("--output", type=str, default=str(REPO_ROOT / "data" / "preprocessed"), help="Output directory for *_mapped.csv")
    parser.add_argument("--structures_dir", type=str, default=str(REPO_ROOT / "data" / "structures"), help="Directory for downloaded/repaired PDB structures")
    parser.add_argument("--modeller", action="store_true", help="Use MODELLER instead of PDBFixer for structure repair")
    parser.add_argument("--modlib_dir", type=str, default="/usr/lib/modeller10.4/modlib/")
    parser.add_argument("--modeller_dir", type=str, default="/usr/lib/modeller10.4/lib/x86_64-intel8/python3.3/")
    parser.add_argument("--skip_single_chain", action="store_true", help="Skip writing single_chain/ PDB extracts")
    parser.add_argument("--quiet", action="store_true", help="Reduce verbose repair logging")
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_external_preprocessing(args)
    return 0


__all__ = [
    "CANONICAL_CORE_COLUMNS",
    "normalize_mapped_df",
    "run_external_preprocessing",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
