"""Regression tests for the canonical ``data/preprocessed/*_mapped.csv`` schema and consumers."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PREPROC_DIR = REPO_ROOT / "data" / "preprocessed"
BASELINES_DIR = REPO_ROOT / "inference_scripts" / "baselines"
if str(BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINES_DIR))

from esm_msr import inference  # noqa: E402
from esm_msr.preprocess import CANONICAL_CORE_COLUMNS, normalize_mapped_df  # noqa: E402

EXPECTED_COUNTS = {
    "k2369": 2369,
    "k3822": 3822,
    "m1261": 1261,
    "m1261c": 982,
    "ptmul": 914,
    "ptmulc": 904,
    "ptmuld": 536,
    "q3421": 3421,
    "s2648": 2648,
    "s461": 461,
    "s571": 571,
    "s669": 669,
    "s783": 783,
    "s8754": 8754,
    "ssym": 684,
}

ALLOWED_META = {
    "ssym": {"wt_code"},
    "q3421": {"pH", "temp"},
    "s2648": {"pH", "temp"},
    "s461": {"pH"},
    "s571": {"pH"},
    "s669": {"pH"},
    "s783": {"pH", "temp"},
    "s8754": {"pH", "temp"},
    "m1261": {"pH", "temp"},
    "ptmulc": {"y_orig", "curation_action", "curation_reason"},
    "m1261c": {"pH", "temp", "y_orig", "curation_action", "curation_reason"},
}

FORBIDDEN_JUNK_COLS = {
    "Unnamed: 0", "4", "DDG", "ddg", "dTm", "ddG_s669", "ddG_ptmul",
    "MUT", "MUTS", "mut_info", "mut_info_seq_pos", "seq_pos", "position",
    "wild_type", "mutation", "fr1", "pos1", "to1", "PDB_Mut", "TEMP", "T",
    "#CLUID", "PDB", "CHAIN", "NMUT", "orig_to_new", "KORPMD_dir", "MAESTRO_dir",
}


def _write_synthetic_pdb_for_seq(path: Path, seq: str, chain: str = "A") -> None:
    aa1_to_3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    lines = []
    aid = 1
    for i, aa in enumerate(seq, start=1):
        res3 = aa1_to_3[aa]
        x = 3.8 * (i - 1)
        for aname, dx, dy, el in (("N", 0.0, 0.0, "N"), ("CA", 1.45, 0.0, "C"), ("C", 2.0, 1.4, "C"), ("O", 1.2, 2.4, "O")):
            lines.append(
                f"ATOM  {aid:5d}  {aname:<3s} {res3} {chain}{i:4d}    {x + dx:8.3f}{dy:8.3f}{0.0:8.3f}  1.00 50.00           {el:>2s}"
            )
            aid += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_all_15_preprocessed_files_exist():
    found = sorted(p.stem.replace("_mapped", "") for p in PREPROC_DIR.glob("*_mapped.csv"))
    assert found == sorted(EXPECTED_COUNTS)


@pytest.mark.parametrize("name", sorted(EXPECTED_COUNTS))
def test_canonical_schema_and_sequence_consistency(name):
    df = pd.read_csv(PREPROC_DIR / f"{name}_mapped.csv", low_memory=False)
    assert len(df) == EXPECTED_COUNTS[name]

    core = list(CANONICAL_CORE_COLUMNS)
    assert list(df.columns[: len(core)]) == core

    allowed_extra = ALLOWED_META.get(name, set())
    actual_extra = set(df.columns[len(core) :])
    assert actual_extra == allowed_extra
    assert not (set(df.columns) & FORBIDDEN_JUNK_COLS)

    for col in core:
        assert not df[col].isna().any(), f"{name}: NaNs found in required column {col}"

    assert (df["target_type"] == ("dTm" if name == "s571" else "ddG")).all()
    assert np.isfinite(df["ddG"].to_numpy(dtype=np.float64)).all()
    assert df["pdb_file"].str.match(r"^data/structures/[^/]+_[^/]+_processed\.pdb$").all()

    if "pH" in df.columns:
        assert pd.to_numeric(df["pH"], errors="raise").notna().all()
    if "temp" in df.columns:
        assert pd.to_numeric(df["temp"], errors="raise").notna().all()

    for mt, nm, ws, ms in zip(df["mut_type"], df["n_mut"], df["wt_seq"], df["mut_seq"]):
        toks = str(mt).split(":")
        assert len(toks) == int(nm)
        positions = [int(t[1:-1]) for t in toks]
        assert positions == sorted(positions)
        assert len(ws) == len(ms)
        seq_list = list(ws)
        for t in toks:
            w, p, m = t[0], int(t[1:-1]), t[-1]
            assert 1 <= p <= len(ws)
            assert ws[p - 1] == w
            seq_list[p - 1] = m
        assert "".join(seq_list) == ms


@pytest.mark.parametrize("name", sorted(EXPECTED_COUNTS))
def test_benchmark_rows_external_rows_compatible(name):
    import benchmark_rows

    out = benchmark_rows.external_rows(name)
    assert list(out.columns) == ["id", "code", "chain", "pdb_file", "mut_type", "ddG"]
    assert len(out) == EXPECTED_COUNTS[name]
    assert not out[["id", "code", "chain", "pdb_file", "mut_type", "ddG"]].isna().any().any()


@pytest.mark.parametrize("name", ["s8754", "s2648", "ssym", "s571", "ptmul", "m1261"])
def test_standardize_input_df_single_structure_compatibility(name, tmp_path):
    df = pd.read_csv(PREPROC_DIR / f"{name}_mapped.csv", low_memory=False)
    # Pick a group whose mut_type != mut_type_pdb if available (tests non-1-based PDB numbering)
    diff = df[df["mut_type"] != df["mut_type_pdb"]]
    code, chain = (diff.iloc[0]["code"], diff.iloc[0]["chain"]) if len(diff) else (df.iloc[0]["code"], df.iloc[0]["chain"])
    sub = df[(df["code"] == code) & (df["chain"] == chain)].copy().reset_index(drop=True)

    pdb_path = tmp_path / f"{code}_{chain}_processed.pdb"
    _write_synthetic_pdb_for_seq(pdb_path, sub["wt_seq"].iloc[0], chain=chain)
    sub["pdb_file"] = str(pdb_path)

    std = inference.standardize_input_df(sub, quiet=True)
    assert (std["mut_type_renumbered"] == sub["mut_type"]).all()
    assert std["mut_type_pdb"].notna().all()


def test_normalize_mapped_df_handles_legacy_variants_and_drops_dirty_temp():
    legacy_s571 = pd.DataFrame({
        "Unnamed: 0": [0],
        "uid": ["1ARRA_Q39L"],
        "code": ["1ARR"],
        "chain": ["A"],
        "wild_type": ["Q"],
        "position": [39],
        "seq_pos": [39],
        "mutation": ["L"],
        "dTm": [5.7],
        "pH": [7],
        "pdb_file": ["/some/abs/path/data/structures/1ARR_A_processed.pdb"],
        "wt_seq": ["M" * 38 + "Q" + "A" * 5],
        "mut_seq": ["M" * 38 + "L" + "A" * 5],
    })
    norm = normalize_mapped_df(legacy_s571, dataset_name="s571")
    assert list(norm.columns) == list(CANONICAL_CORE_COLUMNS) + ["pH"]
    assert norm["target_type"].tolist() == ["dTm"]
    assert norm["ddG"].tolist() == [5.7]
    assert norm["mut_type"].tolist() == ["Q39L"]
    assert norm["mut_type_pdb"].tolist() == ["Q39L"]
    assert norm["pdb_file"].tolist() == ["data/structures/1ARR_A_processed.pdb"]

    legacy_multi = pd.DataFrame({
        "uid": ["1ABCA_D10N:A2V"],
        "code": ["1ABC"],
        "chain": ["A"],
        "mut_info_seq_pos": ["D10N:A2V"],
        "mut_info": ["D20N:A12V"],
        "ddG": [-1.25],
        "ddg": [1.25],
        "TEMP": [np.nan],
        "T": [25.0],
        "pdb_file": ["data/structures/1ABC_A_processed.pdb"],
        "wt_seq": ["MA" + "G" * 7 + "D"],
        "mut_seq": ["MV" + "G" * 7 + "N"],
    })
    norm_m = normalize_mapped_df(legacy_multi, dataset_name="ptmul")
    assert list(norm_m.columns) == list(CANONICAL_CORE_COLUMNS) + ["temp"]
    assert norm_m["mut_type"].tolist() == ["A2V:D10N"]
    assert norm_m["mut_type_pdb"].tolist() == ["D20N:A12V"]
    assert norm_m["n_mut"].tolist() == [2]
    assert norm_m["temp"].tolist() == [25.0]
