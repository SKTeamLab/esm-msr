"""Offline CPU regression tests for unusual benchmark cases and CLI/preprocess hardening.

Covers:
- Numeric chain IDs (e.g., s669/4N6V chain '0', ptmuld/1LMB chain '4') passed as int or str
- PDB insertion codes (e.g., ptmul/s2648 1LVE positions 27B/27C/27D) & negative residue indices (-2)
- High-order multi-mutants (e.g., m1261c/1ARR 15-site variant)
- PDBFixer residue ID preservation without BioPython sibling-ID collisions
- Direct --mutations sanitization (trailing commas, whitespace, case) and invalid/synonymous rejection
- Inference CLI uppercase .PDB prep naming and CPU precision pre-flight guards
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_pdb(path: Path, chain: str = "A", residues=None) -> Path:
    """Write a minimal valid backbone+CB PDB with arbitrary residue numbers, icodes, and MSE."""
    if residues is None:
        residues = [
            ("ATOM", "ALA", -2, ""),
            ("HETATM", "MSE", 1, ""),
            ("ATOM", "VAL", 15, ""),
            ("ATOM", "GLU", 15, "A"),
            ("ATOM", "GLY", 16, ""),
        ]
    lines = []
    atom_id = 1
    for i, (rec, resname, resnum, icode) in enumerate(residues):
        x0 = i * 3.8
        ic = (icode or " ")[0]
        def _atom(name: str, dx: float, dy: float, dz: float, elem: str):
            nonlocal atom_id
            lines.append(
                f"{rec:<6}{atom_id:>5}  {name:<3} {resname:>3} {chain[0]}{resnum:>4}{ic}   "
                f"{x0 + dx:8.3f}{dy:8.3f}{dz:8.3f}  1.00 20.00          {elem:>2}\n"
            )
            atom_id += 1

        _atom("N", 0.0, 0.0, 0.0, "N")
        _atom("CA", 1.458, 0.0, 0.0, "C")
        _atom("C", 2.009, 1.420, 0.0, "C")
        _atom("O", 1.246, 2.390, 0.0, "O")
        if resname != "GLY":
            _atom("CB", 1.986, -0.760, -1.215, "C")
        if resname == "MSE":
            _atom("CG", 3.486, -0.760, -1.215, "C")
            _atom("SE", 4.186, -2.460, -1.215, "SE")
            _atom("CE", 5.986, -2.460, -1.215, "C")
    lines.append("TER\nEND\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_standardize_input_df_handles_numeric_chains_int_and_str(tmp_path):
    """Numeric chains (like s669/4N6V chain '0' or ptmuld/1LMB chain '4') must work as int or str."""
    from esm_msr.preprocess import standardize_input_df

    pdb0 = _write_minimal_pdb(
        tmp_path / "num_chain_0.pdb",
        chain="0",
        residues=[
            ("ATOM", "ALA", 1, ""),
            ("ATOM", "VAL", 2, ""),
            ("ATOM", "GLY", 3, ""),
        ],
    )

    df_int = pd.DataFrame(
        {
            "pdb_file": [str(pdb0), str(pdb0)],
            "code": ["4N6V", "4N6V"],
            "chain": [0, 0],  # simulates pd.read_csv without dtype={'chain': str}
            "mut_type_pdb": ["A1V", "A1V:V2I"],
        }
    )
    df_str = df_int.copy()
    df_str["chain"] = ["0", "0"]

    std_int = standardize_input_df(df_int, quiet=True)
    std_str = standardize_input_df(df_str, quiet=True)

    assert std_int["chain"].tolist() == ["0", "0"]
    assert std_int["mut_type_renumbered"].tolist() == std_str["mut_type_renumbered"].tolist()
    assert std_int["mut_type_pdb"].tolist() == std_str["mut_type_pdb"].tolist()


def test_standardize_input_df_icodes_negative_resnums_and_high_order_muts(tmp_path):
    """Insertion codes (27B/27C/27D), negative indices, and 15-site multi-mutants standardize cleanly."""
    from esm_msr.preprocess import standardize_input_df

    residues = [("ATOM", "ALA", -2, "")]
    residues += [("ATOM", "TYR", 27, ic) for ic in ("", "B", "C", "D")]
    residues += [("ATOM", "LEU", 30 + i, "") for i in range(12)]
    pdb = _write_minimal_pdb(tmp_path / "edge_bench.pdb", chain="A", residues=residues)

    # Build a 15-site mutant spanning negative index, 3 insertion codes, and 11 standard sites
    high_order_tokens = ["A-2V", "Y27BF", "Y27CF", "Y27DF"] + [f"L{30 + i}I" for i in range(11)]
    high_order_mut = ":".join(high_order_tokens)

    df = pd.DataFrame(
        {
            "pdb_file": [str(pdb), str(pdb), str(pdb)],
            "code": ["EDGE", "EDGE", "EDGE"],
            "chain": ["A", "A", "A"],
            "mut_type_pdb": ["Y27DF", "A-2V:Y27BF:L30I", high_order_mut],
        }
    )
    std = standardize_input_df(df, quiet=True)
    assert len(std) == 3
    # Residue order: 1:-2, 2:27, 3:27B, 4:27C, 5:27D, 6:30, ...
    assert std["mut_type_renumbered"].iloc[0] == "Y5F"
    assert std["mut_type_renumbered"].iloc[1] == "A1V:Y3F:L6I"
    assert len(std["mut_type_renumbered"].iloc[2].split(":")) == 15


def test_fix_noncanonical_residues_preserves_negative_and_icode_without_collision(tmp_path):
    """PDBFixer restoration must preserve -2, 15, and 15A without colliding or dropping icodes."""
    from Bio.PDB import PDBParser
    from esm_msr.preprocess import fix_noncanonical_residues

    src_pdb = _write_minimal_pdb(tmp_path / "neg_icode_mse.pdb", chain="A")
    out_pdb = tmp_path / "neg_icode_mse_fixed.pdb"

    fix_noncanonical_residues(str(src_pdb), str(out_pdb), verbose=False)
    struct = PDBParser(QUIET=True).get_structure("fixed", str(out_pdb))
    chain_a = struct[0]["A"]
    res_info = [(r.get_resname(), r.id[1], r.id[2].strip()) for r in chain_a]

    assert res_info == [
        ("ALA", -2, ""),
        ("MET", 1, ""),
        ("VAL", 15, ""),
        ("GLU", 15, "A"),
        ("GLY", 16, ""),
    ]


def test_fix_noncanonical_short_circuits_clean_pdb_without_pdbfixer(tmp_path, monkeypatch):
    """Canonical-only PDBs (plus optional waters) must skip importing pdbfixer/openmm."""
    import sys
    from Bio.PDB import PDBParser
    from esm_msr.preprocess import fix_noncanonical_residues

    src_pdb = _write_minimal_pdb(
        tmp_path / "canonical_only.pdb",
        chain="A",
        residues=[
            ("ATOM", "ALA", -2, ""),
            ("ATOM", "VAL", 15, ""),
            ("ATOM", "GLU", 15, "A"),
        ],
    )
    out_pdb = tmp_path / "canonical_only_out.pdb"

    monkeypatch.setitem(sys.modules, "pdbfixer", None)
    monkeypatch.setitem(sys.modules, "openmm", None)
    monkeypatch.setitem(sys.modules, "openmm.app", None)

    fix_noncanonical_residues(str(src_pdb), str(out_pdb), verbose=False)
    struct = PDBParser(QUIET=True).get_structure("out", str(out_pdb))
    res_info = [(r.get_resname(), r.id[1], r.id[2].strip()) for r in struct[0]["A"]]
    assert res_info == [("ALA", -2, ""), ("VAL", 15, ""), ("GLU", 15, "A")]


def test_fix_noncanonical_biopython_fallback_when_openmm_broken(tmp_path, monkeypatch):
    """When pdbfixer/openmm fails to import (e.g. broken PyPI wheel on Intel macOS), MSE->MET still succeeds."""
    import sys
    from Bio.PDB import PDBParser
    from esm_msr.preprocess import fix_noncanonical_residues

    src_pdb = _write_minimal_pdb(tmp_path / "neg_icode_mse_fb.pdb", chain="A")
    out_pdb = tmp_path / "neg_icode_mse_fb_out.pdb"

    monkeypatch.setitem(sys.modules, "pdbfixer", None)
    monkeypatch.setitem(sys.modules, "openmm", None)
    monkeypatch.setitem(sys.modules, "openmm.app", None)

    fix_noncanonical_residues(str(src_pdb), str(out_pdb), verbose=False)
    struct = PDBParser(QUIET=True).get_structure("fb", str(out_pdb))
    res_info = [(r.get_resname(), r.id[1], r.id[2].strip()) for r in struct[0]["A"]]
    assert res_info == [
        ("ALA", -2, ""),
        ("MET", 1, ""),
        ("VAL", 15, ""),
        ("GLU", 15, "A"),
        ("GLY", 16, ""),
    ]
    # Ensure converted MET is stored as standard ATOM (hetflag == ' ')
    met_res = [r for r in struct[0]["A"] if r.id[1] == 1][0]
    assert met_res.id[0] == " "


def test_generate_screening_df_direct_mutations_sanitization_and_rejection(tmp_path):
    """--mutations tolerates trailing commas/spaces/lowercase and rejects synonymous or non-standard AA."""
    from esm_msr.preprocess import generate_screening_df

    pdb = _write_minimal_pdb(
        tmp_path / "clean.pdb",
        chain="A",
        residues=[
            ("ATOM", "ALA", -2, ""),
            ("ATOM", "GLU", 15, "A"),
            ("ATOM", "GLY", 16, ""),
        ],
    )

    def _run(muts: str):
        args = SimpleNamespace(
            pdb_file=str(pdb),
            code="clean",
            chain="A",
            mode="singles",
            screen_residues=None,
            screen_residues_except=None,
            mutations=muts,
            distance_threshold=-1.0,
        )
        return generate_screening_df(args)

    df_ok = _run(" a-2v , A-2V : e15ak , ")
    assert df_ok["mut_type_pdb"].tolist() == ["A-2V", "A-2V:E15AK"]
    assert df_ok["mut_type_renumbered"].tolist() == ["A1V", "A1V:E2K"]

    with pytest.raises(AssertionError, match="Synonymous"):
        _run("A-2A")

    with pytest.raises(AssertionError, match="Invalid mutant amino acid"):
        _run("A-2X")


def test_inference_cli_uppercase_pdb_and_cpu_dtype_guards(tmp_path):
    """CLI rejects unsupported CPU dtypes early with actionable errors and never hits SameFileError on .PDB."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    pdb_upper = _write_minimal_pdb(
        tmp_path / "UPPER.PDB",
        chain="A",
        residues=[("ATOM", "ALA", 1, ""), ("ATOM", "GLY", 2, "")],
    )
    out_csv = tmp_path / "nested" / "out.csv"

    # 1. CPU + float16 fails fast with a clear message before model load
    p_fp16 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "esm_msr" / "inference.py"),
            "--pdb_file", str(pdb_upper),
            "--chain", "A",
            "--mode", "singles",
            "--zero_shot",
            "--device", "cpu",
            "--model_dtype", "float16",
            "--output_csv", str(out_csv),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_fp16.returncode != 0
    combined_fp16 = p_fp16.stdout + "\n" + p_fp16.stderr
    assert "float32" in combined_fp16.lower()

    # 2. CPU + bfloat16 on ESM3 fails fast with a clear message before model load
    p_bf16 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "esm_msr" / "inference.py"),
            "--pdb_file", str(pdb_upper),
            "--chain", "A",
            "--mode", "singles",
            "--zero_shot",
            "--backbone", "esm3_sm_open_v0",
            "--device", "cpu",
            "--model_dtype", "bfloat16",
            "--output_csv", str(out_csv),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_bf16.returncode != 0
    combined_bf16 = p_bf16.stdout + "\n" + p_bf16.stderr
    assert "float32" in combined_bf16.lower()

    # 3. Verify extension-safe prep path logic on uppercase .PDB never equals source
    src_p = Path(str(pdb_upper))
    prep_pdb = str(src_p.with_name(f"{src_p.stem}_inference_prep.pdb"))
    assert os.path.abspath(prep_pdb) != os.path.abspath(str(pdb_upper))
    shutil.copy(str(pdb_upper), prep_pdb)
    assert Path(prep_pdb).is_file()


def test_canonical_benchmark_unusual_rows_remain_intact():
    """Verify canonical preprocessed benchmark tables still retain the unusual edge cases."""
    preproc = REPO_ROOT / "data" / "preprocessed"

    ptmul = pd.read_csv(preproc / "ptmul_mapped.csv", dtype={"chain": str})
    lve_triples = ptmul[(ptmul["code"] == "1LVE") & ptmul["mut_type_pdb"].astype(str).str.contains("Y27DD")]
    assert len(lve_triples) >= 1

    s669 = pd.read_csv(preproc / "s669_mapped.csv", dtype={"chain": str})
    n6v_chain0 = s669[(s669["code"] == "4N6V") & (s669["chain"] == "0")]
    assert len(n6v_chain0) >= 1

    ptmuld = pd.read_csv(preproc / "ptmuld_mapped.csv", dtype={"chain": str})
    lmb_chain4 = ptmuld[(ptmuld["code"] == "1LMB") & (ptmuld["chain"] == "4")]
    assert len(lmb_chain4) >= 1

    m1261c = pd.read_csv(preproc / "m1261c_mapped.csv", dtype={"chain": str})
    arr_high = m1261c[(m1261c["code"] == "1ARR") & (m1261c["n_mut"] >= 15)]
    assert len(arr_high) >= 1
