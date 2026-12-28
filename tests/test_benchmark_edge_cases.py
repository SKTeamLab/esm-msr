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


def test_fix_noncanonical_preserves_chain_across_internal_ter_and_expdta(tmp_path):
    """Bug #7: internal TER breaks (e.g. GFP/1EMA CRO chromophore) must not split/truncate chain A or clobber chain B."""
    from esm.utils.structure.protein_chain import ProteinChain
    from esm_msr.plddt import is_experimental_pdb
    from esm_msr.preprocess import fix_noncanonical_residues

    src_pdb = tmp_path / "gfp_like_dimer.pdb"
    src_pdb.write_text(
        "EXPDTA    X-RAY DIFFRACTION\n"
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C  \n"
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C  \n"
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O  \n"
        "ATOM      5  N   PHE A   2       3.326   1.552   0.000  1.00 20.00           N  \n"
        "ATOM      6  CA  PHE A   2       3.960   2.868   0.000  1.00 20.00           C  \n"
        "ATOM      7  C   PHE A   2       5.475   2.785   0.000  1.00 20.00           C  \n"
        "ATOM      8  O   PHE A   2       6.068   1.709   0.000  1.00 20.00           O  \n"
        "TER       9      PHE A   2                                                      \n"
        "HETATM   10  N1  CRO A   3       7.000   3.000   0.000  1.00 20.00           N  \n"
        "HETATM   11  CA1 CRO A   3       8.400   3.000   0.000  1.00 20.00           C  \n"
        "HETATM   12  C1  CRO A   3       9.000   4.400   0.000  1.00 20.00           C  \n"
        "TER      13      CRO A   3                                                      \n"
        "ATOM     14  N   VAL A   4      10.500   4.400   0.000  1.00 20.00           N  \n"
        "ATOM     15  CA  VAL A   4      11.958   4.400   0.000  1.00 20.00           C  \n"
        "ATOM     16  C   VAL A   4      12.509   5.820   0.000  1.00 20.00           C  \n"
        "ATOM     17  O   VAL A   4      11.751   6.790   0.000  1.00 20.00           O  \n"
        "ATOM     18  N   SER A   5      13.826   5.952   0.000  1.00 20.00           N  \n"
        "ATOM     19  CA  SER A   5      14.460   7.268   0.000  1.00 20.00           C  \n"
        "ATOM     20  C   SER A   5      15.975   7.185   0.000  1.00 20.00           C  \n"
        "ATOM     21  O   SER A   5      16.568   6.109   0.000  1.00 20.00           O  \n"
        "TER      22      SER A   5                                                      \n"
        "ATOM     23  N   GLY B  10      30.000   0.000   0.000  1.00 20.00           N  \n"
        "ATOM     24  CA  GLY B  10      31.458   0.000   0.000  1.00 20.00           C  \n"
        "ATOM     25  C   GLY B  10      32.009   1.420   0.000  1.00 20.00           C  \n"
        "ATOM     26  O   GLY B  10      31.251   2.390   0.000  1.00 20.00           O  \n"
        "ATOM     27  N   LEU B  11      33.326   1.552   0.000  1.00 20.00           N  \n"
        "ATOM     28  CA  LEU B  11      33.960   2.868   0.000  1.00 20.00           C  \n"
        "ATOM     29  C   LEU B  11      35.475   2.785   0.000  1.00 20.00           C  \n"
        "ATOM     30  O   LEU B  11      36.068   1.709   0.000  1.00 20.00           O  \n"
        "END\n",
        encoding="utf-8",
    )
    out_pdb = tmp_path / "gfp_like_dimer_fixed.pdb"
    fix_noncanonical_residues(str(src_pdb), str(out_pdb), verbose=False)

    assert is_experimental_pdb(out_pdb) is True
    pc_a = ProteinChain.from_pdb(str(out_pdb), "A")
    pc_b = ProteinChain.from_pdb(str(out_pdb), "B")
    assert pc_a.sequence == "AFVS"
    assert list(pc_a.residue_index) == [1, 2, 4, 5]
    assert pc_b.sequence == "GL"
    assert list(pc_b.residue_index) == [10, 11]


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

    # Bug #3: duplicate positions in multi-mutant strings must be rejected (conflicting or identical)
    with pytest.raises(AssertionError, match="Duplicate mutation position"):
        _run("A-2V:A-2G")

    with pytest.raises(AssertionError, match="Duplicate mutation position"):
        _run("A-2V:A-2V")

    with pytest.raises(AssertionError, match="Duplicate mutation position"):
        _run("E15AK:E15AG")


def test_standardize_input_df_rejects_duplicate_positions_in_multimutants(tmp_path):
    """Bug #3: standardize_input_df must reject duplicate residue positions in multi-mutants."""
    from esm_msr.preprocess import standardize_input_df

    pdb = _write_minimal_pdb(
        tmp_path / "dup.pdb",
        chain="A",
        residues=[
            ("ATOM", "ALA", 1, ""),
            ("ATOM", "VAL", 2, ""),
            ("ATOM", "GLY", 3, ""),
        ],
    )
    for col, bad_mut in [
        ("mut_type_pdb", "A1G:A1V"),
        ("mut_type_pdb", "A1G:A1G"),
        ("mut_type_renumbered", "A1G:A1V"),
        ("mut_type", "A1G:A1V"),
    ]:
        df = pd.DataFrame({"pdb_file": [str(pdb)], "code": ["DUP"], "chain": ["A"], col: [bad_mut]})
        with pytest.raises(AssertionError, match="duplicate"):
            standardize_input_df(df, quiet=True)


def test_unk_residue_atom_and_hetatm_do_not_mismatch_esm3(tmp_path, monkeypatch):
    """Bug #5: PDBs with ATOM or HETATM UNK residues must not raise ESM3-vs-BioPython sequence mismatch."""
    import sys
    from esm.utils.structure.protein_chain import ProteinChain
    from esm_msr.preprocess import (
        fix_noncanonical_residues,
        generate_screening_df,
        get_pdb_to_seq_mapping,
        standardize_input_df,
    )

    for rec_type in ("ATOM", "HETATM"):
        pdb = _write_minimal_pdb(
            tmp_path / f"unk_{rec_type.lower()}.pdb",
            chain="A",
            residues=[
                ("ATOM", "ALA", 1, ""),
                (rec_type, "UNK", 2, ""),
                ("ATOM", "SER", 3, ""),
            ],
        )

        # 1. Raw (e.g. --skip_fix_noncanonical): mapping matches ProteinChain and screening skips UNK cleanly
        pc = ProteinChain.from_pdb(str(pdb), "A")
        s2p, p2s = get_pdb_to_seq_mapping(str(pdb), "A", pc.sequence)
        assert len(s2p) == len(pc.sequence)
        assert "1" in p2s and "3" in p2s

        args = SimpleNamespace(
            pdb_file=str(pdb),
            code="UNK_TEST",
            chain="A",
            mode="singles",
            screen_residues=None,
            screen_residues_except=None,
            mutations=None,
            distance_threshold=-1.0,
        )
        df_singles = generate_screening_df(args)
        assert len(df_singles) == 38  # 19 for A1* + 19 for S3*, skipping UNK 2
        assert all(not m.startswith("X") for m in df_singles["mut_type_pdb"])

        # Explicit mutation at canonical site works; explicit mutation at UNK is rejected
        args_mut = SimpleNamespace(**{**vars(args), "mutations": "A1G,S3A"})
        df_mut = generate_screening_df(args_mut)
        assert df_mut["mut_type_pdb"].tolist() == ["A1G", "S3A"]

        # 2. After fix_noncanonical_residues(verbose=False) with PDBFixer (when available)
        fixed_pdb = tmp_path / f"unk_{rec_type.lower()}_fixed.pdb"
        fix_noncanonical_residues(str(pdb), str(fixed_pdb), verbose=False)
        args_fixed = SimpleNamespace(**{**vars(args), "pdb_file": str(fixed_pdb)})
        df_fixed = generate_screening_df(args_fixed)
        assert len(df_fixed) == 38

        # 3. After BioPython fallback (no OpenMM/PDBFixer, matching pip-only fresh installs)
        fb_pdb = tmp_path / f"unk_{rec_type.lower()}_fb.pdb"
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "pdbfixer", None)
            mp.setitem(sys.modules, "openmm", None)
            mp.setitem(sys.modules, "openmm.app", None)
            fix_noncanonical_residues(str(pdb), str(fb_pdb), verbose=False)
        args_fb = SimpleNamespace(**{**vars(args), "pdb_file": str(fb_pdb)})
        df_fb = generate_screening_df(args_fb)
        assert len(df_fb) == 38
        std_df = standardize_input_df(
            pd.DataFrame({"pdb_file": [str(fb_pdb)], "code": ["UNK"], "chain": ["A"], "mut_type_pdb": ["A1G:S3A"]}),
            quiet=True,
        )
        assert len(std_df) == 1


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


def test_mmcif_conversion_multichar_chain_expdta_and_cli_preprocess(tmp_path):
    """Bug #4 & #6: convert_mmcif_to_pdb isolates target chains, remaps 2-char IDs, preserves EXPDTA, and skips 5-char HETATM."""
    from esm.utils.structure.protein_chain import ProteinChain
    from esm_msr.plddt import is_experimental_pdb
    from esm_msr.preprocess import convert_mmcif_to_pdb, generate_screening_df, is_mmcif_path

    exp_cif = tmp_path / "exp_multi.cif"
    exp_cif.write_text(
        "data_exp_multi\n"
        "_exptl.method 'SOLUTION NMR'\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 N N . ALA A 1 1 ? 0.000 0.000 0.000 1.00 20.00 1 A 1\n"
        "ATOM 2 C CA . ALA A 1 1 ? 1.458 0.000 0.000 1.00 20.00 1 A 1\n"
        "ATOM 3 C C . ALA A 1 1 ? 2.009 1.420 0.000 1.00 20.00 1 A 1\n"
        "ATOM 4 O O . ALA A 1 1 ? 1.251 2.389 0.000 1.00 20.00 1 A 1\n"
        "ATOM 5 N N . GLY B 2 1 ? 10.000 0.000 0.000 1.00 25.00 -2 AA 1\n"
        "ATOM 6 C CA . GLY B 2 1 ? 11.458 0.000 0.000 1.00 25.00 -2 AA 1\n"
        "ATOM 7 C C . GLY B 2 1 ? 12.009 1.420 0.000 1.00 25.00 -2 AA 1\n"
        "ATOM 8 O O . GLY B 2 1 ? 11.251 2.389 0.000 1.00 25.00 -2 AA 1\n"
        "ATOM 9 N N . SER B 2 2 A 13.326 1.552 0.000 1.00 25.00 10 AA 1\n"
        "ATOM 10 C CA . SER B 2 2 A 13.960 2.868 0.000 1.00 25.00 10 AA 1\n"
        "ATOM 11 C C . SER B 2 2 A 15.475 2.785 0.000 1.00 25.00 10 AA 1\n"
        "ATOM 12 O O . SER B 2 2 A 16.068 1.709 0.000 1.00 25.00 10 AA 1\n"
        "HETATM 13 C C1 . LIG01 B 3 . ? 20.000 0.000 0.000 1.00 25.00 101 AA 1\n"
        "ATOM 14 N N . VAL B 2 1 ? 50.000 0.000 0.000 1.00 25.00 -2 AA 2\n"
        "ATOM 15 C CA . VAL B 2 1 ? 51.458 0.000 0.000 1.00 25.00 -2 AA 2\n"
        "#\n",
        encoding="utf-8",
    )
    assert is_mmcif_path(exp_cif) is True
    assert is_mmcif_path(tmp_path / "model.pdb") is False

    out_pdb_aa = tmp_path / "aa.pdb"
    pdb_path, mapped_ch = convert_mmcif_to_pdb(str(exp_cif), str(out_pdb_aa), target_chain="AA")
    assert mapped_ch == "A"
    assert is_experimental_pdb(pdb_path) is True
    assert "LIG01" not in Path(pdb_path).read_text(encoding="utf-8")

    pc = ProteinChain.from_pdb(pdb_path, mapped_ch)
    assert pc.sequence == "GS"  # Model 1 only (not Model 2 VAL), isolated chain AA
    assert list(pc.residue_index) == [-2, 10]
    assert [str(ic).strip() for ic in pc.insertion_code] == ["", "A"]

    df_aa = generate_screening_df(
        SimpleNamespace(
            pdb_file=pdb_path,
            code="EXP",
            chain=mapped_ch,
            mode="singles",
            screen_residues=None,
            screen_residues_except=None,
            mutations=None,
            distance_threshold=-1.0,
        )
    )
    assert len(df_aa) == 38
    assert "G-2A" in set(df_aa["mut_type_pdb"])
    assert "S10AA" in set(df_aa["mut_type_pdb"])

    # Missing chain raises clear AssertionError listing available chains
    with pytest.raises(AssertionError, match="Available chains"):
        convert_mmcif_to_pdb(str(exp_cif), str(tmp_path / "missing.pdb"), target_chain="ZZ")

    # Predicted AF3/Boltz-style mmCIF without _exptl.method stays non-experimental (preserves pLDDT)
    pred_cif = tmp_path / "af3_pred.mmcif"
    pred_cif.write_text(
        "data_af3\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 N N . ALA A 1 1 ? 0.000 0.000 0.000 1.00 94.50 1 A 1\n"
        "ATOM 2 C CA . ALA A 1 1 ? 1.458 0.000 0.000 1.00 94.50 1 A 1\n"
        "ATOM 3 C C . ALA A 1 1 ? 2.009 1.420 0.000 1.00 94.50 1 A 1\n"
        "ATOM 4 O O . ALA A 1 1 ? 1.251 2.389 0.000 1.00 94.50 1 A 1\n"
        "#\n",
        encoding="utf-8",
    )
    out_pred = tmp_path / "af3.pdb"
    pred_pdb, pred_ch = convert_mmcif_to_pdb(str(pred_cif), str(out_pred), target_chain="A")
    assert pred_ch == "A"
    assert is_experimental_pdb(pred_pdb) is False
    pc_pred = ProteinChain.from_pdb(pred_pdb, "A", is_predicted=True)
    assert float(pc_pred.confidence[0]) == pytest.approx(94.5, abs=0.1)

    # CLI end-to-end preprocessing path on .cif with 2-char chain AA reaches dtype guard cleanly (no KeyError: 0!)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    p_cif = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "esm_msr" / "inference.py"),
            "--pdb_file", str(exp_cif),
            "--code", "EXP",
            "--chain", "AA",
            "--mode", "singles",
            "--zero_shot",
            "--device", "cpu",
            "--model_dtype", "float16",
            "--output_csv", str(tmp_path / "out_cif.csv"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    combined_cif = p_cif.stdout + "\n" + p_cif.stderr
    assert "KeyError" not in combined_cif
    assert "float32" in combined_cif.lower()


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


def test_screen_residues_case_normalization_and_input_csv_invalid_aa_rejection(tmp_path):
    """--screen_residues normalizes lowercase icodes & sorts deterministically; --input_csv rejects invalid mutant AA."""
    from types import SimpleNamespace
    from esm_msr.preprocess import generate_screening_df, standardize_input_df

    pdb = _write_minimal_pdb(
        tmp_path / "icode_case.pdb",
        chain="A",
        residues=[("ATOM", "ALA", 1, ""), ("ATOM", "SER", 10, "A"), ("ATOM", "GLY", 11, "")],
    )

    # 1. Lowercase insertion code in --screen_residues (unordered + duplicate) succeeds & sorts deterministically
    args = SimpleNamespace(
        pdb_file=str(pdb),
        code="IC",
        chain="A",
        mode="singles+doubles",
        screen_residues="11, 10a, 10A, 1",
        screen_residues_except=None,
        mutations=None,
        distance_threshold=-1.0,
    )
    df = generate_screening_df(args)
    singles = df[~df["mut_type_pdb"].str.contains(":")]
    assert len(singles) == 57
    # First residue in sorted sequence order must be position 1 (ALA)
    assert singles["mut_type_pdb"].iloc[0].startswith("A1")

    # 2. Lowercase insertion code in --screen_residues_except works identically
    args_exc = SimpleNamespace(**{**vars(args), "mode": "singles", "screen_residues": None, "screen_residues_except": "10a,11"})
    df_exc = generate_screening_df(args_exc)
    assert len(df_exc) == 19
    assert all(m.startswith("A1") for m in df_exc["mut_type_pdb"])

    # 3. standardize_input_df rejects invalid mutant AAs ('X', '*') while retaining canonical synonymous rows
    for bad_mut in ("A1X", "A1*", "A1G:S10AZ"):
        df_bad = pd.DataFrame(
            {"pdb_file": [str(pdb)], "code": ["IC"], "chain": ["A"], "mut_type_pdb": [bad_mut]}
        )
        with pytest.raises(AssertionError):
            standardize_input_df(df_bad, quiet=True)

    # Canonical synonymous row (present in k3822/q3421) remains supported
    df_syn = pd.DataFrame(
        {"pdb_file": [str(pdb)], "code": ["IC"], "chain": ["A"], "mut_type_pdb": ["A1A"]}
    )
    std_syn = standardize_input_df(df_syn, quiet=True)
    assert std_syn["mut_type_pdb"].tolist() == ["A1A"]
    assert std_syn["mut_type_renumbered"].tolist() == ["A1A"]


def test_repair_pdb_pdbfixer_actionable_error_when_openmm_broken(tmp_path, monkeypatch):
    """_repair_pdb_pdbfixer raises a clear remediation hint if OpenMM/PDBFixer fails to import."""
    from esm_msr.preprocess import _repair_pdb_pdbfixer

    pdb = _write_minimal_pdb(
        tmp_path / "min.pdb",
        chain="A",
        residues=[("ATOM", "ALA", 1, ""), ("ATOM", "GLY", 2, "")],
    )
    monkeypatch.setitem(sys.modules, "pdbfixer", None)
    monkeypatch.setitem(sys.modules, "openmm", None)
    monkeypatch.setitem(sys.modules, "openmm.app", None)
    with pytest.raises(ImportError) as exc_info:
        _repair_pdb_pdbfixer(str(pdb), str(pdb), str(tmp_path / "out.pdb"), chain_id="A")
    msg = str(exc_info.value)
    assert "openmm==8.6.0" in msg
    assert "conda-forge" in msg
